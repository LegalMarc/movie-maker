"""
Animated Travel Map Generator.
Generates cinematic map transitions showing routes between GPS coordinates over
satellite imagery, with OSRM real-road geometry snapping, flight arcs, a moving beacon
and a destination pin with its name.

Typography (v6): every word on a map comes from `src.render.typography`, the same
tokens as the chapter lower-thirds and cards.  The scene title block IS the lower-third
(`titles.lower_third_image`: gold-free Didot title, Gill Sans kicker and subtitle, rule,
feathered scrim), the destination label and coordinates are Gill Sans at sizes taken
from the lower-third scale, and everything sits inside the 5% title-safe margins.

4K (O3): the 1x sizes below are pixels on a 1920x1080 canvas. A canvas taller than 1080 pixels (``self.k`` =
``height / 1080``) multiplies every width, radius, gap and font size by ``k`` and fetches satellite tiles
``tile_zoom_bonus`` levels deeper (one level for 2160p, so the basemap has real 4K detail and is not a 1080p picture
stretched). The basemap file names carry the zoom, so 1080p and 4K tiles live side by side. At 1080p and below the
drawing is exactly the one this module always made.
"""

import io
import json
import logging
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import httpx
from dataclasses import dataclass, field

from PIL import Image, ImageDraw, ImageFilter

from src.core import codeid, safety
from src.core.fallbacks import OSM_TILES, FallbackPolicy
from src.core.models import MapSceneSpec
from src.render import titles
from src.render import typography as TY
from src.render.framing import pan_ease

logger = logging.getLogger(__name__)

MAP_RENDER_VERSION = 3  # bump when frame drawing changes (v2: shared typography, arc-length easing; v3: pins and routes follow the cropped basemap)
MAX_TILE_ZOOM = 19      # Esri World Imagery has tiles to about here; a deeper request would be an empty tile


ROUTE_CORE_W = 6          # 1x px: route line core at 1080p (was 4)
ROUTE_GLOW_W = 20         # 1x px: soft gold glow under it (was 8)
ROUTE_GLOW_BLUR = 7
GHOST_W = 3               # faint full route, so the viewer sees where the beacon is heading
ARRIVE_AT = 0.86          # beacon reaches the destination at this share of the scene, then holds
PIN_AT = (0.28, 0.50)     # pin and its label fade in between these scene progress values
TEXT_FADE_IN = 0.14       # title block fade-in, share of the scene
LABEL_GAP = 44            # px between the pin centre and its label (clears the pulsing ring)
PIN_R = 11


def titles_fingerprint() -> str:
    import hashlib
    return codeid.file_hash(str(Path(titles.__file__)))


def deg2num(lat_deg: float, lon_deg: float, zoom: int) -> Tuple[int, int]:
    """Converts WGS84 lat/lon to Web Mercator tile numbers."""
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def num2deg(xtile: int, ytile: int, zoom: int) -> Tuple[float, float]:
    """Converts Web Mercator tile number to upper-left WGS84 lat/lon."""
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return lat_deg, lon_deg


class MapAnimator:
    """Generates animated travel map video clips between GPS waypoints with real roads & tiles."""

    def __init__(self, cache_dir: Path, width: int = 1920, height: int = 1080, fps: int = 30, settings=None, fallbacks=None):
        """``settings`` is a manifest MapSettings (ground/flight tile regions, hud_text) or None. ``fallbacks`` is a
        FallbackPolicy (or allowed kinds); by default OpenStreetMap tiles may not stand in for satellite tiles."""
        self.fallbacks = FallbackPolicy.coerce(fallbacks)
        self.cache_dir = Path(cache_dir) / "maps"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.width = width
        self.height = height
        self.fps = fps
        self.k = TY.art_scale(height)                                        # 1x -> canvas pixels (1 up to 1080p)
        self.tile_zoom_bonus = int(math.floor(math.log2(self.k) + 0.5))      # 0 up to 1.4, 1 for 2160p, 2 for 4320p
        self.render_threads = 3
        self.settings = settings
        self.hud_text = (settings.hud_text if settings else "") or ""
        self._basemaps: Dict[Tuple[int, int, int, int, int], Tuple[Image.Image, Dict[str, float]]] = {}
        self._layer_cache: Dict[tuple, "_SceneLayers"] = {}

    @staticmethod
    def tiles_for_bbox(zoom: int, bbox: Tuple[float, float, float, float]) -> Tuple[int, int, int, int]:
        """(x_min, x_max, y_min, y_max) of the tiles covering bbox = (min_lat, max_lat, min_lon, max_lon)."""
        mn_lat, mx_lat, mn_lon, mx_lon = bbox
        x0, y0 = deg2num(mx_lat, mn_lon, zoom)
        x1, y1 = deg2num(mn_lat, mx_lon, zoom)
        return x0, x1, y0, y1

    @classmethod
    def auto_region(cls, spec: MapSceneSpec) -> Tuple[int, Tuple[float, float, float, float]]:
        """Zoom and bbox framing a scene's endpoints with a margin (used when the manifest gives no region)."""
        lats = (spec.from_lat, spec.to_lat)
        lons = (spec.from_lon, spec.to_lon)
        pad_lat = max((max(lats) - min(lats)) * 0.45, 0.06)
        pad_lon = max((max(lons) - min(lons)) * 0.45, 0.09)
        bbox = (min(lats) - pad_lat, max(lats) + pad_lat, min(lons) - pad_lon, max(lons) + pad_lon)
        for zoom in range(12, 2, -1):
            x0, x1, y0, y1 = cls.tiles_for_bbox(zoom, bbox)
            if (x1 - x0 + 1) <= 6 and (y1 - y0 + 1) <= 4:
                return zoom, bbox
        return 3, bbox

    def tile_zoom(self, zoom: int) -> int:
        """Tile zoom to fetch for a region of zoom ``zoom``: deeper on a canvas bigger than 1080p, never past ``MAX_TILE_ZOOM``
        (and never shallower than the region asked for)."""
        return min(zoom + self.tile_zoom_bonus, max(zoom, MAX_TILE_ZOOM))

    def _region(self, spec: MapSceneSpec, is_flight: bool):
        reg = None
        if self.settings is not None:
            reg = self.settings.flight if is_flight else self.settings.ground
        if reg is not None:
            return reg.zoom, tuple(reg.bbox)
        return self.auto_region(spec)

    @staticmethod
    def scene_fingerprint(spec: MapSceneSpec, hud_text: str, region_key, width: int, height: int, fps: int) -> str:
        import hashlib
        raw = "|".join(str(x) for x in (
            MAP_RENDER_VERSION, TY.fingerprint(), titles_fingerprint(), spec.title, spec.pin_label, spec.kicker, spec.subtitle, f"{spec.from_lat:.5f}", f"{spec.from_lon:.5f}",
            f"{spec.to_lat:.5f}", f"{spec.to_lon:.5f}", spec.duration_sec, hud_text, region_key, width, height, fps))
        return hashlib.sha256(raw.encode()).hexdigest()[:12]

    def scene_path(self, spec: MapSceneSpec) -> Path:
        """Where the rendered map clip of ``spec`` lives in the cache (it may not exist yet). Renders nothing."""
        is_flight = abs(spec.from_lon - spec.to_lon) > 2.0 or abs(spec.from_lat - spec.to_lat) > 2.0
        zoom, bbox = self._region(spec, is_flight)
        fp = self.scene_fingerprint(spec, self.hud_text, (zoom, bbox, is_flight), self.width, self.height, self.fps)
        return self.cache_dir / f"{spec.scene_id}_{fp}.mp4"

    def render_map_scene(self, spec: MapSceneSpec) -> Path:
        """
        Renders an animated travel map transition clip as an MP4.
        Satellite basemap, snapped road routes or flight arcs, beacon, destination pin and the
        shared-typography title block, pin label and coordinates (see the module docstring).
        """
        # Determine if this is an oceanic flight approach or a ground route
        is_flight = abs(spec.from_lon - spec.to_lon) > 2.0 or abs(spec.from_lat - spec.to_lat) > 2.0
        zoom, bbox = self._region(spec, is_flight)
        output_file = self.scene_path(spec)
        if output_file.exists():
            return output_file

        total_frames = int(spec.duration_sec * self.fps)
        logger.info(f"Generating map animation '{spec.title}' ({total_frames} frames)...")

        basemap, bounds = self._get_basemap(zoom, bbox)
        if is_flight:
            route_coords = self._generate_flight_arc(
                spec.from_lat, spec.from_lon, spec.to_lat, spec.to_lon, num_points=120
            )
        else:
            route_coords = self._get_osrm_route(
                spec.from_lat, spec.from_lon, spec.to_lat, spec.to_lon
            )

        # Pre-project all route waypoints to canvas pixel coordinates
        pixel_route = [
            self._project_to_canvas(lat, lon, bounds)
            for lon, lat in route_coords
        ]

        # Render animation frames and pipe them straight into ffmpeg (no PNG round trip).
        # Frames are independent, so a few threads draw them in order-preserving batches.
        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.width}x{self.height}",
            "-framerate", str(self.fps), "-i", "-",
            "-vf", "scale=flags=bicubic+accurate_rnd+full_chroma_int:out_color_matrix=bt709:out_range=tv,"
                   "format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "fast",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "",
        ]

        def draw(i: int) -> bytes:
            progress = i / float(total_frames - 1) if total_frames > 1 else 1.0
            return self._render_frame(spec, basemap, pixel_route, progress, is_flight).convert("RGB").tobytes()

        self._layers_for(spec, pixel_route, is_flight)        # build shared layers once, before the threads
        part_file = output_file.with_name(output_file.stem + ".part.mp4")   # never leave a half-written cache hit
        cmd[-1] = str(part_file)
        proc = subprocess.Popen(safety.guard_command(cmd), stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            with ThreadPoolExecutor(self.render_threads) as ex:
                step = self.render_threads * 2
                for start in range(0, total_frames, step):
                    for fb in ex.map(draw, range(start, min(total_frames, start + step))):
                        proc.stdin.write(fb)
            proc.stdin.close()
            err = proc.stderr.read().decode()
            if proc.wait() != 0:
                raise RuntimeError(err[-600:])
        except BaseException as e:
            proc.kill()
            if isinstance(e, RuntimeError):
                logger.error(f"FFmpeg map compilation failed: {e}")
            part_file.unlink(missing_ok=True)
            raise
        part_file.replace(output_file)
        return output_file

    def _get_basemap(self, zoom: int, bbox) -> Tuple[Image.Image, Dict[str, float]]:
        """Stitched, canvas-fitted basemap for the region of ``zoom`` and ``bbox`` (cached on disk).

        The region is the tiles that cover ``bbox`` at ``zoom``, so it is the same ground at every frame size. A canvas bigger
        than 1080p fetches the tiles ``tile_zoom_bonus`` levels deeper that tile exactly that ground (2x2 of them per tile for
        one level), so the 4K picture is framed like the 1080p one and has twice the detail."""
        x_min, x_max, y_min, y_max = self.tiles_for_bbox(zoom, bbox)
        n = 2 ** (self.tile_zoom(zoom) - zoom)
        zoom, x_min, x_max, y_min, y_max = zoom + (self.tile_zoom(zoom) - zoom), x_min * n, (x_max + 1) * n - 1, y_min * n, (y_max + 1) * n - 1
        key = (zoom, x_min, x_max, y_min, y_max)
        if key in self._basemaps:
            return self._basemaps[key]
        top_lat, left_lon = num2deg(x_min, y_min, zoom)
        bottom_lat, right_lon = num2deg(x_max + 1, y_max + 1, zoom)
        bounds = {"top_lat": top_lat, "bottom_lat": bottom_lat, "left_lon": left_lon, "right_lon": right_lon}
        path = self.cache_dir / f"basemap_{zoom}_{x_min}-{x_max}_{y_min}-{y_max}.png"
        if path.exists():
            img = Image.open(path).convert("RGB")
        else:
            img, complete = self._stitch_tiles(zoom, x_min, x_max, y_min, y_max)
            if complete:   # a basemap with substituted tiles is not cached: the next render retries the satellite tiles
                img.save(path)
        bounds["fit"] = self._fit_geometry(img.width, img.height)
        self._basemaps[key] = (self._fit_to_canvas(img), bounds)
        return self._basemaps[key]

    def _stitch_tiles(self, zoom: int, x_min: int, x_max: int, y_min: int, y_max: int) -> Tuple[Image.Image, bool]:
        """Fetches and stitches Esri satellite tiles. Returns (image, complete).

        A tile the satellite server cannot serve is a street tile from OpenStreetMap only when the ``osm_tiles``
        fallback is allowed (``complete`` is then False). A tile neither server can serve raises: it would be a
        dark hole in the map."""
        tile_size = 256
        w = (x_max - x_min + 1) * tile_size
        h = (y_max - y_min + 1) * tile_size
        canvas = Image.new("RGB", (w, h), color=(14, 26, 42))

        complete = True
        headers = {"User-Agent": "MovieMaker/1.0 (AppleSilicon; VideoPipeline)"}
        with httpx.Client(headers=headers, timeout=12.0) as client:
            for x in range(x_min, x_max + 1):
                for y in range(y_min, y_max + 1):
                    # Esri World Imagery Satellite (no API key; Esri's terms of use and attribution rules apply)
                    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{y}/{x}"
                    try:
                        resp = client.get(url)
                        if resp.status_code == 200:
                            tile = Image.open(io.BytesIO(resp.content)).convert("RGB")
                            px = (x - x_min) * tile_size
                            py = (y - y_min) * tile_size
                            canvas.paste(tile, (px, py))
                            continue
                    except Exception as e:
                        logger.warning(f"Failed to fetch Esri satellite tile {zoom}/{x}/{y}: {e}")

                    # Fallback to OpenStreetMap standard tiles (a different style next to satellite): only when allowed
                    if complete:   # one event per basemap, not per tile
                        self.fallbacks.use(OSM_TILES, f"basemap zoom {zoom}, tiles x {x_min}-{x_max}, y {y_min}-{y_max}",
                                           f"the Esri satellite tile {zoom}/{x}/{y} could not be fetched")
                        complete = False
                    try:
                        osm_url = f"https://tile.openstreetmap.org/{zoom}/{x}/{y}.png"
                        resp = client.get(osm_url)
                        resp.raise_for_status()
                        tile = Image.open(io.BytesIO(resp.content)).convert("RGB")
                        px = (x - x_min) * tile_size
                        py = (y - y_min) * tile_size
                        canvas.paste(tile, (px, py))
                    except Exception as e:
                        raise RuntimeError(f"map tile {zoom}/{x}/{y} could not be fetched from Esri or OpenStreetMap: {e}") from e

        return canvas, complete

    def _fit_geometry(self, img_w: int, img_h: int) -> Tuple[int, int, int, int]:
        """(width, height, x offset, y offset) of the basemap once it covers the canvas, centred (the long side is cropped)."""
        scale = max(self.width / img_w, self.height / img_h)
        new_w, new_h = int(img_w * scale), int(img_h * scale)
        return new_w, new_h, (self.width - new_w) // 2, (self.height - new_h) // 2

    def _fit_to_canvas(self, img: Image.Image) -> Image.Image:
        """Scales and crops/pads basemap to fill the canvas (1920x1080 times ``k``) with a subtle cinematic tint."""
        # Resize to fit width or height maintaining aspect ratio
        canvas = Image.new("RGB", (self.width, self.height), color=(14, 24, 38))
        new_w, new_h, off_x, off_y = self._fit_geometry(img.width, img.height)
        resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        # Center on canvas
        canvas.paste(resized, (off_x, off_y))

        # Add subtle dark vignette / contrast boost
        overlay = Image.new("RGB", (self.width, self.height), color=(10, 18, 30))
        out = Image.blend(canvas, overlay, alpha=0.15)
        # soft darkening toward the bottom edge: the title block and coordinates sit there
        grad = Image.linear_gradient("L").resize((self.width, self.height))      # 0 top .. 255 bottom
        shade = grad.point(lambda v: int(max(0, v - 120) * 0.40))                # 0 .. ~54 over the lower half
        return Image.composite(Image.new("RGB", out.size, (6, 12, 22)), out, shade)

    def _project_to_canvas(self, lat: float, lon: float, bounds: Dict[str, float]) -> Tuple[int, int]:
        """Projects lat/lon onto canvas coordinate space.

        The bounds are those of the stitched tiles. The basemap is scaled to cover the canvas and the long side is cropped
        (``_fit_geometry``), so a point sits at its fraction of the scaled picture plus the crop offset, not at its fraction of
        the canvas. Latitude is Web Mercator, the projection of the tiles. Bounds without ``fit`` (a test's) span the canvas."""
        def merc(deg: float) -> float:
            return math.asinh(math.tan(math.radians(deg)))

        x_frac = (lon - bounds["left_lon"]) / (bounds["right_lon"] - bounds["left_lon"])
        y_frac = (merc(bounds["top_lat"]) - merc(lat)) / (merc(bounds["top_lat"]) - merc(bounds["bottom_lat"]))
        new_w, new_h, off_x, off_y = bounds.get("fit") or (self.width, self.height, 0, 0)
        return int(off_x + x_frac * new_w), int(off_y + y_frac * new_h)

    def _get_osrm_route(self, from_lat: float, from_lon: float, to_lat: float, to_lon: float) -> List[Tuple[float, float]]:
        """Queries OSRM for real highway coordinates between two points."""
        cache_key = f"osrm_{from_lat:.4f}_{from_lon:.4f}_{to_lat:.4f}_{to_lon:.4f}.json"
        cache_file = self.cache_dir / cache_key

        if cache_file.exists():
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                return [tuple(pt) for pt in data]
            except Exception:
                pass

        url = f"https://router.project-osrm.org/route/v1/driving/{from_lon},{from_lat};{to_lon},{to_lat}?overview=full&geometries=geojson"
        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.get(url)
                if resp.status_code == 200:
                    coords = resp.json()["routes"][0]["geometry"]["coordinates"]
                    # coords is list of [lon, lat]
                    cache_file.write_text(json.dumps(coords), encoding="utf-8")
                    return [tuple(pt) for pt in coords]
        except Exception as e:
            logger.warning(f"OSRM routing failed: {e}. Using interpolated spline.")

        # Fallback: linear interpolation
        return [
            (from_lon + (to_lon - from_lon) * (t / 50.0), from_lat + (to_lat - from_lat) * (t / 50.0))
            for t in range(51)
        ]

    def _generate_flight_arc(
        self, from_lat: float, from_lon: float, to_lat: float, to_lon: float, num_points: int = 120
    ) -> List[Tuple[float, float]]:
        """Generates a curved parabolic geodesic flight arc across the Atlantic."""
        points = []
        for i in range(num_points):
            t = i / float(num_points - 1)
            # Quadratic arc offset for realistic flight path curvature
            arc_height = 1.8 * math.sin(math.pi * t)
            lon = from_lon + (to_lon - from_lon) * t
            lat = from_lat + (to_lat - from_lat) * t + arc_height
            points.append((lon, lat))
        return points

    # ------------------------------------------------------------ frame drawing
    @staticmethod
    def format_coords(lat: float, lon: float) -> str:
        """'32.7412° N · 16.6756° W' with the hemisphere taken from the sign."""
        return (f"{abs(lat):.4f}° {'N' if lat >= 0 else 'S'} · "
                f"{abs(lon):.4f}° {'E' if lon >= 0 else 'W'}")

    @staticmethod
    def beacon_progress(progress: float) -> float:
        """Fraction of the route length the beacon has covered at scene `progress` (0..1).

        A gentle ease-in-out glide (same camera-operator ease as the Ken Burns moves),
        arriving at ARRIVE_AT of the scene so the pin and its label hold for a beat."""
        return pan_ease(min(1.0, max(0.0, progress) / ARRIVE_AT))

    @staticmethod
    def arc_lengths(route: List[Tuple[float, float]]) -> List[float]:
        """Cumulative pixel length at each route vertex.  The beacon moves by arc length,
        so a road with dense vertices in the bends does not make it speed up and slow down."""
        cum = [0.0]
        for a, b in zip(route, route[1:]):
            cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        return cum

    @staticmethod
    def point_at(route, cum, dist: float):
        """(points up to `dist` along the route, interpolated head point)."""
        dist = min(max(dist, 0.0), cum[-1])
        k = 1
        while k < len(cum) - 1 and cum[k] < dist:
            k += 1
        seg = cum[k] - cum[k - 1]
        t = 0.0 if seg <= 1e-9 else (dist - cum[k - 1]) / seg
        a, b = route[k - 1], route[k]
        head = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        return [tuple(map(float, p)) for p in route[:k]] + [head], head

    @staticmethod
    def place_pin_label(pin, label_size, avoid=None, margin_x: int = TY.MARGIN_X,
                        margin_top: int = TY.MARGIN_TOP, margin_bottom: int = TY.MARGIN_BOTTOM,
                        canvas=(TY.W, TY.H), scale: float = 1.0):
        """Top-left of the destination label: beside the pin, inside the safe area, off
        `avoid` (the title block's box).  Tries right, left, then above, below. The margins and sizes are in canvas
        pixels; `scale` multiplies the gap to the pin and the small offsets."""
        w, h = label_size
        px, py = pin
        gap = LABEL_GAP * scale
        cands = [(px + gap, py - h / 2), (px - gap - w, py - h / 2),
                 (px - w / 2, py - gap - h - 6 * scale), (px - w / 2, py + gap)]

        def ok(x, y):
            if x < margin_x or x + w > canvas[0] - margin_x or y < margin_top or y + h > canvas[1] - margin_bottom + 40 * scale:
                return False
            if avoid and not (x + w < avoid[0] or x > avoid[2] or y + h < avoid[1] or y > avoid[3]):
                return False
            return True
        for x, y in cands:
            if ok(x, y):
                return x, y
        if avoid:                            # pin sits under the title block: park the name just above it
            x = min(max(px - w / 2, margin_x), canvas[0] - margin_x - w)
            y = avoid[1] - h - 14 * scale
            if ok(x, y):
                return x, y
        x, y = cands[0]                      # nothing fits cleanly: clamp the first choice
        return (min(max(x, margin_x), canvas[0] - margin_x - w), min(max(y, margin_top), canvas[1] - margin_bottom - h))

    def _layers_for(self, spec: MapSceneSpec, pixel_route, is_flight: bool) -> "_SceneLayers":
        key = (spec.scene_id, spec.title, spec.pin_label, spec.kicker, spec.subtitle, is_flight, len(pixel_route),
               tuple(pixel_route[0]), tuple(pixel_route[-1]), self.hud_text, self.width, self.height)
        cached = self._layer_cache.get(key)
        if cached is not None:
            return cached
        sw, sh = self.width, self.height
        k = self.k
        kicker = spec.kicker if spec.kicker is not None else ("BY AIR" if is_flight else "BY ROAD")   # E11: planner copy wins
        if spec.subtitle is not None:                                                                   # E12
            subtitle = spec.subtitle or None
        else:
            subtitle = " · ".join(p.strip().title() for p in self.hud_text.replace("•", "·").split("·") if p.strip()) or None
        block = titles.lower_third_image(kicker, spec.title, subtitle, scrim_peak=TY.MAP_SCRIM_PEAK,
                                         shadow=TY.MAP_SHADOW, scale=k)
        if block.size != (sw, sh):
            block = block.resize((sw, sh), Image.LANCZOS)
        bb = block.getchannel("A").getbbox() or (0, 0, 1, 1)      # every non-zero pixel: no clipped scrim edge
        text_box = block.getchannel("A").point(lambda v: 255 if v > 180 else 0).getbbox() or bb
        block_layer = (block.crop(bb), (bb[0], bb[1]))

        pin = pixel_route[-1]
        pad = round(self.LABEL_PAD * k)
        label = self._text_layer(spec.pin_label, TY.GILL_REGULAR, TY.MAP_PIN_LABEL_SIZE, TY.MAP_PIN_LABEL_TRACK, k)
        # place the text itself (not its padded layer) beside the pin, then offset by the padding
        lx, ly = self.place_pin_label(pin, (label.width - 2 * pad, int(TY.MAP_PIN_LABEL_SIZE * 1.2 * k)),
                                      avoid=text_box, canvas=(sw, sh), margin_x=round(TY.MARGIN_X * k),
                                      margin_top=round(TY.MARGIN_TOP * k), margin_bottom=round(TY.MARGIN_BOTTOM * k), scale=k)
        lx, ly = lx - pad, ly - pad - TY.MAP_PIN_LABEL_SIZE * 0.15 * k
        coords = self._text_layer(self.format_coords(spec.to_lat, spec.to_lon), TY.GILL_REGULAR,
                                  TY.MAP_COORD_SIZE, TY.MAP_COORD_TRACK, k)
        coord_xy = (sw - TY.MARGIN_X * k - coords.width + pad,   # undo the layer's side padding
                    sh - TY.MARGIN_BOTTOM * k - (pad + TY.MAP_COORD_SIZE * k))   # baseline on the subtitle baseline
        cum = self.arc_lengths(pixel_route)
        ghost = self._ghost_layer(pixel_route)
        layers = _SceneLayers(block_layer, label, (lx, ly), coords, coord_xy, cum, ghost, text_box)
        self._layer_cache[key] = layers
        return layers

    LABEL_PAD = 44

    @staticmethod
    def _text_layer(text: str, spec, size: float, tracking: float, scale: float = 1.0) -> Image.Image:
        """A line of tokenised type with the map shadow, as a tight RGBA image. ``size`` is in 1x pixels and the layer is
        ``scale`` times that; supersampled 2x below 1.5x scale (see ``typography.supersample``)."""
        ss = TY.supersample(scale)
        s = ss * scale
        pad = round(MapAnimator.LABEL_PAD * scale)
        px = size * scale
        wpx = int(TY.text_width(text, spec, px, tracking)) + 2 * pad
        hpx = int(px * 1.5) + 2 * pad
        txt = Image.new("RGBA", (wpx * ss, hpx * ss), (0, 0, 0, 0))
        d = ImageDraw.Draw(txt)
        base = pad + px
        TY.draw_tracked(d, (pad * ss, base * ss), text, spec, px * ss, TY.OFF_WHITE + (255,), tracking)
        sh = TY.shadowed(txt, TY.MAP_SHADOW["blur"] * s, TY.MAP_SHADOW["opacity"], (0, TY.MAP_SHADOW["dy"] * s))
        # a faint local scrim keeps the name legible over bright coastline and cloud
        sc = TY.scrim(txt.size, wpx * ss / 2, hpx * ss / 2, wpx * ss / 2, hpx * ss / 2, 0.42)   # falls to 0 at the layer edge
        out = Image.alpha_composite(Image.alpha_composite(sc, sh), txt)
        return out if ss == 1 else out.resize((wpx, hpx), Image.LANCZOS)

    def _ghost_layer(self, pixel_route):
        """Faint full-route line (cropped RGBA + offset)."""
        pts = [tuple(map(float, p)) for p in pixel_route]
        x0, y0, w, h = self._bbox(pts, self._px(12))
        layer = Image.new("RGBA", (w, h), TY.OFF_WHITE + (0,))
        ImageDraw.Draw(layer).line([(x - x0, y - y0) for x, y in pts], fill=TY.OFF_WHITE + (95,),
                                   width=self._px(GHOST_W), joint="curve")
        return layer, (x0, y0)

    def _px(self, v: float) -> int:
        """A 1x pixel size as whole canvas pixels (at least 1)."""
        return max(1, int(round(v * self.k)))

    def _bbox(self, pts, pad: int):
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x0 = max(0, int(math.floor(min(xs))) - pad)
        y0 = max(0, int(math.floor(min(ys))) - pad)
        x1 = min(self.width, int(math.ceil(max(xs))) + pad)
        y1 = min(self.height, int(math.ceil(max(ys))) + pad)
        return x0, y0, max(1, x1 - x0), max(1, y1 - y0)

    @staticmethod
    def _paste(img: Image.Image, layer: Image.Image, xy, alpha: float = 1.0, dy: float = 0.0) -> None:
        if alpha <= 0.003:
            return
        if alpha < 0.997:
            a = layer.getchannel("A").point(lambda v: int(v * alpha))
            layer = layer.copy()
            layer.putalpha(a)
        img.paste(layer, (int(round(xy[0])), int(round(xy[1] + dy))), layer)

    def _draw_route(self, img: Image.Image, pts) -> None:
        """Glowing travelled route: dark casing + gold glow at 1x, gold core supersampled at 2x."""
        x0, y0, w, h = self._bbox(pts, self._px(36))
        loc = [(x - x0, y - y0) for x, y in pts]
        if len(loc) < 2:
            return
        core_w = self._px(ROUTE_CORE_W)
        shade = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(shade).line(loc, fill=(0, 0, 0, 120), width=core_w + self._px(8), joint="curve")
        shade = shade.filter(ImageFilter.GaussianBlur(3 * self.k))
        img.paste(shade, (x0, y0), shade)
        glow = Image.new("RGBA", (w, h), TY.ACCENT_GOLD + (0,))
        ImageDraw.Draw(glow).line(loc, fill=TY.ACCENT_GOLD + (150,), width=self._px(ROUTE_GLOW_W), joint="curve")
        glow = glow.filter(ImageFilter.GaussianBlur(ROUTE_GLOW_BLUR * self.k))
        img.paste(glow, (x0, y0), glow)
        k = 2                 # the core is always drawn at 2x and brought down: PIL does not anti-alias its lines
        core = Image.new("RGBA", (w * k, h * k), TY.GOLD_CORE + (0,))
        dc = ImageDraw.Draw(core)
        big = [(x * k, y * k) for x, y in loc]
        dc.line(big, fill=TY.GOLD_CORE + (255,), width=core_w * k, joint="curve")
        r = core_w * k / 2
        for cx, cy in (big[0], big[-1]):
            dc.ellipse([cx - r, cy - r, cx + r, cy + r], fill=TY.GOLD_CORE + (255,))
        core = core.resize((w, h), Image.LANCZOS)
        img.paste(core, (x0, y0), core)

    def _render_frame(
        self,
        spec: MapSceneSpec,
        basemap: Image.Image,
        pixel_route: List[Tuple[int, int]],
        progress: float,
        is_flight: bool,
    ) -> Image.Image:
        """One frame: ghost route, travelled glow, beacon, origin and destination pins,
        the lower-third title block, the destination label and the coordinate readout."""
        img = basemap.copy()
        if len(pixel_route) < 2:
            return img
        L = self._layers_for(spec, pixel_route, is_flight)
        draw = ImageDraw.Draw(img, "RGBA")

        # title block (the chapter lower-third) fades in over the first moments
        self._paste(img, L.block[0], L.block[1], min(1.0, progress / TEXT_FADE_IN))
        self._paste(img, L.ghost[0], L.ghost[1], 1.0)

        covered = self.beacon_progress(progress) * L.cum[-1]
        pts, head = self.point_at(pixel_route, L.cum, covered)
        self._draw_route(img, pts)

        # origin pin: a quiet ring
        K = self.k
        p1 = pixel_route[0]
        o_r = 8 * K
        draw.ellipse([p1[0] - o_r, p1[1] - o_r, p1[0] + o_r, p1[1] + o_r], fill=TY.OFF_WHITE + (235,),
                     outline=TY.ACCENT_GOLD + (255,), width=self._px(3))

        # destination pin + label + coordinates, appearing together
        t = min(1.0, max(0.0, (progress - PIN_AT[0]) / (PIN_AT[1] - PIN_AT[0])))
        a = 1.0 - (1.0 - t) ** 3                       # ease-out
        if a > 0.003:
            p2 = pixel_route[-1]
            ring = (PIN_R + 10 + 5 * math.sin(progress * 14.0)) * K
            draw.ellipse([p2[0] - ring, p2[1] - ring, p2[0] + ring, p2[1] + ring],
                         outline=TY.ACCENT_GOLD + (int(150 * a),), width=self._px(3))
            r = PIN_R * K * (0.6 + 0.4 * a)
            draw.ellipse([p2[0] - r, p2[1] - r, p2[0] + r, p2[1] + r], fill=TY.OFF_WHITE + (int(255 * a),),
                         outline=TY.ACCENT_GOLD + (int(255 * a),), width=self._px(4))
            self._paste(img, L.label, L.label_xy, a, dy=(1.0 - a) * 12 * K)
            self._paste(img, L.coords, L.coord_xy, a)

        # moving beacon
        pulse = math.sin(progress * 16.0)
        pr = (15 + 5 * pulse) * K
        draw.ellipse([head[0] - pr, head[1] - pr, head[0] + pr, head[1] + pr],
                     outline=TY.ACCENT_GOLD + (int(190 - 70 * pulse),), width=self._px(3))
        draw.ellipse([head[0] - o_r, head[1] - o_r, head[0] + o_r, head[1] + o_r], fill=(255, 255, 255, 255),
                     outline=TY.ACCENT_GOLD + (255,), width=self._px(3))
        return img


@dataclass
class _SceneLayers:
    """Per-scene pre-rendered text and route layers (built once, composited per frame)."""
    block: tuple                 # (RGBA crop, (x, y))
    label: Image.Image
    label_xy: tuple
    coords: Image.Image
    coord_xy: tuple
    cum: list
    ghost: tuple
    text_box: tuple              # bbox of the solid title-block text, for label collision
