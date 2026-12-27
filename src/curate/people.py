"""Principal people: who is this film about, found from the footage itself (D37).

Vision finds face rectangles in every asset's analysis thumbnail, each face is cropped with a margin and
described by a Vision feature print, and the descriptors are clustered (average-linkage agglomerative on
cosine distance). Clusters that recur across many assets are the principals, the people the film is about;
faces that join no recurrent cluster are strangers. Nothing here knows any names.

Limit, measured on a trip archive: Vision's generic feature print groups faces by appearance (eyewear,
framing, lighting) as much as by identity, so one recurrent cluster can mix both principals wearing
sunglasses. The model therefore counts recurrent faces in a frame ("both" means two or more), not named
identities. Results are cached per asset
under ``data/cache/people/``.

    model = PrincipalModel.build(assets)            # clusters every face in the pool
    model.presence(asset) -> Presence(principals={0, 1}, strangers=2, ...)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.core.config import CACHE_DIR
from src.core.models import MediaAsset

logger = logging.getLogger(__name__)

CACHE_VERSION = 1
MIN_FACE_PX = 56            # faces smaller than this (on the 768 px thumbnail) are too small to identify
FACE_MARGIN = 0.35          # crop margin around the face rectangle
CLUSTER_DISTANCE = 0.35     # average-linkage cosine distance threshold (calibrated on an 800-asset trip archive)
MIN_RECURRENT = 8          # a cluster is a principal when it spans at least this many assets
MAX_PRINCIPAL_CLUSTERS = 6
ASSIGN_DISTANCE = 0.45      # a face joins a principal when its distance to the centroid is under this
_DIR = Path(CACHE_DIR) / "people"


@dataclass
class Face:
    box: Tuple[float, float, float, float]   # x0, y0, x1, y1 normalised, top-left origin
    px: float                                 # face height in thumbnail pixels
    vec: np.ndarray


@dataclass
class Presence:
    principals: Set[int] = field(default_factory=set)   # indices of the recurrent clusters seen in the frame
    principal_faces: int = 0                             # faces that belong to a recurrent cluster
    strangers: int = 0
    faces: int = 0
    largest_px: float = 0.0


def _key(asset: MediaAsset, thumb: str) -> str:
    st = Path(thumb).stat()
    raw = f"v{CACHE_VERSION}|{asset.id}|{thumb}|{st.st_size}|{int(st.st_mtime)}"
    return hashlib.sha1(raw.encode()).hexdigest()


def _detect_faces(thumb: Path) -> List[Face]:
    import Vision
    from Foundation import NSURL
    from PIL import Image

    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(str(thumb)), None)
    req = Vision.VNDetectFaceRectanglesRequest.alloc().init()
    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(f"face detection failed: {err}")
    img = Image.open(thumb).convert("RGB")
    W, H = img.size
    faces: List[Face] = []
    for o in req.results() or []:
        bb = o.boundingBox()
        x0, x1 = bb.origin.x, bb.origin.x + bb.size.width
        y0, y1 = 1.0 - (bb.origin.y + bb.size.height), 1.0 - bb.origin.y
        px = (y1 - y0) * H
        if px < MIN_FACE_PX:
            continue
        mx, my = (x1 - x0) * FACE_MARGIN, (y1 - y0) * FACE_MARGIN
        box = (max(0.0, x0 - mx), max(0.0, y0 - my), min(1.0, x1 + mx), min(1.0, y1 + my))
        crop = img.crop((int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H))).resize((224, 224))
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            crop.save(f.name)
            path = f.name
        try:
            h2 = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(path), None)
            fp = Vision.VNGenerateImageFeaturePrintRequest.alloc().init()
            ok, err = h2.performRequests_error_([fp], None)
            obs = fp.results() if ok else None
            if not obs:
                continue
            v = np.frombuffer(bytes(obs[0].data()), dtype=np.float32).copy()
        finally:
            os.unlink(path)
        faces.append(Face((x0, y0, x1, y1), float(px), v))
    return faces


def is_cached(asset: MediaAsset) -> bool:
    """True when ``faces_of(asset)`` would be served from the cache. Never computes."""
    from src.curate.dedupe import cached_info

    info = cached_info(asset)
    return bool(info and not info.error and info.thumb_path and Path(info.thumb_path).exists()
                and (_DIR / f"{_key(asset, info.thumb_path)}.json").exists())


def faces_of(asset: MediaAsset) -> List[Face]:
    """Faces of an asset's representative frame with identity descriptors (cached)."""
    import objc
    from src.curate.dedupe import analyze

    info = analyze(asset)
    if info.error or not info.thumb_path:
        return []
    _DIR.mkdir(parents=True, exist_ok=True)
    k = _key(asset, info.thumb_path)
    meta, npy = _DIR / f"{k}.json", _DIR / f"{k}.npy"
    if meta.exists():
        d = json.loads(meta.read_text())
        vecs = np.load(npy) if d and npy.exists() else np.zeros((0, 0), np.float32)
        return [Face(tuple(f["box"]), f["px"], vecs[i]) for i, f in enumerate(d)]
    with objc.autorelease_pool():
        faces = _detect_faces(Path(info.thumb_path))
    meta.write_text(json.dumps([{"box": list(f.box), "px": f.px} for f in faces]))
    if faces:
        np.save(npy, np.stack([f.vec for f in faces]))
    return faces


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class PrincipalModel:
    """Clusters of recurring faces; the largest ``n`` are the principals."""

    def __init__(self, centroids: List[np.ndarray], cluster_sizes: List[int], all_sizes: List[int],
                 face_cache: Dict[str, List[Face]]):
        self.centroids = centroids            # unit vectors of the principal clusters, largest first
        self.sizes = cluster_sizes            # number of assets each principal appears in
        self.all_sizes = all_sizes            # sizes of every cluster found, largest first
        self._faces = face_cache

    @classmethod
    def build(cls, assets: Sequence[MediaAsset], workers: int = 6,
              distance: float = CLUSTER_DISTANCE) -> "PrincipalModel":
        from scipy.cluster.hierarchy import fcluster, linkage

        with ThreadPoolExecutor(max_workers=workers) as ex:
            faces = list(ex.map(faces_of, assets))
        cache = {a.id: f for a, f in zip(assets, faces)}
        flat = [(a.id, f) for a, fs in zip(assets, faces) for f in fs]
        if len(flat) < 2:
            return cls([], [], [], cache)
        X = np.stack([_unit(f.vec) for _, f in flat])
        Z = linkage(X, method="average", metric="cosine")
        lab = fcluster(Z, t=distance, criterion="distance")
        groups: Dict[int, List[int]] = {}
        for i, l in enumerate(lab):
            groups.setdefault(int(l), []).append(i)
        scored = []
        for idxs in groups.values():
            assets_in = {flat[i][0] for i in idxs}
            scored.append((len(assets_in), idxs))
        scored.sort(key=lambda t: -t[0])
        keep = [t for t in scored if t[0] >= MIN_RECURRENT][:MAX_PRINCIPAL_CLUSTERS]
        cents = [_unit(X[idxs].mean(axis=0)) for _, idxs in keep]
        return cls(cents, [s for s, _ in keep], [s for s, _ in scored], cache)

    def assign(self, face: Face) -> Optional[int]:
        if not self.centroids:
            return None
        v = _unit(face.vec)
        d = [1.0 - float(v @ c) for c in self.centroids]
        j = int(np.argmin(d))
        return j if d[j] <= ASSIGN_DISTANCE else None

    def presence(self, asset: MediaAsset) -> Presence:
        p = Presence()
        for f in self._faces.get(asset.id) or faces_of(asset):
            p.faces += 1
            p.largest_px = max(p.largest_px, f.px)
            j = self.assign(f)
            if j is None:
                p.strangers += 1
            else:
                p.principals.add(j)
                p.principal_faces += 1
        return p

    def members(self, assets: Sequence[MediaAsset], index: int, limit: int = 12) -> List[MediaAsset]:
        """Assets showing principal ``index``, largest face first (for contact sheets)."""
        out = []
        for a in assets:
            for f in self._faces.get(a.id, []):
                if self.assign(f) == index:
                    out.append((f.px, a))
                    break
        out.sort(key=lambda t: -t[0])
        return [a for _, a in out[:limit]]
