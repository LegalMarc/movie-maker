"""Apple Vision calls used by the film QA: faces (upright and rotated), horizon, feature prints, text boxes.

macOS only (pyobjc). Every call passes ``None`` as the options argument: on macOS 27 an empty dict raises
"key does not exist". Each function returns plain Python data so the decision logic in ``film_qa`` and ``visual``
can be tested with injected values and no Vision at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

# CGImagePropertyOrientation values: how the stored image must be turned to be shown upright.
ORIENT_UP = 1
ORIENT_RIGHT = 6   # stored image is shown after a 90 degree clockwise turn
ORIENT_LEFT = 8    # ... after a 90 degree counter-clockwise turn


def available() -> bool:
    try:
        import Quartz  # noqa: F401
        import Vision  # noqa: F401
        return True
    except Exception:
        return False


@dataclass
class Face:
    box: Tuple[float, float, float, float]   # x, y, w, h normalised, origin bottom left
    roll_deg: Optional[float]                # head roll as Vision reports it, None when the revision has none
    confidence: float

    @property
    def area(self) -> float:
        return self.box[2] * self.box[3]


@dataclass
class TextBox:
    text: str
    box: Tuple[float, float, float, float]   # x, y, w, h normalised, origin bottom left
    confidence: float


@dataclass
class FrameVision:
    """Everything the visual checks need from one frame."""
    faces_up: List[Face] = field(default_factory=list)       # as stored
    faces_cw: List[Face] = field(default_factory=list)       # after turning the frame 90 degrees clockwise
    faces_ccw: List[Face] = field(default_factory=list)      # after turning it 90 degrees counter-clockwise
    horizon_deg: Optional[float] = None                      # Vision's horizon angle, degrees, None when no horizon found
    vec: Optional[np.ndarray] = None                         # feature print


def _handler(path: Path, orientation: int = ORIENT_UP):
    import Vision
    from Foundation import NSURL

    url = NSURL.fileURLWithPath_(str(path))
    if orientation == ORIENT_UP:
        return Vision.VNImageRequestHandler.alloc().initWithURL_options_(url, None)
    return Vision.VNImageRequestHandler.alloc().initWithURL_orientation_options_(url, orientation, None)


def _faces(path: Path, orientation: int) -> List[Face]:
    import Vision

    req = Vision.VNDetectFaceRectanglesRequest.alloc().init()
    ok, err = _handler(path, orientation).performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(f"Vision face detection failed: {err}")
    out = []
    for o in req.results() or []:
        bb = o.boundingBox()
        roll = None
        try:
            r = o.roll()
            roll = float(r) * 180.0 / np.pi if r is not None else None
        except Exception:
            roll = None
        out.append(Face((float(bb.origin.x), float(bb.origin.y), float(bb.size.width), float(bb.size.height)), roll,
                        float(o.confidence())))
    return out


def faces_upright(path: Path) -> List[Face]:
    """Face rectangles of an upright image file (normalised boxes, origin bottom left)."""
    return _faces(Path(path), ORIENT_UP)


def analyze_frame(path: Path) -> FrameVision:
    """Faces as stored and with the frame turned both ways, the horizon, and the feature print of one still image."""
    import Vision

    path = Path(path)
    fv = FrameVision()
    fv.faces_up = _faces(path, ORIENT_UP)
    fv.faces_cw = _faces(path, ORIENT_RIGHT)
    fv.faces_ccw = _faces(path, ORIENT_LEFT)
    handler = _handler(path)
    hz = Vision.VNDetectHorizonRequest.alloc().init()
    fp = Vision.VNGenerateImageFeaturePrintRequest.alloc().init()
    ok, err = handler.performRequests_error_([hz, fp], None)
    if not ok:
        raise RuntimeError(f"Vision horizon or feature print failed: {err}")
    obs = hz.results() or []
    if obs:
        fv.horizon_deg = float(obs[0].angle()) * 180.0 / np.pi
    fps = fp.results() or []
    if fps:
        fv.vec = np.frombuffer(bytes(fps[0].data()), dtype=np.float32).copy()
    return fv


def recognize_text(path: Path, accurate: bool = True) -> List[TextBox]:
    """Text lines with normalised boxes (VNRecognizeTextRequest)."""
    import Vision

    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate if accurate else Vision.VNRequestTextRecognitionLevelFast)
    req.setUsesLanguageCorrection_(False)
    ok, err = _handler(Path(path)).performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(f"Vision text recognition failed: {err}")
    out = []
    for o in req.results() or []:
        cands = o.topCandidates_(1)
        if not cands:
            continue
        bb = o.boundingBox()
        out.append(TextBox(str(cands[0].string()), (float(bb.origin.x), float(bb.origin.y), float(bb.size.width), float(bb.size.height)),
                           float(cands[0].confidence())))
    return out
