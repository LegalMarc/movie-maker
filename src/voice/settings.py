"""Voice synthesis settings: the F5-TTS knobs and reference-audio preparation options.

Configured in the manifest (``story.yaml``) under ``voice:``::

    voice:
      preset: current          # a named bundle from PRESETS, optional
      speed: 1.1               # any field below overrides the preset

The defaults reproduce the v5 behaviour exactly (same cache keys), so nothing changes until a
preset is chosen. ``VoiceSettings.signature()`` is empty for the defaults and a short hash
otherwise; the synthesizer folds it into cache keys so a settings change re-synthesizes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import yaml


@dataclass(frozen=True)
class VoiceSettings:
    # --- F5 sampler ---
    speed: float = 1.0                 # >1 faster. Scales the total generated duration estimate
    nfe_step: int = 32                 # ODE steps. 16 fast and rough, 32 default, 48 to 64 smoother, slower
    cfg_strength: float = 2.0          # classifier-free guidance. Higher follows the reference and text harder
    sway_sampling_coef: float = -1.0   # -1 default; 0 disables sway sampling (uniform steps)
    seed: Optional[int] = None         # None = random each run (v5). Set for reproducible A/B
    # --- chunking and joins ---
    pause_sec: float = 0.25            # silence between sentences
    max_chunk_chars: int = 0           # 0 = one pass per sentence; else split long sentences at commas
    cross_fade_sec: float = 0.08       # used only between chunks of one sentence
    trim_silence: bool = False         # trim generated head and tail silence before joining
    target_rms: float = 0.0            # 0 = off (v5). 0.1 is F5's own default conditioning level
    # --- reference audio ---
    ref_start_sec: float = 0.0
    ref_duration_sec: float = 10.0
    ref_clean: bool = False            # high-pass, denoise, trim edges, level before use
    ref_text: str = ""                 # exact words spoken in the clip; "" = transcribe and cache
    ref_normalize: bool = False        # plain gain to RMS 0.1 on the raw stretch (no denoise, no EQ)
    ref_file: str = ""                 # file name in the voice sample dir ("" = whatever the caller passes, v5)
    # --- pauses by punctuation and post chain ---
    pause_comma_sec: float = 0.0       # >0: split sentences at commas and join clauses with this silence
    pause_paragraph_sec: float = 0.6   # silence between paragraphs (audition passages, multi-paragraph scripts)
    post: str = ""                     # "" = none, "natural" = gentle presence/air/de-ess/room chain (src/voice/polish.py)

    # ------------------------------------------------------------------

    def with_overrides(self, **kw: Any) -> "VoiceSettings":
        return replace(self, **kw)

    def signature(self) -> str:
        """Empty for the defaults, else a short stable hash of the non-default fields."""
        default = asdict(VoiceSettings())
        diff = {k: v for k, v in asdict(self).items() if v != default[k]}
        if not diff:
            return ""
        return hashlib.md5(json.dumps(diff, sort_keys=True).encode()).hexdigest()[:8]

    def sample_signature(self) -> str:
        """Only the fields that change what a single sentence sounds like (not the joins)."""
        keys = ("post", "pause_comma_sec", "ref_file", "ref_normalize", "speed", "nfe_step", "cfg_strength", "sway_sampling_coef", "seed", "max_chunk_chars", "cross_fade_sec",
                "trim_silence", "target_rms", "ref_start_sec", "ref_duration_sec", "ref_clean", "ref_text")
        d = asdict(self)
        return hashlib.md5(json.dumps({k: d[k] for k in keys}, sort_keys=True).encode()).hexdigest()[:10]

    @classmethod
    def from_mapping(cls, m: Optional[Mapping[str, Any]]) -> "VoiceSettings":
        m = dict(m or {})
        base = PRESETS.get(str(m.pop("preset")), cls()) if m.get("preset") else cls()
        m.pop("preset", None)
        # manifest-friendly aliases: voice: {reference: file, ref_start: s, ref_end: s}
        if "reference" in m:
            m["ref_file"] = m.pop("reference")
        if "ref_start" in m:
            m["ref_start_sec"] = float(m.pop("ref_start"))
        if "ref_end" in m:
            end = float(m.pop("ref_end"))
            m["ref_duration_sec"] = round(end - float(m.get("ref_start_sec", base.ref_start_sec)), 3)
        names = {f.name for f in fields(cls)}
        unknown = set(m) - names
        if unknown:
            raise ValueError(f"unknown voice settings: {', '.join(sorted(unknown))}; valid: {', '.join(sorted(names))}")
        return replace(base, **m)

    @classmethod
    def for_project(cls, project_dir: Union[str, Path]) -> "VoiceSettings":
        """Read the ``voice:`` section of ``<project_dir>/story.yaml`` (defaults if absent)."""
        p = Path(project_dir)
        story = p if p.is_file() else p / "story.yaml"
        if not story.exists():
            return cls()
        data = yaml.safe_load(story.read_text(encoding="utf-8")) or {}
        return cls.from_mapping(data.get("voice"))


#: Named bundles; pick one by name in the manifest's ``voice:`` block. None of them says which stretch of the voice
#: sample to use: set ``ref_start``, ``ref_end`` and ``ref_text`` there (without a text the clip is transcribed and cached).
PRESETS: Dict[str, VoiceSettings] = {
    "current": VoiceSettings(),
    "faster": VoiceSettings(speed=1.12),
    "fluent": VoiceSettings(speed=0.88, ref_clean=True, target_rms=0.1, trim_silence=True, pause_sec=0.2),
    "fluent_brisk": VoiceSettings(speed=0.95, ref_clean=True, target_rms=0.1, trim_silence=True, pause_sec=0.2),
    "polished": VoiceSettings(speed=0.88, nfe_step=48, cfg_strength=2.5, max_chunk_chars=90, ref_clean=True, target_rms=0.1,
                              trim_silence=True, pause_sec=0.2),
}
