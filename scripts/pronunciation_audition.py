"""Render a pronunciation audition for a name or word in the cloned narration voice.

Each option is announced by a system voice ("Option one."), then the cloned voice
speaks the carrier sentence with that respelling. Pick by ear, then set the winning
respelling under `pronunciations` in the project manifest.

Usage:
  python scripts/pronunciation_audition.py --word Elin \
      --variants Elin Elan Eelin Ehlin Ellin \
      --sentence "Thank you, {word}." --out data/outputs/audition.wav
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

from src.core.config import CACHE_DIR, VOICE_SAMPLE_DIR
from src.core.models import VoiceoverSegment
from src.voice.synthesizer import VoiceSynthesizer

NUMBERS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
SR = 48000


def _to_wav(src: Path, dst: Path) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                    "-ar", str(SR), "-ac", "1", str(dst)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--word", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--sentence", default="Thank you, {word}.")
    ap.add_argument("--voice-sample", type=Path, default=None)
    ap.add_argument("--allow-fallback", action="append", default=[], metavar="KIND",
                    help="accept a fallback instead of failing, e.g. say_voice (robot voice when no voice sample exists)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if len(args.variants) > len(NUMBERS):
        ap.error(f"at most {len(NUMBERS)} variants")

    sample = args.voice_sample or next(iter(sorted(Path(VOICE_SAMPLE_DIR).glob("*"))), None)
    synth = VoiceSynthesizer(CACHE_DIR, allow_fallbacks=args.allow_fallback)
    gap = None
    parts = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        gap = td / "gap.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        f"anullsrc=r={SR}:cl=mono", "-t", "0.6", str(gap)], check=True)
        for i, variant in enumerate(args.variants):
            idx_aiff, idx_wav = td / f"idx{i}.aiff", td / f"idx{i}.wav"
            subprocess.run(["say", "-o", str(idx_aiff), f"Option {NUMBERS[i]}."], check=True)
            _to_wav(idx_aiff, idx_wav)
            seg = VoiceoverSegment(segment_id=f"audition_{args.word.lower()}_{i}", chapter_id="audition",
                                   timeline_start_sec=0.0, duration_sec=0.0,
                                   script_text=args.sentence.format(word=variant))
            vo = synth.synthesize(seg, voice_sample_path=sample)
            vo_wav = td / f"vo{i}.wav"
            _to_wav(Path(vo), vo_wav)
            parts += [gap, idx_wav, gap, vo_wav]
        lst = td / "list.txt"
        lst.write_text("".join(f"file '{p}'\n" for p in parts + [gap]))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(lst), "-ar", str(SR), str(args.out)], check=True)
    for i, v in enumerate(args.variants):
        print(f"Option {NUMBERS[i]}: {v}")
    print(args.out)


if __name__ == "__main__":
    main()
