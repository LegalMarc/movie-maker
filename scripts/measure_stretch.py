"""Measure time-stretch quality on real cue audio (read only on the input).

    python scripts/measure_stretch.py <cue.wav> [<cue.wav> ...] [--ratios 0.97 1.03]

For each method in ``src.music.stretch.METHODS`` and each ratio the script reports, against the
original: tempo ratio (should be 1/ratio), pitch shift in cents (tuning estimate), spectral
flatness change, onset strength mean and crest (transient sharpness) change, envelope flutter
change (amplitude modulation 8 to 40 Hz, the signature of overlap-add repetition) and the
round-trip log spectral error (stretch by r, then by 1/r, against the original). Numbers go to
stdout as a table.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.music import stretch as st  # noqa: E402

SR = 48000


def _mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim == 2 else x


def _mel_db(m: np.ndarray) -> np.ndarray:
    import librosa

    S = librosa.feature.melspectrogram(y=m, sr=SR, n_fft=2048, hop_length=512, n_mels=96, fmax=16000)
    return librosa.power_to_db(S, ref=1.0, top_db=80.0)


def features(x: np.ndarray) -> dict:
    import librosa

    m = _mono(x).astype("float32")
    flat = float(np.mean(librosa.feature.spectral_flatness(y=m, n_fft=2048, hop_length=512)))
    env = librosa.onset.onset_strength(y=m, sr=SR, hop_length=512)
    crest = float(np.percentile(env, 98) / (np.mean(env) + 1e-9))
    tuning = float(librosa.estimate_tuning(y=m, sr=SR)) * 100.0  # cents
    cent = float(np.mean(librosa.feature.spectral_centroid(y=m, sr=SR, n_fft=2048, hop_length=512)))
    from src.audio.beats import beat_grid_from_samples

    g = beat_grid_from_samples(m, SR)
    tempo = 60.0 / float(np.median(np.diff(g.beats))) if len(g.beats) > 4 else g.tempo  # median beat interval, finer than the tempo bins
    # amplitude flutter: share of 10 ms RMS envelope energy between 8 and 40 Hz
    hop = SR // 100
    n = len(m) // hop
    rms = np.sqrt(np.mean(m[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9
    r = np.log(rms)
    r = r - r.mean()
    sp = np.abs(np.fft.rfft(r * np.hanning(len(r)))) ** 2
    fr = np.fft.rfftfreq(len(r), 0.01)
    flutter = float(sp[(fr >= 8) & (fr <= 40)].sum() / (sp[(fr >= 0.5) & (fr <= 40)].sum() + 1e-12))
    return {"flat": flat, "crest": crest, "tuning_c": tuning, "centroid": cent, "tempo": tempo, "flutter": flutter}


def round_trip_error(x: np.ndarray, y: np.ndarray) -> float:
    a, b = _mel_db(_mono(x)), _mel_db(_mono(y))
    n = min(a.shape[1], b.shape[1])
    return float(np.sqrt(np.mean((a[:, :n] - b[:, :n]) ** 2)))


def main(argv=None) -> int:
    import soundfile as sf

    ap = argparse.ArgumentParser()
    ap.add_argument("wav", nargs="+", type=Path)
    ap.add_argument("--ratios", nargs="+", type=float, default=[0.97, 1.03])
    ap.add_argument("--methods", nargs="+", default=[m for m in st.METHODS if m != "rubberband" or st.have_rubberband_filter()])
    ap.add_argument("--seconds", type=float, default=40.0, help="analyse this many seconds from the start of each file")
    args = ap.parse_args(argv)

    hdr = f"{'cue':34s} {'method':10s} {'ratio':>6s} {'tempo x':>8s} {'pitch c':>8s} {'flat x':>7s} {'crest x':>8s} {'cent x':>7s} {'flutter x':>9s} {'rt dB':>6s} {'sec':>5s}"
    print(hdr)
    for path in args.wav:
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        assert sr == SR, f"{path} is {sr} Hz"
        x = x[: int(args.seconds * SR)]
        f0 = features(x)
        for method in args.methods:
            for r in args.ratios:
                t0 = time.time()
                y = st.time_stretch(x, r, SR, method)
                dt = time.time() - t0
                back = st.time_stretch(y, 1.0 / r, SR, method)
                f1 = features(y)
                tx = f1["tempo"] / f0["tempo"]
                while tx > 1.5:  # the beat tracker sometimes counts double or half time on one of the two
                    tx /= 2.0
                while tx < 0.67:
                    tx *= 2.0
                print(f"{path.stem[:34]:34s} {method:10s} {r:6.2f} {tx:8.3f} {f1['tuning_c'] - f0['tuning_c']:+8.1f} "
                      f"{f1['flat'] / f0['flat']:7.3f} {f1['crest'] / f0['crest']:8.3f} {f1['centroid'] / f0['centroid']:7.3f} "
                      f"{f1['flutter'] / (f0['flutter'] + 1e-12):9.3f} {round_trip_error(x, back):6.2f} {dt:5.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
