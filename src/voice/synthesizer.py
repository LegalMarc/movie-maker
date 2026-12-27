"""
Voice Cloning and Narration Synthesizer.
Interfaces with local F5-TTS zero-shot voice cloning (Apple Silicon MPS / CUDA / CPU) to synthesize
educational narration using the user's voice sample. The macOS `say` voice is a fallback that must be
allowed explicitly (``allow_fallbacks={"say_voice"}``); otherwise a failure raises ``FallbackNotAllowed``.
"""

import glob
import hashlib
import logging
import os
import re
import subprocess
import zlib
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Tuple, Union
import numpy as np

from src.core.fallbacks import SAY_VOICE, FallbackNotAllowed, FallbackPolicy
from src.core.models import VoiceoverSegment
from src.voice import markup
from src.voice.settings import VoiceSettings

logger = logging.getLogger(__name__)

# Spelling substitutions are applied ONLY to the text sent to the TTS model; display and
# script text keep the correct spelling. The map comes from the project manifest
# (``pronunciations``) and is empty by default.
PRONUNCIATIONS: dict = {}


def apply_pronunciations(text: str, mapping: Optional[dict] = None) -> str:
    """Return text with whole-word pronunciation respellings applied for the TTS model."""
    mapping = PRONUNCIATIONS if mapping is None else mapping
    for word, respelling in mapping.items():
        text = re.sub(rf"\b{re.escape(word)}\b", respelling, text)
    return text


SAMPLE_RATE = 24000      # F5 native rate
OUT_RATE = 44100         # broadcast rate for the files the mixer reads


_COMPOUND_NUMBER = re.compile(
    r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-(one|two|three|four|five|six|seven|eight|nine)\b", re.I)


def split_sentences(text: str) -> List[str]:
    """Sentences for per-sentence synthesis (split after . ! ? followed by whitespace)."""
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    return parts or ([text.strip()] if text.strip() else [])


class VoiceSynthesizer:
    """Synthesizes educational narration using local voice cloning or TTS.

    Spoken text = the pronunciation lexicon (``lexicon``, or ``project_dir/lexicon.yaml``) plus the
    manifest ``pronunciations`` map applied to the script. Display text is never changed. Cache keys
    use the spoken text, so only lines containing a changed word re-synthesize.

    F5 failures and a missing voice sample raise ``FallbackNotAllowed`` unless ``allow_fallbacks`` contains
    ``"say_voice"`` (or is a ``FallbackPolicy`` that allows it). Fallback audio is cached under a name no F5 result
    can have (``*_say.wav``) and every use is logged and listed in ``fallback_events``.
    """

    def __init__(self, cache_dir: Path, voice_worker_url: Optional[str] = None, pronunciations: Optional[dict] = None,
                 lexicon=None, settings: Optional[VoiceSettings] = None, project_dir: Optional[Path] = None,
                 include_unreviewed: bool = False, allow_fallbacks: Union[FallbackPolicy, Iterable[str], None] = ()):
        self.fallbacks = FallbackPolicy.coerce(allow_fallbacks)
        self.pronunciations = dict(pronunciations or {})
        self.cache_dir = Path(cache_dir) / "voiceover"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.voice_worker_url = voice_worker_url or "http://localhost:8002/synthesize"
        if project_dir is not None:
            from src.voice.lexicon import Lexicon

            lexicon = lexicon if lexicon is not None else Lexicon.load(project_dir, self.pronunciations or None)
            settings = settings if settings is not None else VoiceSettings.for_project(project_dir)
        self.lexicon = lexicon
        self.settings = settings or VoiceSettings()
        self.include_unreviewed = include_unreviewed

        # Cached F5-TTS components (loaded lazily)
        self._f5_model = None
        self._f5_vocoder = None
        self._device = None
        self._ref_audio_path: Optional[Path] = None
        self._ref_text: Optional[str] = None
        self._ref_tensor = None
        self._f5_lease = None

    def close(self) -> None:
        """Release the F5 memory lease. The lease also ends with the process and when this object is collected."""
        lease, self._f5_lease = self._f5_lease, None
        if lease is not None:
            lease.release()

    @property
    def allow_fallbacks(self) -> frozenset:
        return self.fallbacks.allowed

    @property
    def fallback_events(self) -> List[dict]:
        """Every fallback this synthesizer used (and the policy it shares), for the render report."""
        return self.fallbacks.events

    # ----- spoken text -----------------------------------------------------------

    def spoken_text(self, text: str) -> str:
        """The text the model receives: lexicon respellings, then the manifest map."""
        if self.lexicon is not None:
            text = self.lexicon.respell(text, include_unreviewed=self.include_unreviewed)
        # F5 voices the hyphen of "forty-six" as a pause and a restart ("forty ... six"); say compound numbers plainly
        text = _COMPOUND_NUMBER.sub(r"\1 \2", text)
        return apply_pronunciations(text, self.pronunciations)

    def script_hash(self, spoken_text: str) -> str:
        """The 8 hex digits that name a cached narration file: the spoken text plus the settings signature when not default."""
        sig = self.settings.signature()
        return hashlib.md5((spoken_text + (f"|{sig}" if sig else "")).encode("utf-8")).hexdigest()[:8]

    # ----- segments --------------------------------------------------------------

    def synthesize(
        self,
        segment: VoiceoverSegment,
        voice_sample_path: Optional[Path] = None,
    ) -> Path:
        """
        Synthesizes a narration segment with local F5-TTS zero-shot voice cloning.
        If F5 fails or there is no voice sample, raises ``FallbackNotAllowed`` unless ``say_voice`` is allowed,
        in which case the macOS `say -v Daniel` voice is used and cached as ``<id>_<hash>_say.wav``.
        Returns path to generated .wav audio file and updates segment duration.
        """
        # Hash the text the model actually receives. Unaffected text with default settings hashes
        # exactly as before; non-default settings add a signature so a change re-synthesizes.
        spoken_text = self.spoken_text(segment.script_text)
        script_hash = self.script_hash(spoken_text)
        output_wav = self.cache_dir / f"{segment.segment_id}_{script_hash}.wav"
        say_wav = self.cache_dir / f"{segment.segment_id}_{script_hash}_say.wav"   # never the F5 name
        if output_wav.exists() and output_wav.stat().st_size > 1000:
            segment.audio_file_path = str(output_wav)
            segment.duration_sec = self._get_audio_duration(output_wav)
            return output_wav

        # 1. Native F5-TTS voice cloning on Apple Silicon MPS
        cause: Optional[Exception] = None
        if voice_sample_path and Path(voice_sample_path).exists():
            try:
                success = self._synthesize_f5_tts(spoken_text, output_wav, Path(voice_sample_path))
                if success and output_wav.exists():
                    segment.audio_file_path = str(output_wav)
                    segment.duration_sec = self._get_audio_duration(output_wav)
                    logger.info(f"Synthesized cloned voice via F5-TTS: {segment.segment_id} ({segment.duration_sec:.1f}s)")
                    return output_wav
                reason = "F5-TTS produced no audio"
            except Exception as e:
                output_wav.unlink(missing_ok=True)   # never leave a partial file under the F5 name
                cause, reason = e, f"F5-TTS failed: {type(e).__name__}: {e}"
        elif voice_sample_path:
            reason = f"voice sample not found: {voice_sample_path}"
        else:
            reason = "no voice sample given"

        # 2. macOS `say`, only when allowed; raises FallbackNotAllowed otherwise
        self._use_say(f"narration segment {segment.segment_id}", reason, cause)
        if not (say_wav.exists() and say_wav.stat().st_size > 1000):
            self._synthesize_local_fallback(markup.strip_markup(segment.script_text), say_wav)
        segment.audio_file_path = str(say_wav)
        segment.duration_sec = self._get_audio_duration(say_wav)
        return say_wav

    def _use_say(self, where: str, reason: str, cause: Optional[Exception] = None) -> None:
        """Record the `say` fallback, or raise ``FallbackNotAllowed`` (chained to the F5 error) when it is not allowed."""
        try:
            self.fallbacks.use(SAY_VOICE, where, reason)
        except FallbackNotAllowed as e:
            raise e from cause

    def synthesize_sentences(self, text: str, voice_sample_path: Optional[Path] = None) -> List[Tuple[str, Path, float]]:
        """Synthesize ``text`` one sentence at a time, for sentence-level picture alignment.

        Returns ``[(sentence, wav_path, duration_sec), ...]`` in order. ``sentence`` is the ORIGINAL
        script sentence (display spelling); the audio was made from its respelled form. Each wav is
        44.1 kHz stereo, edge-trimmed when ``settings.trim_silence`` is on, and cached per sentence, so
        editing one sentence only re-synthesizes that sentence. Sentence ``i`` starts at
        ``sum(d_j + settings.pause_sec for j < i)`` in the joined narration (``synthesize`` joins them
        with exactly that pause).
        """
        out: List[Tuple[str, Path, float]] = []
        for sentence in split_sentences(text):
            wav = self._sentence_wav(self.spoken_text(sentence), voice_sample_path)
            out.append((markup.strip_markup(sentence), wav, self._get_audio_duration(wav)))
        return out

    # ----- reference -------------------------------------------------------------

    def _ref_key(self) -> str:
        st = self.settings
        if (st.ref_start_sec, st.ref_duration_sec, st.ref_clean, st.ref_text, st.ref_file, st.ref_normalize) == (0.0, 10.0, False, "", "", False):
            return "10s"  # legacy file names: keeps the existing prepared clip and its transcript
        raw = f"{st.ref_start_sec}|{st.ref_duration_sec}|{st.ref_clean}|{st.ref_text}|{st.ref_file}|{st.ref_normalize}"
        return hashlib.md5(raw.encode()).hexdigest()[:8]

    def _prepare_f5_reference(self, raw_sample_path: Path) -> bool:
        """Prepares a reference audio clip and its exact transcript for F5-TTS per ``settings``."""
        if self._ref_audio_path and self._ref_audio_path.exists() and self._ref_text:
            return True
        st = self.settings
        if st.ref_file:  # explicit manifest choice; never switched silently
            from src.core.config import VOICE_SAMPLE_DIR

            chosen = Path(st.ref_file)
            chosen = chosen if chosen.is_absolute() else Path(VOICE_SAMPLE_DIR) / chosen
            if not chosen.exists():
                raise FileNotFoundError(f"voice reference not found: {chosen}")
            raw_sample_path = chosen
        key = self._ref_key()
        ref_wav = self.cache_dir / f"voice_ref_{key}.wav"
        ref_txt_path = self.cache_dir / f"voice_ref_{key}.txt"

        # 1. Extract the clip at 24kHz mono (optionally cleaned: high-pass, denoise, edge-trim)
        if not ref_wav.exists():
            cmd = ["ffmpeg", "-y", "-ss", str(st.ref_start_sec), "-t", str(st.ref_duration_sec), "-i", str(raw_sample_path)]
            if st.ref_clean:
                trim = "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.08"
                cmd += ["-af", f"highpass=f=80,afftdn=nf=-45,{trim},areverse,{trim},areverse,"
                                "loudnorm=I=-23:TP=-2:LRA=7"]
            cmd += ["-ar", "24000", "-ac", "1", str(ref_wav)]
            subprocess.run(cmd, check=True, capture_output=True)
            if st.ref_normalize and not st.ref_clean:
                import soundfile as sf

                y, sr = sf.read(str(ref_wav))
                rms = float(np.sqrt(np.mean(y ** 2)))
                if rms > 0:
                    y = y * min(0.1 / rms, 0.95 / max(float(np.max(np.abs(y))), 1e-9))
                    sf.write(str(ref_wav), y, sr)

        # 2. The transcript: given in settings, cached, or transcribed locally
        if st.ref_text:
            text = st.ref_text.strip()
        elif ref_txt_path.exists():
            text = ref_txt_path.read_text(encoding="utf-8").strip()
        else:
            text = self._transcribe_reference(ref_wav)
            ref_txt_path.write_text(text, encoding="utf-8")
            logger.info(f"Transcribed voice reference: '{text}'")

        self._ref_audio_path = ref_wav
        self._ref_text = text
        return True

    @staticmethod
    def _transcribe_reference(ref_wav: Path) -> str:
        try:
            from src.audio.transcribe import transcribe

            t = transcribe(ref_wav)
            text = " ".join(seg.text.strip() for seg in t.segments).strip()
            if text:
                return text
        except Exception as e:
            logger.info(f"mlx whisper unavailable for reference transcription ({e}); using whisper-tiny")
        try:
            from transformers import pipeline
            pipe = pipeline("automatic-speech-recognition", model="openai/whisper-tiny")
            return pipe(str(ref_wav))["text"].strip()
        except Exception as e:
            logger.warning(f"Whisper reference transcription failed: {e}")
            return "This is a sample of my voice so that you can clone it and make a narration of a video."

    def _load_f5_model(self):
        """Loads F5-TTS model weights and vocoder once into GPU memory."""
        if self._f5_model is not None:
            return

        # The model stays resident for this object's lifetime, so the memory lease does too (src/core/jobs.py).
        if self._f5_lease is None:
            import weakref
            from src.core.jobs import acquire

            self._f5_lease = acquire("f5", description="F5-TTS narration model")
            weakref.finalize(self, self._f5_lease.release)

        import torch
        from f5_tts.infer.utils_infer import load_model, load_vocoder
        from f5_tts.model import DiT

        self._device = "mps" if torch.backends.mps.is_available() else "cpu"
        logger.info(f"Loading F5-TTS on device: {self._device}")

        ckpt_files = glob.glob(
            os.path.expanduser("~/.cache/huggingface/hub/models--SWivid--F5-TTS/**/model_1250000.safetensors"),
            recursive=True,
        )
        if not ckpt_files:
            raise FileNotFoundError("F5-TTS checkpoint model_1250000.safetensors not found in HuggingFace cache.")

        model_cfg = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
        self._f5_model = load_model(DiT, model_cfg, ckpt_path=ckpt_files[0], mel_spec_type="vocos", device=self._device)
        self._f5_vocoder = load_vocoder(is_local=False, device=self._device)

    def _ref_audio(self, voice_sample_path: Path):
        """(tensor on device, ref_text) for the prepared reference, loaded once."""
        import soundfile as sf
        import torch
        import torchaudio

        self._prepare_f5_reference(voice_sample_path)
        self._load_f5_model()
        ref_text = self._ref_text
        if len(ref_text[-1].encode("utf-8")) == 1:
            ref_text = ref_text + " "
        if self._ref_tensor is None:
            # soundfile, not torchaudio.load: recent torchaudio decodes through torchcodec, which fails to load
            # when its FFmpeg build does not match the installed one.
            data, sr = sf.read(str(self._ref_audio_path), dtype="float32", always_2d=True)
            audio = torch.from_numpy(data.T.copy())
            if audio.shape[0] > 1:
                audio = torch.mean(audio, dim=0, keepdim=True)
            if sr != SAMPLE_RATE:
                audio = torchaudio.transforms.Resample(sr, SAMPLE_RATE)(audio)
            self._ref_tensor = audio.to(self._device)
        return self._ref_tensor, ref_text

    # ----- F5 -------------------------------------------------------------------

    def _sentence_path(self, spoken: str, have_sample: bool) -> Path:
        """Where the cached wav of one spoken sentence lives (it may not exist)."""
        ref = self._ref_key() if have_sample else "say"   # a `say` wav never shares a key with F5 output
        key = hashlib.md5(f"{spoken}|{self.settings.sample_signature()}|{ref}".encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / "sentences" / f"s_{key}.wav"

    def _sentence_wav(self, spoken: str, voice_sample_path: Optional[Path]) -> Path:
        """Cached 44.1 kHz stereo wav for one spoken sentence. Delivery markup ([pause], *emphasis*, [mood]) is honoured
        here and is part of the cache key because the key is the spoken text with its markup."""
        sdir = self.cache_dir / "sentences"
        sdir.mkdir(exist_ok=True)
        have_sample = bool(voice_sample_path and Path(voice_sample_path).exists())
        out = self._sentence_path(spoken, have_sample)
        if not have_sample:  # checked before the cache, so a cached `say` wav cannot leak into a strict render
            reason = f"voice sample not found: {voice_sample_path}" if voice_sample_path else "no voice sample given"
            self._use_say(f"sentence {spoken[:60]!r}", reason)
        if out.exists() and out.stat().st_size > 1000:
            return out
        if have_sample:
            wav = self._synthesize_marked(spoken, Path(voice_sample_path)) if markup.has_markup(spoken) \
                else self._synthesize_chunked(spoken, Path(voice_sample_path))
            self._write_wav(wav, out)
        else:
            self._synthesize_local_fallback(markup.strip_markup(spoken), out)
        return out

    def _synthesize_marked(self, spoken: str, voice_sample_path: Path) -> np.ndarray:
        """Voice a sentence with delivery markup: pauses are exact silence, emphasised words are split out and voiced
        slightly slower after a short break (approximation), mood tags are ignored by F5."""
        from dataclasses import replace

        parts: List[np.ndarray] = []
        for item in markup.parse(spoken):
            if item.kind == "pause":
                parts.append(np.zeros(int(item.seconds * SAMPLE_RATE), dtype=np.float32))
                continue
            pieces = _split_emphasis(item.text, item.emphasis)
            for text, emphasised in pieces:
                if emphasised:
                    parts.append(np.zeros(int(markup.EMPHASIS_GAP_SEC * SAMPLE_RATE), dtype=np.float32))
                    saved = self.settings
                    self.settings = replace(saved, speed=saved.speed * markup.EMPHASIS_SPEED, pause_comma_sec=0.0)
                    try:
                        parts.append(trim_silence(self._synthesize_chunked(text, voice_sample_path), SAMPLE_RATE))
                    finally:
                        self.settings = saved
                else:
                    parts.append(self._synthesize_chunked(text, voice_sample_path))
        return np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)

    def _synthesize_chunked(self, sentence: str, voice_sample_path: Path) -> np.ndarray:
        st = self.settings
        ref_audio, ref_text = self._ref_audio(voice_sample_path)
        pieces = [sentence]
        gap = 0
        if st.pause_comma_sec > 0:
            pieces = _clauses(sentence)
            gap = int(st.pause_comma_sec * SAMPLE_RATE)
        elif st.max_chunk_chars and len(sentence) > st.max_chunk_chars:
            pieces = _chunk_at_commas(sentence, st.max_chunk_chars)
        wavs = [self._synthesize_single_phrase(ref_audio, ref_text, p) for p in pieces]
        wavs = [trim_silence(w, SAMPLE_RATE) if (st.trim_silence or gap) else w for w in wavs]
        wav = wavs[0]
        for nxt in wavs[1:]:
            if gap:  # comma: a short real pause between independently voiced clauses
                wav = np.concatenate([wav, np.zeros(gap, dtype=wav.dtype), nxt])
            else:
                wav = crossfade(wav, nxt, int(st.cross_fade_sec * SAMPLE_RATE))
        if st.post:
            from src.voice.polish import CHAINS, apply_chain

            wav = apply_chain(wav, SAMPLE_RATE, CHAINS[st.post])
        return wav

    @staticmethod
    def _write_wav(wav24: np.ndarray, out: Path) -> None:
        """Write a 24 kHz mono float array as 44.1 kHz stereo wav."""
        import soundfile as sf

        raw = out.with_name(f"raw_{out.name}")
        sf.write(raw, wav24, SAMPLE_RATE)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-ar", str(OUT_RATE), "-ac", "2", str(out)],
                       check=True, capture_output=True)
        raw.unlink(missing_ok=True)

    def _synthesize_f5_tts(self, text: str, output_wav: Path, voice_sample_path: Path) -> bool:
        """Synthesizes spoken text sentence by sentence (each cached) and joins them with the pause."""
        import soundfile as sf

        sentences = split_sentences(text)
        if not sentences:
            return False
        pause = int(OUT_RATE * self.settings.pause_sec)
        chunks: List[np.ndarray] = []
        for sentence in sentences:
            data, sr = sf.read(str(self._sentence_wav(sentence, voice_sample_path)), dtype="float32", always_2d=True)
            chunks.append(data)
            chunks.append(np.zeros((pause, data.shape[1]), dtype=np.float32))
        sf.write(str(output_wav), np.concatenate(chunks), OUT_RATE, subtype="PCM_16")
        return True

    def _synthesize_single_phrase(self, ref_audio_tensor, ref_text: str, phrase: str, speed: Optional[float] = None) -> np.ndarray:
        """Synthesizes a single phrase directly without multi-threaded command buffer collisions."""
        import torch
        from f5_tts.infer.utils_infer import convert_char_to_pinyin

        st = self.settings
        speed = st.speed if speed is None else speed
        if st.seed is not None:
            seed = (st.seed + zlib.crc32(phrase.encode("utf-8"))) & 0x7FFFFFFF
            torch.manual_seed(seed)
            if self._device == "mps":
                torch.mps.manual_seed(seed)

        cond = ref_audio_tensor
        rms = float(torch.sqrt(torch.mean(torch.square(cond))))
        scale_back = st.target_rms > 0 and 0 < rms < st.target_rms
        if scale_back:
            cond = cond * st.target_rms / rms

        hop_length = 256
        ref_audio_len = cond.shape[-1] // hop_length
        ref_text_len = len(ref_text.encode("utf-8"))
        gen_text_len = len(phrase.encode("utf-8"))
        duration = ref_audio_len + int(ref_audio_len / max(1, ref_text_len) * gen_text_len / speed)

        final_text_list = convert_char_to_pinyin([ref_text + phrase])

        with torch.inference_mode():
            generated, _ = self._f5_model.sample(
                cond=cond,
                text=final_text_list,
                duration=duration,
                steps=st.nfe_step,
                cfg_strength=st.cfg_strength,
                sway_sampling_coef=st.sway_sampling_coef,
            )
            if self._device == "mps":
                torch.mps.synchronize()
            generated = generated.to(torch.float32)[:, ref_audio_len:, :].permute(0, 2, 1)
            wav = self._f5_vocoder.decode(generated).squeeze().cpu().numpy()
            if self._device == "mps":
                torch.mps.synchronize()
            if scale_back:
                wav = wav * rms / st.target_rms
            return wav

    def _synthesize_local_fallback(self, text: str, output_wav: Path):
        """Uses macOS `say` command with a natural voice and converts to standard WAV. Raises when it cannot."""
        temp_aiff = output_wav.with_suffix(".aiff")
        try:
            subprocess.run(["say", "-v", "Daniel", "-o", str(temp_aiff), text], check=True, capture_output=True)
            subprocess.run(["ffmpeg", "-y", "-i", str(temp_aiff), "-ar", "44100", "-ac", "2", str(output_wav)],
                           check=True, capture_output=True)
        except Exception as e:
            output_wav.unlink(missing_ok=True)
            raise RuntimeError(f"macOS `say` fallback failed for {output_wav.name}: {e}") from e
        finally:
            temp_aiff.unlink(missing_ok=True)

    @staticmethod
    def _get_audio_duration(wav_path: Path) -> float:
        """Probes audio duration via ffprobe. Raises ``RuntimeError`` when the file cannot be probed."""
        cmd = [
            "ffprobe", "-v", "quiet",
            "-show_entries", "format=duration",
            "-of", "csv=p=0",
            str(wav_path),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return float(res.stdout.strip())
        except Exception as e:
            raise RuntimeError(f"cannot probe the duration of {wav_path}: {e}") from e


def trim_silence(wav: np.ndarray, sr: int, threshold_db: float = -42.0, head_sec: float = 0.05, tail_sec: float = 0.12) -> np.ndarray:
    """Trim leading and trailing samples below ``threshold_db`` (relative to the peak), keeping a short margin."""
    if wav.size == 0:
        return wav
    peak = float(np.max(np.abs(wav)))
    if peak <= 0:
        return wav
    thr = peak * 10 ** (threshold_db / 20)
    idx = np.nonzero(np.abs(wav) > thr)[0]
    if idx.size == 0:
        return wav
    a = max(0, int(idx[0]) - int(head_sec * sr))
    b = min(len(wav), int(idx[-1]) + int(tail_sec * sr))
    return wav[a:b]


def crossfade(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """Join two mono arrays with an ``n``-sample linear cross-fade (plain concat when n is 0)."""
    n = min(n, len(a), len(b))
    if n <= 0:
        return np.concatenate([a, b])
    fade = np.linspace(0.0, 1.0, n, dtype=a.dtype)
    return np.concatenate([a[:-n], a[-n:] * (1 - fade) + b[:n] * fade, b[n:]])


def _split_emphasis(text: str, emphasis) -> List[Tuple[str, bool]]:
    """[(text, is_emphasised)] splitting ``text`` around each emphasised phrase, in order."""
    if not emphasis:
        return [(text, False)]
    pat = "(" + "|".join(re.escape(e) for e in emphasis) + ")"
    out: List[Tuple[str, bool]] = []
    for piece in re.split(pat, text):
        if not piece.strip():
            continue
        out.append((piece.strip(), piece in emphasis))
    return out


def _clauses(sentence: str, min_words: int = 3) -> List[str]:
    """Split at commas, semicolons and colons; a clause shorter than ``min_words`` joins its neighbour."""
    parts = [p for p in re.split(r"(?<=[,;:])\s+", sentence) if p]
    out: List[str] = []
    for p in parts:
        if out and (len(p.split()) < min_words or len(out[-1].split()) < min_words):
            out[-1] = f"{out[-1]} {p}"
        else:
            out.append(p)
    return out


def _chunk_at_commas(sentence: str, max_chars: int) -> List[str]:
    """Greedy split at comma/semicolon boundaries into pieces of at most ``max_chars`` where possible."""
    parts = re.split(r"(?<=[,;:])\s+", sentence)
    chunks: List[str] = []
    cur = ""
    for p in parts:
        if cur and len(cur) + 1 + len(p) > max_chars:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}".strip()
    if cur:
        chunks.append(cur)
    return chunks
