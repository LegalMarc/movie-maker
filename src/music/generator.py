"""
Local Generative AI Music Engine powered by Meta MusicGen.
Generates broadcast-quality, royalty-free instrumental soundtracks
using local Apple Silicon GPU (MPS) or CPU.
"""

import logging
from pathlib import Path
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)


class MusicGenerator:
    """Generates original, royalty-free soundtracks from text prompts using Meta MusicGen."""

    def __init__(
        self,
        cache_dir: Path,
        model_id: str = "facebook/musicgen-small",
        device: Optional[str] = None,
    ):
        self.cache_dir = Path(cache_dir) / "music"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_id = model_id
        self._device = device
        self._model = None
        self._processor = None

    def _get_device(self) -> str:
        if self._device:
            return self._device
        try:
            import torch
            if torch.backends.mps.is_available():
                return "mps"
            elif torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        return "cpu"

    def load_model(self):
        """Lazy loads the MusicGen model and processor."""
        if self._model is not None:
            return

        import torch
        from transformers import AutoProcessor, MusicgenForConditionalGeneration

        device = self._get_device()
        logger.info(f"Loading MusicGen ({self.model_id}) on device: {device}...")
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = MusicgenForConditionalGeneration.from_pretrained(self.model_id)
        if device in ("mps", "cuda"):
            self._model.to(torch.device(device))

    def generate(
        self,
        prompt: str,
        duration_sec: float = 30.0,
        output_path: Optional[Path] = None,
    ) -> Path:
        """
        Generates a soundtrack matching the prompt and duration.
        MusicGen native context window supports up to 1500 tokens (~30s).
        For durations > 30s, generates a full 30s theme and extends it via seamless looping.
        """
        import shutil
        import subprocess
        import scipy.io.wavfile
        import torch

        self.load_model()
        device = self._get_device()

        # Cap at model max window: 1500 tokens (~30.0 seconds)
        tokens_to_generate = min(int(duration_sec * 50), 1500)
        logger.info(f"Generating music for prompt: '{prompt}' ({tokens_to_generate} tokens)...")

        inputs = self._processor(
            text=[prompt],
            padding=True,
            return_tensors="pt",
        )
        if device in ("mps", "cuda"):
            inputs = {k: v.to(torch.device(device)) for k, v in inputs.items()}

        with torch.no_grad():
            audio_values = self._model.generate(
                **inputs,
                max_new_tokens=tokens_to_generate,
                do_sample=True,
                guidance_scale=3.0,
            )

        # Extract audio waveform: [batch, channels, samples]
        sampling_rate = self._model.config.audio_encoder.sampling_rate
        audio_data = audio_values[0, 0].cpu().numpy()

        if output_path is None:
            output_path = self.cache_dir / "generated_soundtrack.wav"

        raw_theme_wav = self.cache_dir / "raw_theme_30s.wav"
        audio_norm = np.clip(audio_data, -1.0, 1.0)
        audio_int16 = (audio_norm * 32767).astype(np.int16)
        scipy.io.wavfile.write(str(raw_theme_wav), rate=sampling_rate, data=audio_int16)

        actual_duration = len(audio_data) / float(sampling_rate)
        if duration_sec > actual_duration + 1.0:
            # Seamless loop to requested duration with gentle fade in/out
            loops = int(duration_sec // actual_duration) + 1
            fade_out_start = max(1.0, duration_sec - 2.0)
            cmd = [
                "ffmpeg", "-y",
                "-stream_loop", str(loops),
                "-i", str(raw_theme_wav),
                "-t", str(duration_sec),
                "-af", f"afade=t=in:ss=0:d=1.0,afade=t=out:st={fade_out_start:.1f}:d=2.0",
                str(output_path),
            ]
            subprocess.run(cmd, check=True, capture_output=True)
        else:
            shutil.copy(raw_theme_wav, output_path)

        logger.info(f"Generated soundtrack saved to: {output_path}")
        return output_path
