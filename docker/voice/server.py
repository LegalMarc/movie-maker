"""
FastAPI Server for Local Voice Cloning.
Uses Coqui XTTS-v2 to clone speaker voice from a reference .wav sample.
"""

import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="Movie Maker Voice Cloning Service")

class SynthesizeRequest(BaseModel):
    text: str
    speaker_wav: str
    language: str = "en"

tts_model = None

@app.on_event("startup")
def load_model():
    global tts_model
    try:
        from TTS.api import TTS
        # Load XTTS v2 model
        tts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    except Exception as e:
        print(f"Warning: XTTS model deferred or failed to load: {e}")

@app.post("/synthesize")
def synthesize(req: SynthesizeRequest):
    global tts_model
    if not tts_model:
        raise HTTPException(status_code=503, detail="TTS Model not initialized")
    
    out_path = "/tmp/synthesized.wav"
    try:
        tts_model.tts_to_file(
            text=req.text,
            file_path=out_path,
            speaker_wav=req.speaker_wav,
            language=req.language
        )
        return FileResponse(out_path, media_type="audio/wav")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
