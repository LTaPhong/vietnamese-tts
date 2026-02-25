"""
FastAPI application for Vietnamese TTS System
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import logging
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.tts_engine import VietnameseTTS

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Vietnamese Text-to-Speech System",
    description="Production-ready Vietnamese TTS API",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize TTS engine
tts_engine = None

try:
    tts_engine = VietnameseTTS(
        tacotron2_path=os.getenv("TACOTRON2_PATH"),
        vocoder_path=os.getenv("VOCODER_PATH"),
        device=os.getenv("DEVICE", "cuda" if os.getenv("USE_GPU", "true").lower() == "true" else "cpu")
    )
    logger.info("Vietnamese TTS engine initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize TTS engine: {e}")
    tts_engine = None


class TTSRequest(BaseModel):
    text: str
    sample_rate: Optional[int] = 22050


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "service": "Vietnamese Text-to-Speech System",
        "version": "1.0.0"
    }


@app.get("/health")
async def health():
    """Health check"""
    return {"status": "healthy", "tts_engine_loaded": tts_engine is not None}


@app.post("/api/tts")
async def text_to_speech(request: TTSRequest):
    """
    Text-to-Speech endpoint
    
    Args:
        request: TTS request with text and optional parameters
        
    Returns:
        Audio file (WAV format)
    """
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS engine not initialized")
    
    try:
        # Synthesize speech
        audio_bytes = tts_engine.synthesize(
            text=request.text,
            sample_rate=request.sample_rate
        )
        
        # Return audio response
        return Response(
            content=audio_bytes,
            media_type="audio/wav",
            headers={
                "Content-Disposition": "attachment; filename=tts_output.wav"
            }
        )
    except Exception as e:
        logger.error(f"TTS error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/tts/simple")
async def tts_simple(text: str):
    """
    Simple TTS endpoint
    
    Args:
        text: Text to synthesize
        
    Returns:
        Audio file
    """
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS engine not initialized")
    
    try:
        audio_bytes = tts_engine.synthesize(text)
        return Response(
            content=audio_bytes,
            media_type="audio/wav",
            headers={
                "Content-Disposition": "attachment; filename=tts_output.wav"
            }
        )
    except Exception as e:
        logger.error(f"TTS error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/tts/batch")
async def tts_batch(texts: list[str]):
    """
    Batch TTS endpoint
    
    Args:
        texts: List of texts to synthesize
        
    Returns:
        List of audio files (as base64 or file paths)
    """
    if tts_engine is None:
        raise HTTPException(status_code=503, detail="TTS engine not initialized")
    
    try:
        results = tts_engine.synthesize_batch(texts)
        
        # Convert audio bytes to base64 for JSON response
        import base64
        response = []
        for result in results:
            if "error" in result:
                response.append({"text": result["text"], "error": result["error"]})
            else:
                audio_b64 = base64.b64encode(result["audio"]).decode("utf-8")
                response.append({
                    "text": result["text"],
                    "audio_base64": audio_b64,
                    "output_path": result.get("output_path")
                })
        
        return {"results": response}
    except Exception as e:
        logger.error(f"Batch TTS error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
