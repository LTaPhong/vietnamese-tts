"""
Vietnamese Text-to-Speech Engine using Tacotron2
"""

import torch
import numpy as np
from typing import Optional
import logging
import os

logger = logging.getLogger(__name__)


class VietnameseTTS:
    """Vietnamese TTS engine using Tacotron2 and WaveNet vocoder"""
    
    def __init__(
        self,
        tacotron2_path: Optional[str] = None,
        vocoder_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Initialize Vietnamese TTS engine
        
        Args:
            tacotron2_path: Path to Tacotron2 model
            vocoder_path: Path to vocoder model
            device: Device to run on
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Loading Vietnamese TTS model on {self.device}")
        
        # Load Tacotron2
        self.tacotron2 = self._load_tacotron2(tacotron2_path)
        
        # Load vocoder
        self.vocoder = self._load_vocoder(vocoder_path)
        
        logger.info("Vietnamese TTS engine initialized")
    
    def _load_tacotron2(self, model_path: Optional[str]):
        """Load Tacotron2 model"""
        try:
            if model_path and os.path.exists(model_path):
                logger.info(f"Loading custom Tacotron2 from {model_path}")
                return torch.load(model_path, map_location=self.device)
            else:
                # Use pretrained Tacotron2
                logger.info("Loading pretrained Tacotron2")
                from torch.hub import load
                model = load(
                    'nvidia/DeepLearningExamples:torchhub',
                    'nvidia_tacotron2',
                    pretrained=True,
                    model_math='fp32'
                )
                return model.to(self.device).eval()
        except Exception as e:
            logger.error(f"Error loading Tacotron2: {e}")
            raise
    
    def _load_vocoder(self, vocoder_path: Optional[str]):
        """Load vocoder (WaveGlow)"""
        try:
            if vocoder_path and os.path.exists(vocoder_path):
                logger.info(f"Loading custom vocoder from {vocoder_path}")
                return torch.load(vocoder_path, map_location=self.device)
            else:
                # Use pretrained WaveGlow
                logger.info("Loading pretrained WaveGlow vocoder")
                from torch.hub import load
                vocoder = load(
                    'nvidia/DeepLearningExamples:torchhub',
                    'nvidia_waveglow',
                    pretrained=True,
                    model_math='fp32'
                )
                return vocoder.to(self.device).eval()
        except Exception as e:
            logger.error(f"Error loading vocoder: {e}")
            raise
    
    def synthesize(
        self,
        text: str,
        output_path: Optional[str] = None,
        sample_rate: int = 22050
    ) -> bytes:
        """
        Synthesize speech from Vietnamese text
        
        Args:
            text: Input text in Vietnamese
            output_path: Optional path to save audio file
            sample_rate: Audio sample rate
            
        Returns:
            Audio bytes (WAV format)
        """
        try:
            # Preprocess Vietnamese text
            processed_text = self._preprocess_vietnamese(text)
            
            # Convert text to sequence
            sequence = self._text_to_sequence(processed_text)
            sequence = torch.IntTensor(sequence).unsqueeze(0).to(self.device)
            
            # Generate mel spectrogram with Tacotron2
            with torch.no_grad():
                mel_outputs, mel_outputs_postnet, _, alignments = self.tacotron2.inference(sequence)
            
            # Generate audio with vocoder
            with torch.no_grad():
                audio = self.vocoder.infer(mel_outputs_postnet)
            
            # Convert to numpy and normalize
            audio_numpy = audio[0].data.cpu().numpy()
            audio_numpy = audio_numpy / np.abs(audio_numpy).max()
            audio_numpy = (audio_numpy * 32767).astype(np.int16)
            
            # Convert to WAV bytes
            import wave
            import io
            
            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, 'wb') as wav_file:
                wav_file.setnchannels(1)  # Mono
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(audio_numpy.tobytes())
            
            audio_bytes = wav_buffer.getvalue()
            
            # Save to file if path provided
            if output_path:
                with open(output_path, 'wb') as f:
                    f.write(audio_bytes)
                logger.info(f"Audio saved to: {output_path}")
            
            return audio_bytes
            
        except Exception as e:
            logger.error(f"TTS synthesis error: {e}")
            raise
    
    def _preprocess_vietnamese(self, text: str) -> str:
        """
        Preprocess Vietnamese text for TTS
        
        Args:
            text: Input Vietnamese text
            
        Returns:
            Preprocessed text
        """
        # Basic preprocessing
        text = text.strip()
        
        # Normalize Vietnamese characters
        # Add more Vietnamese-specific preprocessing here
        # e.g., number to words, date formatting, etc.
        
        return text
    
    def _text_to_sequence(self, text: str) -> list:
        """
        Convert text to sequence for Tacotron2
        
        Args:
            text: Preprocessed text
            
        Returns:
            Sequence of character IDs
        """
        # Simplified text-to-sequence
        # In production, use proper Vietnamese text-to-sequence with phonemes
        char_to_id = {chr(i): i for i in range(256)}
        sequence = [char_to_id.get(c, 0) for c in text]
        return sequence
    
    def synthesize_batch(
        self,
        texts: list,
        output_dir: Optional[str] = None
    ) -> list:
        """
        Synthesize multiple texts
        
        Args:
            texts: List of texts to synthesize
            output_dir: Optional directory to save audio files
            
        Returns:
            List of audio bytes
        """
        results = []
        
        for i, text in enumerate(texts):
            try:
                output_path = None
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                    output_path = os.path.join(output_dir, f"output_{i}.wav")
                
                audio_bytes = self.synthesize(text, output_path=output_path)
                results.append({
                    "text": text,
                    "audio": audio_bytes,
                    "output_path": output_path
                })
            except Exception as e:
                logger.error(f"Error synthesizing text {i}: {e}")
                results.append({
                    "text": text,
                    "error": str(e)
                })
        
        return results
