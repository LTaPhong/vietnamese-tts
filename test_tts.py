"""
Test script for Vietnamese TTS
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.tts_engine import VietnameseTTS
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Test TTS synthesis"""
    logger.info("Initializing Vietnamese TTS...")
    
    tts = VietnameseTTS()
    
    # Test texts
    test_texts = [
        "Xin chào, đây là hệ thống tổng hợp tiếng nói tiếng Việt.",
        "Tôi có thể giúp bạn điều gì hôm nay?",
        "Hệ thống này sử dụng công nghệ trí tuệ nhân tạo để tạo ra giọng nói tự nhiên."
    ]
    
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    
    for i, text in enumerate(test_texts):
        logger.info(f"Synthesizing: {text}")
        output_path = os.path.join(output_dir, f"test_{i+1}.wav")
        
        try:
            audio_bytes = tts.synthesize(text, output_path=output_path)
            logger.info(f"✅ Saved to: {output_path}")
        except Exception as e:
            logger.error(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
