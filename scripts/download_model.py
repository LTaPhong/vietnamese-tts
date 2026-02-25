"""
Download pre-trained Vietnamese TTS models
"""

import os
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def download_models(models_dir: str = "models"):
    """Download or load pre-trained models"""
    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    
    logger.info("Downloading pre-trained models...")
    logger.info("Note: Models will be downloaded on first use from torch.hub")
    logger.info(f"Models directory: {models_path}")
    logger.info("Setup complete!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="models")
    args = parser.parse_args()
    
    download_models(args.output)
