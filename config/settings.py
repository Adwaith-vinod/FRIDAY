import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
CACHE_DIR = BASE_DIR / "cache"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
EXPORTS_DIR = BASE_DIR / "exports"
VOICE_PROFILES_DIR = BASE_DIR / "voice_profiles"


def initialize_directories():

    directories = [
        MODELS_DIR,
        CACHE_DIR,
        DATA_DIR,
        LOGS_DIR,
        EXPORTS_DIR,
        VOICE_PROFILES_DIR
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def configure_environment():

    os.environ["HF_HOME"] = str(CACHE_DIR / "huggingface")

    os.environ["TORCH_HOME"] = str(CACHE_DIR / "torch")

    os.environ["OLLAMA_MODELS"] = str(MODELS_DIR / "ollama")

    os.environ["PIP_CACHE_DIR"] = str(CACHE_DIR / "pip")