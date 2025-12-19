import os
from pydantic import BaseSettings
from typing import Optional
from pathlib import Path

class Settings(BaseSettings):
    # --- General App Settings ---
    APP_NAME: str = "PYQ Engine Backend"
    DEBUG: bool = False
    USE_ML_MODELS: bool = True # As seen in your routes.py

    # --- Database Settings ---
    DATABASE_URL: str
    DATABASE_ECHO: bool = False
    
    # --- THIS IS THE FIX ---
    # Asynchronous Database URL (Optional). If not set, async features are disabled.
    ASYNC_DATABASE_URL: Optional[str] = None

    # --- Directory Settings ---
    # Define a base data directory
    DATA_DIR: Path = Path("data")
    RAW_PDFS_DIR: Path = DATA_DIR / "raw_pdfs"
    EXTRACTED_TEXT_DIR: Path = DATA_DIR / "extracted_text"
    PARSED_QUESTIONS_DIR: Path = DATA_DIR / "parsed_questions"

    class Config:
        env_file = ".env"

settings = Settings()