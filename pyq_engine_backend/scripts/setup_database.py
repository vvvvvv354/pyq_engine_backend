#!/usr/bin/env python3
"""
Initialize the database and create tables
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.database.connection import init_database
from app.core.logger import logger

if __name__ == "__main__":
    logger.info("Initializing database...")
    init_database()
    logger.info("Database initialized successfully!")