#!/usr/bin/env python3
"""Initialize database and create all tables."""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.database.models import create_tables, get_engine
from loguru import logger


def main():
    db_url = os.getenv("DATABASE_URL", "sqlite:///./health_ai.db")
    logger.info(f"Initializing database: {db_url}")

    engine = get_engine(db_url)
    create_tables(engine)

    logger.info("Database tables created successfully!")
    logger.info("Tables created: patients, predictions, medical_images, ehr_records, ml_experiments, audit_logs, model_registry")


if __name__ == "__main__":
    main()
