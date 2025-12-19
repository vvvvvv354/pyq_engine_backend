import logging
import sys
from pathlib import Path
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
import json
from pythonjsonlogger import jsonlogger
from app.core.config import settings

class CustomJsonFormatter(jsonlogger.JsonFormatter):
    """Custom JSON formatter for structured logging"""
    
    def add_fields(self, log_record, record, message_dict):
        super().add_fields(log_record, record, message_dict)
        log_record['timestamp'] = record.created
        log_record['level'] = record.levelname
        log_record['logger'] = record.name
        log_record['module'] = record.module
        log_record['function'] = record.funcName
        log_record['line'] = record.lineno
        log_record['thread'] = record.threadName

def setup_logger(name: str = "pyq_engine") -> logging.Logger:
    """Setup logger with console and file handlers"""
    
    logger = logging.getLogger(name)
    
    # Remove existing handlers
    logger.handlers.clear()
    
    # Set level
    level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)
    logger.setLevel(level)
    
    # Create formatters
    console_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    json_formatter = CustomJsonFormatter(
        '%(timestamp)s %(level)s %(name)s %(module)s %(funcName)s %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(console_formatter)
    console_handler.setLevel(level)
    
    # File handler (JSON format)
    json_handler = RotatingFileHandler(
        settings.LOGS_DIR / "pyq_engine.json.log",
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=5
    )
    json_handler.setFormatter(json_formatter)
    json_handler.setLevel(level)
    
    # File handler (text format)
    text_handler = TimedRotatingFileHandler(
        settings.LOGS_DIR / "pyq_engine.log",
        when='midnight',
        interval=1,
        backupCount=30
    )
    text_handler.setFormatter(console_formatter)
    text_handler.setLevel(level)
    
    # Error file handler
    error_handler = RotatingFileHandler(
        settings.LOGS_DIR / "errors.log",
        maxBytes=5 * 1024 * 1024,  # 5MB
        backupCount=10
    )
    error_handler.setFormatter(console_formatter)
    error_handler.setLevel(logging.ERROR)
    
    # Add handlers
    logger.addHandler(console_handler)
    logger.addHandler(json_handler)
    logger.addHandler(text_handler)
    logger.addHandler(error_handler)
    
    # Prevent propagation to root logger
    logger.propagate = False
    
    return logger

# Create global logger
logger = setup_logger()