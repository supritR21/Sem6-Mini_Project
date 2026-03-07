"""
Logger Module
Structured logging for the system.
"""

import logging
import logging.handlers
from pathlib import Path
from typing import Optional
import json
from datetime import datetime


class CustomJsonFormatter(logging.Formatter):
    """JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_dict = {
            'timestamp': datetime.utcnow().isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }
        
        if record.exc_info:
            log_dict['exception'] = self.formatException(record.exc_info)
            
        return json.dumps(log_dict)


def setup_logger(
    name: str,
    log_dir: Path = None,
    level: int = logging.INFO,
    console: bool = True,
    file_handler: bool = True,
    json_format: bool = False
) -> logging.Logger:
    """
    Setup logger with file and console handlers.
    
    Args:
        name: Logger name
        log_dir: Directory to save logs
        level: Logging level
        console: Enable console logging
        file_handler: Enable file logging
        json_format: Use JSON format
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Clear existing handlers
    logger.handlers = []
    
    # Formatter
    if json_format:
        formatter = CustomJsonFormatter()
    else:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
    
    # Console handler
    if console:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # File handler
    if file_handler and log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # Rotating file handler
        log_file = log_dir / f"{name}.log"
        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=10485760,  # 10MB
            backupCount=5
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class ExperimentLogger:
    """Logger for experiment tracking."""
    
    def __init__(self, experiment_dir: Path):
        """Initialize experiment logger."""
        self.experiment_dir = Path(experiment_dir)
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics_file = self.experiment_dir / "metrics.json"
        self.log_file = self.experiment_dir / "experiment.log"
        
        self.logger = setup_logger(
            "experiment",
            log_dir=self.experiment_dir,
            json_format=True
        )
        
    def log_epoch(self, epoch: int, metrics: dict) -> None:
        """
        Log epoch metrics.
        
        Args:
            epoch: Epoch number
            metrics: Metrics dictionary
        """
        log_entry = {
            'epoch': epoch,
            'timestamp': datetime.utcnow().isoformat(),
            'metrics': metrics
        }
        
        # Append to metrics file
        with open(self.metrics_file, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')
            
        self.logger.info(f"Epoch {epoch}: {metrics}")
        
    def log_config(self, config: dict) -> None:
        """Log configuration."""
        config_file = self.experiment_dir / "config.json"
        
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
            
        self.logger.info(f"Configuration saved to {config_file}")


def get_logger(name: str) -> logging.Logger:
    """
    Get or create logger.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


if __name__ == "__main__":
    # Example usage
    logger = setup_logger("example", log_dir="./logs")
    logger.info("This is an info message")
    logger.warning("This is a warning")
    logger.error("This is an error")
