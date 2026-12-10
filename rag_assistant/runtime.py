"""Process-wide runtime settings used before ML models are created."""

import logging
import os


os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def configure_runtime_logging() -> None:
    """Keep application logs while silencing noisy dependency INFO logs."""
    for logger_name in (
        "httpx",
        "httpcore",
        "huggingface_hub",
        "sentence_transformers",
        "transformers",
        "qdrant_client",
    ):
        logging.getLogger(logger_name).setLevel(logging.WARNING)
