#!/usr/bin/env python
"""lm-eval command line with this project's extra model classes registered (see lm_eval_models/)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lm_eval_models.text_of_multimodal  # noqa: E402,F401  (registers hf-text-of-multimodal)
from lm_eval.__main__ import cli_evaluate  # noqa: E402

if __name__ == "__main__":
    cli_evaluate()
