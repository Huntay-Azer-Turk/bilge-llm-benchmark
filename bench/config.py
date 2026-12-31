"""Central configuration shared by every benchmark task.

All models are always run with exactly these settings so that the only
variable in a comparison is the model itself.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"

SERVER_URL = "http://127.0.0.1:8000/v1"
SEED = 1234
TEMPERATURE = 0.0
MAX_MODEL_LEN = 8192
LANGUAGES = ("tr", "en")
REFERENCE_MODEL = "bilge"


@dataclass(frozen=True)
class ModelSpec:
    """A model under test. `key` is also the served model name in vLLM.

    `lm_eval_backend` is the lm-evaluation-harness model type that loads the
    checkpoint. "hf" (AutoModelForCausalLM) is used wherever it works, including
    for Qwen3.5 and Gemma 4, which ship a vision tower but load through it.
    Ministral 3 is published only as an image-text architecture and its output
    layer is not tied to its embeddings, so it goes through this project's
    "hf-text-of-multimodal" class (lm_eval_models/); it is still evaluated on
    text only. `lm_eval_model_args` are extra model arguments for the harness:
    Ministral's tokenizer expects the beginning-of-sequence token.
    """

    key: str
    hf_id: str
    display_name: str
    lm_eval_backend: str = "hf"
    lm_eval_batch_size: str = "auto"
    lm_eval_model_args: str = ""


MODELS = {
    "bilge": ModelSpec("bilge", "BILGEM-AI/Bilge-9B-base", "Bilge-9B-base"),
    "qwen": ModelSpec("qwen", "Qwen/Qwen3-8B-Base", "Qwen3-8B-Base"),
    "qwen35": ModelSpec("qwen35", "Qwen/Qwen3.5-9B-Base", "Qwen3.5-9B-Base"),
    "gemma4": ModelSpec("gemma4", "google/gemma-4-E4B", "Gemma-4-E4B"),
    "ministral": ModelSpec("ministral", "mistralai/Ministral-3-8B-Base-2512", "Ministral-3-8B-Base", "hf-text-of-multimodal", "auto", ",add_bos_token=True"),
    "granite": ModelSpec("granite", "ibm-granite/granite-4.1-8b-base", "Granite-4.1-8B-base"),
}


def result_path(model_key: str, task: str, lang: str) -> Path:
    """Location of the per-item JSONL output of one (model, task, language) run."""
    directory = RESULTS_DIR / model_key
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{task}_{lang}.jsonl"


def models_with_results() -> list:
    """Keys of the models that have been run, reference model first."""
    keys = [key for key in MODELS if (RESULTS_DIR / key).is_dir()]
    return sorted(keys, key=lambda key: key != REFERENCE_MODEL)


if __name__ == "__main__":
    # Shell helper: `python -m bench.config hf_id qwen` prints one attribute of a model.
    attribute, model_key = sys.argv[1], sys.argv[2]
    print(getattr(MODELS[model_key], attribute))
