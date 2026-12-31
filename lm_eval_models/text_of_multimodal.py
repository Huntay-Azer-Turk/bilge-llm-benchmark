"""lm-evaluation-harness model for the text side of an image-text model.

Some base models (for example Ministral 3) are published only as an image-text
architecture, which AutoModelForCausalLM cannot load. This class loads such a model with
AutoModelForImageTextToText and otherwise behaves like the harness's standard Hugging Face
causal model: same tokenization, same log-likelihood computation.

One more difference is needed for Ministral 3: its checkpoint stores separate input-embedding
and output-layer weights, while the harness calls `tie_weights()` after loading, which
overwrites the output layer with the embeddings and leaves the model scoring at chance level.
The weights are therefore kept exactly as the checkpoint has them.
Usage: scripts/lm_eval_cli.py run --model hf-text-of-multimodal --model_args pretrained=<repo>,dtype=bfloat16 ...
"""
import transformers
from lm_eval.api.registry import register_model
from lm_eval.models.huggingface import HFLM


@register_model("hf-text-of-multimodal")
class TextOfMultimodalLM(HFLM):
    def _get_backend(self, config, backend, trust_remote_code=False) -> None:
        super()._get_backend(config=config, backend="causal", trust_remote_code=trust_remote_code)
        self.AUTO_MODEL_CLASS = transformers.AutoModelForImageTextToText

    def _create_model(self, *args, **kwargs) -> None:
        super()._create_model(*args, **kwargs)
        self._model.tie_weights = lambda *unused, **also_unused: None
