# Invalid results, kept for the record

`ministral_hf_multimodal/` holds the first lm-evaluation-harness run of Ministral-3-8B-Base-2512, made
with the harness's `hf-multimodal` backend. The scores are at chance level and must not be used.

Cause: after loading the model the harness calls `tie_weights()`. Ministral 3 stores its output layer
separately from its input embeddings, so tying them overwrites the output layer. The valid results in
`results/lm_eval/ministral/` were produced with `lm_eval_models/text_of_multimodal.py`, which loads the
text side of the model and skips that call.

`python -m bench.report.aggregate` does not read this directory.
