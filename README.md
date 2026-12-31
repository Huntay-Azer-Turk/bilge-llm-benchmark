# bilge-llm-benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25836109.svg)](https://doi.org/10.5281/zenodo.25836109)

Bilge-9B-base, the Turkish base model released by TÜBİTAK BİLGEM in December 2026, measured
against five other open base models of the same size (8–9B parameters) in Turkish and in English.
All six run on the same GPU with the same server, prompts and decoding settings. The repository
holds the code, every model answer, the judge verdicts and the scores.

Base model against base model: none of the six is a chat or fine-tuned version.

Full write-up with charts: [Turkish](https://huntayazerturk.com/tr/guides/bilge-9b-base-benchmark-2026) ·
[English](https://huntayazerturk.com/guides/bilge-9b-base-benchmark-2026). Türkçe özet: [README.tr.md](README.tr.md)

## What was measured

| Test | Data | Items | Metric |
|------|------|-------|--------|
| Tokenizer cost | XQuAD passages and questions, GSM8K problems and solutions (parallel TR/EN) | 240 + 1,190 + 1,319 | tokens per word, TR/EN token ratio |
| Closed-book QA | MKQA, fixed random sample | 500 | exact match, F1, judged correctness |
| Open-ended QA | 30 questions written for this study | 30 | blind judge score, 1–5 |
| Math | GSM8K test set and BİLGEM's Turkish translation | 1,319 | final-answer accuracy |
| Context QA | XQuAD, gold passage in the prompt | 1,171 | exact match, F1, judged correctness |
| RAG | XQuAD questions over 8,240 Turkish passages, asked in Turkish and in English | 1,171 | exact match, F1, judged correctness |
| Standard benchmarks | ARC-Challenge, PIQA, HellaSwag, GSM8K, Belebele, XNLI, XCOPA, TurkishMMLU, INCLUDE, Global-MMLU | full test sets | accuracy (lm-evaluation-harness) |
| Speed | the prompts above; fixed 256-token outputs for throughput | 100 per task | time to first token, tokens/s, energy per token |

All six are base models, so every task is asked as few-shot text completion, not as chat.
The results say nothing about chat or instruction-tuned versions of these models.

## Results in brief

| | Bilge-9B | Qwen3-8B | Qwen3.5-9B | Gemma-4-E4B | Ministral-3-8B | Granite-4.1-8B |
|---|---|---|---|---|---|---|
| Tokens per Turkish word | **1.46** | 2.57 | 2.29 | 2.17 | 2.34 | 2.95 |
| Tokens per English word | 1.28 | 1.36 | 1.35 | 1.33 | 1.36 | 1.32 |
| Closed-book QA, F1 (TR / EN) | 27.9 / 29.6 | 32.5 / 43.7 | 31.0 / 38.4 | 36.1 / 42.8 | 37.1 / 44.9 | 33.1 / 54.0 |
| Open-ended, judge score 1–5 (TR / EN) | 3.47 / 3.27 | 2.73 / 3.97 | 3.43 / 4.20 | 2.63 / 3.37 | 2.90 / 3.90 | 1.83 / 4.07 |
| Math, GSM8K accuracy % (TR / EN) | 56.4 / 48.4 | 74.4 / 84.8 | 75.4 / 87.5 | 48.1 / 54.0 | 70.2 / 78.8 | 58.1 / 75.5 |
| Context QA, F1 (TR / EN) | 69.3 / 80.6 | 73.7 / 83.7 | 74.5 / 80.2 | 68.0 / 83.3 | 71.5 / 83.6 | 68.1 / 86.7 |
| RAG over Turkish documents, F1 (TR / EN question) | 57.3 / 46.3 | 62.4 / 52.0 | 65.0 / 64.0 | 58.4 / 58.9 | 59.9 / 59.1 | 56.2 / 51.3 |
| Throughput at 32 concurrent requests, tokens/s | 1,352 | 1,463 | 995 | 2,163 | 1,442 | 1,320 |
| The same in Turkish words/s | 924 | 569 | 435 | 999 | 618 | 447 |

What the numbers show:

* **Tokenizer.** Bilge's tokenizer is the only one of the six that needs fewer tokens for Turkish
  text than for its English translation (0.93 times as many). The other five need 1.34 to 1.84 times as many.
* **Turkish free text.** On open-ended Turkish questions Bilge shares first place with Qwen3.5
  (3.47 and 3.43). In English it has the lowest score (3.27), level with Gemma-4-E4B and clearly
  behind the other four.
* **Facts from memory.** Bilge is last on closed-book questions in both languages.
* **Math.** Bilge solves 56% of the Turkish problems; the two Qwen models solve 74–75%. It is the only
  model that does better in Turkish than in English.
* **Answering from given text.** With the passage in the prompt the six models are close together in
  Turkish (F1 68.0–74.5). On RAG Bilge is in the lower half, and last when the question is in English
  and the documents are in Turkish. It reads the same Turkish prompt with 32–47% fewer tokens.
* **Standard benchmarks.** On the Turkish tasks Bilge is in the top two on commonsense tasks (PIQA,
  HellaSwag, XCOPA) and fifth on exam-style knowledge; the largest gap is on TurkishMMLU (35.7 against 67.3
  for the best model). Averaged over six benchmarks that exist in both languages, its Turkish and English
  scores are level, while the other five models lose 10 to 16 points in Turkish.
* **Speed.** In tokens per second Bilge is in the middle of the group. Because it writes Turkish with
  fewer tokens, it is second in Turkish words per second, close behind Gemma-4-E4B.

Confidence intervals, paired significance tests, per-language breakdowns and the judge agreement
figures are in `results/summary.json`; `python -m bench.report.tables` prints them as tables.

## External replication

After publication a 48-item Turkish evidence-labelling set from KODA AI Research was run on the same
six models. Bilge-9B-base labels none of the 16 contradicted statements as contradicted, on the
uncompressed weights as on the 4-bit build first tested by the set's author; Qwen3-8B-Base gets 12
of 16. The items are not public, so these scores are reported on a page of their own and are not part
of the tables above: [external/koda-r01](external/koda-r01/README.md).

## Limits

* One run per model with greedy decoding and a fixed seed. The intervals cover item sampling, not
  prompt or seed variation. Greedy decoding is not bit-reproducible under concurrent batching:
  Ministral's 5-shot GSM8K run was repeated with the same settings and moved by 0.5–0.6 points.
* All six models were decoded greedily with their own default sampling settings switched off
  (`--generation-config vllm`). Bilge's defaults include a repetition penalty of 1.1; a model may do
  better with the settings its publisher recommends.
* The Turkish versions of XQuAD, ARC, PIQA, HellaSwag and GSM8K are translations from English.
* The open-ended set has 30 questions, drafted with AI assistance, and is scored by a model judge
  (Claude Opus 5.5) that does not see which model wrote an answer. A second blind reading and a
  second judge on two of the models agree with it (r = 0.91); no human rating was done.
* Our zero-shot ARC-Challenge-TR scores are about ten points below the values on BİLGEM's model card.
  The difference is the evaluation setting: with 25 in-context examples and length-normalised accuracy
  we get 52.9 for Qwen3 (model card: 52.9) and 54.9 for Bilge (model card: 54.4). The main tables keep
  the zero-shot setting, which is the same for all six models.
* Speed figures hold for one GPU, vLLM 0.36.0 and BF16 weights. Energy is GPU power only.
* Code generation, long context, multi-turn dialogue, tool use and safety behaviour were not tested.

## Test machine and models

One NVIDIA RTX 6000 Ada (48 GB), Intel Core i9-14900KF, 125 GB RAM, Ubuntu 24.04,
NVIDIA driver 620.85.02, vLLM 0.36.0, lm-evaluation-harness 0.4.13. Measured on 30–31 December 2026.

| Key       | Hugging Face repo                    | Notes |
|-----------|--------------------------------------|-------|
| bilge     | BILGEM-AI/Bilge-9B-base              | gated: accept the licence, then log in with your own token |
| qwen      | Qwen/Qwen3-8B-Base                   | |
| qwen35    | Qwen/Qwen3.5-9B-Base                 | ships a vision tower; evaluated on text only |
| gemma4    | google/gemma-4-E4B                   | ships vision and audio towers; evaluated on text only |
| ministral | mistralai/Ministral-3-8B-Base-2512   | vLLM loads `consolidated.safetensors`; lm-eval goes through `lm_eval_models/text_of_multimodal.py` (see below) |
| granite   | ibm-granite/granite-4.1-8b-base      | |

The model registry (`bench/config.py`) is the single source of truth; shell
scripts read it with `python -m bench.config <attribute> <key>`.

## Layout

```
bench/                 Python package (run with venv-bench/bin/python -m bench.<module>)
  config.py            models, seed, decoding settings, paths
  llm_client.py        completion backend abstraction + vLLM streaming client
  prompts.py           few-shot completion templates (TR / EN)
  data_sources.py      parallel TR/EN datasets (GSM8K-TR, XQuAD, MKQA, open-ended set)
  scoring.py           EM / F1 / numeric answer scoring
  tasks/               one module per generation task
  runner.py, run.py    task runner and CLI
  perf_throughput.py   fixed-length throughput sweep
  rag_index.py         shared retrieval layer (embedding + Qdrant), run once
  tokenizer_efficiency.py  tokens per word, TR vs EN, per tokenizer
  judge.py             blind LLM-as-judge (rubric and semantic correctness); resumable, stops at once when the API budget is used up
  judge_backends.py    judge providers behind one interface; chosen as provider:model (Anthropic, Gemini)
  blind_review.py      second, model-blind rating of the open-ended answers (export sheet / import scores)
  gpu_telemetry.py     1 Hz GPU power / memory logger
  report/              statistics + aggregation into results/summary.json
lm_eval_tasks/         lm-evaluation-harness task definitions for the BİLGEM TR datasets
lm_eval_models/        extra lm-evaluation-harness model class (text side of an image-text model)
scripts/               setup_env.sh, download_models.sh, serve_model.sh, run_model.sh (generation + latency +
                       throughput + lm-eval GSM8K through the server), run_lm_eval.sh, lm_eval_cli.py,
                       lm_eval_gsm8k_via_server.sh, run_lm_eval_via_server.sh (cross-check of the log-likelihood
                       path through vLLM), run_gsm8k_only.sh, run_arc_fewshot_check.sh (ARC with 25 in-context
                       examples), run_judge.sh, show_summaries.sh, normalize_result_names.py (UTC stamps in
                       lm-eval file names); run_all.sh / run_followups.sh / run_queue.sh / run_final.sh /
                       run_ministral_rerun.sh / run_closing_checks.sh are the one-off orchestration of the
                       December 2026 campaign
data/                  open_ended_questions.json, rag_retrieval*.json, blind review sheets (mkqa.jsonl.gz is downloaded, not stored)
results/<model>/       per-item JSONL + summaries; results/lm_eval/<model>/ (scores); results/judgements/<judge>/;
                       results/summary.json is the single source for the report
logs/                  gpu_telemetry.csv (run logs are written here but not kept in the repository)
external/koda-r01/     scores on a third-party Turkish evidence-labelling set (the items are not included)
figures/               summary cards used in the write-ups, in Turkish (tr/) and English (en/)
NOTICE.md              third-party data and model licences
```

## Reproduce

```
scripts/setup_env.sh                                   # environments
scripts/download_models.sh bilge qwen qwen35 gemma4 ministral granite
docker start llm-bench-qdrant                          # vector store (127.0.0.1:6333)
venv-bench/bin/python -m bench.gpu_telemetry logs/gpu_telemetry.csv &
venv-bench/bin/python -m bench.rag_index               # build index, store retrieval results
venv-bench/bin/python -m bench.tokenizer_efficiency
for m in bilge qwen qwen35 gemma4 ministral granite; do
  scripts/run_model.sh $m                              # generation, latency, throughput, lm-eval GSM8K (vLLM)
  scripts/run_lm_eval.sh $m                            # standard benchmarks (HF backend)
done
scripts/run_judge.sh bilge,qwen,qwen35,gemma4,ministral,granite anthropic:claude-opus-5-5   # judge (paid API)
scripts/run_judge.sh bilge,qwen                        # second judge, Gemini (paid API)
venv-bench/bin/python -m bench.blind_review export     # optional model-blind reading sheet
venv-bench/bin/python -m bench.report.aggregate        # -> results/summary.json
venv-bench/bin/python -m bench.report.tables           # tables of the report
```

Run one GPU job at a time. Do not edit a shell script while it is running; replace it atomically (`mv`).

## Equal-conditions rules

* Same machine, one model on the GPU at a time, BF16 weights, no quantisation.
* Same vLLM flags (`scripts/serve_model.sh`), `--generation-config vllm` so the
  models' own sampling defaults are ignored; greedy decoding, seed 1234.
* Same prompt template per task and language, same demonstrations, same stop
  sequences, same token budget.
* RAG: one embedding model and one vector store for all generators; retrieval
  is computed once and every model receives exactly the same documents.
* The judge never sees which model produced an answer.

## Notes on the standard benchmarks

* Five models are scored with the harness's `hf` backend. Ministral 3 is published only as an
  image-text architecture and stores its output layer separately from its embeddings; the harness
  ties the two after loading, which leaves the model at chance level. `lm_eval_models/text_of_multimodal.py`
  loads it without that step (results of the broken path are kept in `results/lm_eval_invalid/`).
* As a cross-check, Qwen3 was also scored through the vLLM server (`scripts/run_lm_eval_via_server.sh`):
  ARC-Challenge-TR 42.6 vs 42.2 and XCOPA-TR 65.0 vs 65.2 (`results/lm_eval_validation/`).

* BİLGEM's published ARC-Challenge-TR values are reproduced with `scripts/run_arc_fewshot_check.sh`
  (25-shot, `acc_norm`): Qwen3 52.9, Bilge 54.9 (`results/lm_eval_validation/arc_25shot/`).
* GSM8K (5-shot, generated through the vLLM server) is reported with the harness's `strict-match` filter;
  the `flexible-extract` values are in the result files and differ by at most 0.3 points.
* Multiple-choice tasks are zero-shot and scored by the log-likelihood of each option; the reported
  figure is plain accuracy (`acc`), not the length-normalised variant.

## API keys

The judge needs `ANTHROPIC_API_KEY` (and `GEMINI_API_KEY` for the second judge) in a local `.env`
file, which is not part of the repository.

## Licence and citation

Code: MIT (`LICENSE`). Result files produced by this study (model answers, scores, judge verdicts)
may be reused under CC BY 4.0; text that comes from third-party datasets keeps its original licence.
Third-party data and model licences are listed in `NOTICE.md`. Model answers are machine output and
are not statements of the organisations that published the models.

To cite this work, use `CITATION.cff` or:

> Huntay AzerTürk (2026). *Bilge-9B-base against comparable 8–9B base models: a Turkish–English evaluation.*
> Zenodo. https://doi.org/10.5281/zenodo.25836109

The repository is archived on Zenodo. The DOI above covers all versions and resolves to the latest one;
v1.0.0, the state at publication, is https://doi.org/10.5281/zenodo.25836110.

Corrections are welcome: open an issue with the file and the item id.
