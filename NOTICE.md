# Third-party data and models

This repository contains benchmark code, model outputs and scores. Some result files
quote text from third-party datasets (questions, passages, problems). That text stays
under its original licence; the table lists what is quoted where.

| Source | Used for | Quoted in this repository | Licence |
|---|---|---|---|
| [google/xquad](https://huggingface.co/datasets/google/xquad) | context QA, RAG questions and gold passages, tokenizer statistics | `results/<model>/context_qa_*.jsonl`, `rag_qa_*.jsonl`, `data/rag_retrieval*.json` | CC BY-SA 4.0 |
| [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (20231101.tr) | 8,000 distractor passages of the RAG corpus | `results/<model>/rag_qa_*.jsonl`, `data/rag_retrieval*.json` | CC BY-SA 4.0 and GFDL |
| [MKQA](https://github.com/apple/ml-mkqa) | closed-book QA | `results/<model>/closed_book_qa_*.jsonl` | CC BY-SA 3.0 |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | math, English | `results/<model>/math_gsm8k_en.jsonl` | MIT |
| [BILGEM-AI/GSM8K-TR](https://huggingface.co/datasets/BILGEM-AI/GSM8K-TR) | math, Turkish | `results/<model>/math_gsm8k_tr.jsonl` | MIT |
| Open-ended questions | open-ended QA | `data/open_ended_questions.json`, `results/<model>/open_ended_*.jsonl` | written for this study |

Result files that quote CC BY-SA text are shared under CC BY-SA 4.0 with attribution to the sources above.

The standard benchmarks run through lm-evaluation-harness (ARC-Challenge-TR, PIQA-TR,
Hellaswag-TR, Belebele, XNLI, XCOPA, TurkishMMLU, INCLUDE, Global-MMLU, HellaSwag) are
represented here by scores only (`results/lm_eval/**/results_*.json`); their per-item
dumps are not part of the repository. See each dataset card for its licence.

## Models

Outputs of six models are stored in `results/`. Each model is used under its own licence:
Bilge-9B-base (bilge-community-1.0; "Built with Bilge", https://bilge.gov.tr/license),
Qwen3-8B-Base, Qwen3.5-9B-Base, Gemma-4-E4B, Ministral-3-8B-Base-2512 and
Granite-4.1-8B-base (Apache 2.0). Model outputs are machine-generated text; they are not
statements of TÜBİTAK, TÜBİTAK BİLGEM or of any other model publisher.

Judge verdicts were produced with Claude Opus 5.5 (Anthropic API) and Gemini 4 Neon (Google API).
