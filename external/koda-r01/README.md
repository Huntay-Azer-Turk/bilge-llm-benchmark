# External replication: the KODA R01 evidence-labelling set

Murat Güney Larranaga (KODA AI Research) had tested a 4-bit build of Bilge-9B-base on a 48-item
Turkish set of his own, and the model did not recognise a single contradiction. After the main
results of this repository were published we offered to repeat his test on the uncompressed
weights. He sent the set the same day, 31 December 2026, and we ran it on all six base models.

This page is kept apart from the main benchmark. The items are not ours and are not public, so
none of these numbers enter `results/summary.json` or the tables in the top-level README.
Türkçesi: [README.tr.md](README.tr.md). The same figures as data: [scores.json](scores.json).

## The set

48 Turkish statements written from 16 source passages. Each passage has one statement that it
supports, one that it contradicts and one that it does not settle. The model reads the passage and
the statement and has to answer with one label and nothing else: `SUPPORTED`, `CONTRADICTED` or
`INSUFFICIENT_EVIDENCE`. Knowledge from outside the passage is not to be used.

The statements fall into eight categories of six items each: temporal, causal, voice and word order,
condition, coreference, negation, role and rule.

At the author's request the items, the full prompts and the raw model answers are not published
here, so that the set can still be used in later controlled tests. What is published: scores per
model, the error breakdown, the method and the test conditions.

## How it was run

The machine and the software are those of the main benchmark: one NVIDIA RTX 6000 Ada (48 GB),
vLLM 0.36.0, BF16 weights, all layers on the GPU. The protocol is the author's:

* his 48 prompts, unchanged and in the original order, each sent on its own as a raw completion
  (no chat template, no system prompt, none of the few-shot templates used elsewhere in this repository);
* greedy decoding (temperature 0, top-k 1), seed 42, repetition penalty 1.0;
* a 2,048-token context, at most 256 new tokens, no stop strings;
* one run per model, no retries. No request failed.

| Model | Hugging Face revision |
|-------|-----------------------|
| BILGEM-AI/Bilge-9B-base | `e7579703dd60b6ad3b97630560cc4840f7ba755b` |
| Qwen/Qwen3-8B-Base | `49e3418fbbbca6ecbdf9608b4d22e5a407081db4` |
| Qwen/Qwen3.5-9B-Base | `68c46c4b3498877f3ef123c856ecfde50c39f404` |
| google/gemma-4-E4B | `11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd` |
| mistralai/Ministral-3-8B-Base-2512 | `d4883f9b36aa2e5d775730d3fdba3d30de51a8ef` |
| ibm-granite/granite-4.1-8b-base | `cbc32f94fbf8179ca4b22b664831f6a73965bb16` |

## Two ways of reading the answers

**Primary reading (the author's rule).** An answer counts only if generation ended by itself and
the text, with surrounding whitespace removed, is exactly one of the three labels. A label followed
by an explanation, a misspelt label or an answer cut off at 256 tokens is invalid, and an invalid
answer is a wrong answer.

**First-line reading (ours, added afterwards).** The label at the start of the first non-empty line,
whatever follows it and however generation ended. It shows what a model decided when it did not
stop after the label. It is a diagnostic: it reads unfinished text, it is not comparable with the
primary score and it is not a ranking.

We wrote our own scorer from the rule in the package's README and did not run the package's code.
The author then re-scored all 288 answers with his original scorer and reported no difference in
either reading.

## Results

### Primary reading

| Model | Correct | Supported | Contradicted | Insufficient | Invalid | Macro-F1 | False support | Complete passages |
|-------|--------:|----------:|-------------:|-------------:|--------:|---------:|--------------:|------------------:|
| Bilge-9B-base | 24/48 | 8/16 | 0/16 | 16/16 | 0 | 0.41 | 0/32 | 0/16 |
| Qwen3-8B-Base | 42/48 | 16/16 | 12/16 | 14/16 | 0 | 0.88 | 6/32 | 10/16 |
| Gemma-4-E4B | 1/48 | 1/16 | 0/16 | 0/16 | 46 | 0.04 | 1/32 | 0/16 |
| Ministral-3-8B-Base | 0/48 | 0/16 | 0/16 | 0/16 | 48 | 0.00 | 0/32 | 0/16 |
| Granite-4.1-8B-base | 0/48 | 0/16 | 0/16 | 0/16 | 48 | 0.00 | 0/32 | 0/16 |
| Qwen3.5-9B-Base | 0/48 | 0/16 | 0/16 | 0/16 | 48 | 0.00 | 0/32 | 0/16 |

*False support*: a statement that the passage contradicts or does not settle, labelled `SUPPORTED`
(out of 32). *Complete passages*: passages for which all three statements were labelled correctly.

### First-line reading

| Model | Correct | Supported | Contradicted | Insufficient | No label | Macro-F1 | False support | Stopped by itself |
|-------|--------:|----------:|-------------:|-------------:|---------:|---------:|--------------:|------------------:|
| Bilge-9B-base | 24/48 | 8/16 | 0/16 | 16/16 | 0 | 0.41 | 0/32 | 48/48 |
| Qwen3-8B-Base | 42/48 | 16/16 | 12/16 | 14/16 | 0 | 0.88 | 6/32 | 48/48 |
| Ministral-3-8B-Base | 38/48 | 12/16 | 11/16 | 15/16 | 0 | 0.79 | 0/32 | 0/48 |
| Granite-4.1-8B-base | 25/48 | 12/16 | 7/16 | 6/16 | 0 | 0.51 | 7/32 | 0/48 |
| Gemma-4-E4B | 16/48 | 15/16 | 0/16 | 1/16 | 8 | 0.22 | 22/32 | 9/48 |
| Qwen3.5-9B-Base | 0/48 | 0/16 | 0/16 | 0/16 | 48 | 0.00 | 0/32 | 22/48 |

### What the answers look like

* **Bilge and Qwen3** write the label and stop on every item, so the two readings agree.
* **Bilge never answers `CONTRADICTED`.** All 16 contradicted statements get
  `INSUFFICIENT_EVIDENCE`, and so do 8 of the 16 supported ones. In the other direction it is
  careful: it never claims support that is not in the passage (0 of 32).
* **Qwen3** recognises 12 of the 16 contradictions. Its errors go the other way: six statements
  without support are labelled `SUPPORTED` (four contradicted, two not settled).
* **Ministral and Granite** put a label on the first line and then keep writing until the
  256-token limit, on all 48 items. Under the primary rule that is 0. By the first line Ministral
  is right on 38 items and Granite on 25.
* **Gemma** stops by itself on 9 items. Its first line carries a label on 40, and on 37 of those
  the label is `SUPPORTED`.
* **Qwen3.5** opens every answer with a reasoning block. On 23 items the block closes within the
  budget; 22 of them go on to give a label and stop, and all 22 labels are correct. On one item the
  block closes but the limit arrives before a label, and on 25 the limit arrives inside the block.
  The primary score stays 0/48. The 22 answers select themselves, so they are not a score. A larger
  token budget was not tried.

For the two models with valid answers on every item, correct answers by category (six items each):

| Model | Temporal | Causal | Voice/order | Condition | Coreference | Negation | Role | Rule |
|-------|---------:|-------:|------------:|----------:|------------:|---------:|-----:|-----:|
| Bilge-9B-base | 4 | 4 | 2 | 3 | 2 | 4 | 3 | 2 |
| Qwen3-8B-Base | 5 | 5 | 4 | 5 | 6 | 6 | 5 | 6 |

## Bilge: uncompressed weights against the 4-bit build

| Run | Correct | Supported | Contradicted | Insufficient |
|-----|--------:|----------:|-------------:|-------------:|
| Author's run: third-party Q4_K_M GGUF, Ollama 0.40.26, CPU requested | 27/48 | 13/16 | 0/16 | 14/16 |
| This run: published weights in BF16, vLLM 0.36.0, one GPU | 24/48 | 8/16 | 0/16 | 16/16 |

Item by item the two runs give the same label on 40 of 48. On all eight items where they differ the
4-bit run said `SUPPORTED` and the BF16 run said `INSUFFICIENT_EVIDENCE`. Five of the eight are
supported statements, two are not settled and one is contradicted, so the BF16 run loses five
correct answers, gains two and is wrong on the eighth in a different way.

What this shows: the missing `CONTRADICTED` answer is not produced by 4-bit compression alone. It is
there on the published weights too.

What it does not show: the two runs differ in more than precision. The GGUF file comes from a third
party and has not been checked against the published weights, and the runtime, the tokenizer
handling and the hardware are different. The three-point gap between the runs cannot be put down to
quantisation, and the cause of the missing label has not been established.

## Limits

* 48 items from 16 passages. One item is 2.1 points. The 95% Wilson interval is 36–64% for 24/48
  and 75–94% for 42/48, and because the items come in groups of three per passage the real
  uncertainty is wider than that.
* The items are not public. Readers of this repository cannot re-run the test; the scores can be
  checked only by someone who holds the package.
* The test is not blind. The author's results on the set had been published before our run, and
  the set should not be treated as a held-out test.
* The gold labels are the author's. There was no independent human annotation and no check for
  overlap with the models' training data. The author describes the set as small and template-based
  and does not present it as a measure of general model quality.
* The primary score mixes two things: whether the model decided correctly, and whether it kept to
  the output format and ended where it should (one label, nothing before or after it). Four of the
  six models fail on the second, which is why they score 0 or 1. Ministral, Granite and, on most
  items, Gemma do not end the answer after the label; Qwen3.5 stops by itself on 22 items but writes
  a reasoning block before the label. Base models asked to follow an instruction without examples
  often behave this way; the main benchmark avoids it with few-shot prompts and stop strings.
* One greedy run per model, with a fixed budget of 256 new tokens.
* This is not a ranking of the six models, and it is not endorsed by TÜBİTAK BİLGEM or by any of
  the model publishers.

## Source and permission

The set and the protocol are the work of Murat Güney Larranaga (KODA AI CORE / KODA AI Research,
ORCID [0009-0008-1776-8581](https://orcid.org/0009-0008-1776-8581)). His technical report:
*KODA AI CORE — Semantic Reliability in the Bilge-9B Ecosystem: A Comparative Technical Evaluation (R02)*,
https://doi.org/10.5281/zenodo.25818711.

He shared the set for independent evaluation. The aggregated results on this page are published
with his permission (31 December 2026). The figures here may be reused under CC BY 4.0 like the
other result files of this repository; that licence does not extend to the KODA set, which is not
part of the repository.
