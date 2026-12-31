"""Collects every raw result into results/summary.json, the single source for the report.

Usage: python -m bench.report.aggregate
"""
import csv
import glob
import json
from pathlib import Path
from statistics import mean, quantiles

from .. import config
from . import statistics as stats

GENERATION_TASKS = {
    "closed_book_qa": ("f1", "exact_match"),
    "math_gsm8k": ("correct",),
    "context_qa": ("f1", "exact_match"),
    "rag_qa": ("f1", "exact_match"),
    "open_ended": (),
}
BINARY_METRICS = {"exact_match", "correct"}
JUDGE_RUBRIC_FIELDS = ("overall", "correctness", "completeness", "fluency")


def read_jsonl(path) -> list:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def percentile(values: list, percent: int) -> float:
    return quantiles(values, n=100, method="inclusive")[percent - 1]


def quality_block(rows: list, metrics: tuple) -> dict:
    block = {metric: stats.mean_with_interval([row["scores"][metric] for row in rows]) for metric in metrics}
    block["tokens"] = {
        "prompt_mean": mean(row["prompt_tokens"] for row in rows),
        "completion_mean": mean(row["completion_tokens"] for row in rows),
        "completion_p95": percentile([row["completion_tokens"] for row in rows], 95),
        "truncated_share": mean(float(row["finish_reason"] == "length") for row in rows),
    }
    return block


def latency_block(rows: list) -> dict:
    """Per-request timings from the one-request-at-a-time runs."""
    latencies = [row["latency_s"] for row in rows]
    ttfts = [row["ttft_s"] for row in rows]
    decode_rates = [
        (row["completion_tokens"] - 1) / (row["latency_s"] - row["ttft_s"])
        for row in rows if row["completion_tokens"] > 1 and row["latency_s"] > row["ttft_s"]
    ]
    return {
        "requests": len(rows),
        "ttft_p50_s": percentile(ttfts, 50), "ttft_p95_s": percentile(ttfts, 95),
        "latency_mean_s": mean(latencies), "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "decode_tokens_per_s": mean(decode_rates) if decode_rates else None,
        "prompt_tokens_mean": mean(row["prompt_tokens"] for row in rows),
        "completion_tokens_mean": mean(row["completion_tokens"] for row in rows),
    }


def compare_models(rows: dict, reference_rows: dict, metrics: tuple) -> dict:
    """Paired comparison (model minus reference) on the items both models answered."""
    shared = sorted(set(rows) & set(reference_rows))
    comparison = {}
    for metric in metrics:
        values = [rows[item]["scores"][metric] for item in shared]
        reference_values = [reference_rows[item]["scores"][metric] for item in shared]
        comparison[metric] = stats.paired_difference(values, reference_values)
        if metric in BINARY_METRICS:
            comparison[metric]["mcnemar"] = stats.mcnemar_exact(values, reference_values)
    return comparison


def generation_summary(models: list) -> dict:
    summary = {}
    for task, metrics in GENERATION_TASKS.items():
        summary[task] = {}
        for lang in config.LANGUAGES:
            per_model, rows_by_model = {}, {}
            for model in models:
                path = config.result_path(model, task, lang)
                if not path.exists():
                    continue
                rows = read_jsonl(path)
                rows_by_model[model] = {row["id"]: row for row in rows}
                per_model[model] = quality_block(rows, metrics)
                sequential_path = config.result_path(model, f"seq_{task}", lang)
                if sequential_path.exists():
                    per_model[model]["latency"] = latency_block(read_jsonl(sequential_path))
            block = {"models": per_model}
            reference = config.REFERENCE_MODEL
            if metrics and reference in rows_by_model:
                block["vs_reference"] = {
                    model: compare_models(rows_by_model[model], rows_by_model[reference], metrics)
                    for model in rows_by_model if model != reference
                }
            summary[task][lang] = block
        for model in models:
            paths = {lang: config.result_path(model, task, lang) for lang in config.LANGUAGES}
            if not metrics or not all(path.exists() for path in paths.values()):
                continue
            rows = {lang: {row["id"]: row for row in read_jsonl(paths[lang])} for lang in config.LANGUAGES}
            shared = sorted(set(rows["tr"]) & set(rows["en"]))
            summary[task].setdefault("language_gap", {})[model] = {
                metric: stats.paired_difference(
                    [rows["tr"][item]["scores"][metric] for item in shared],
                    [rows["en"][item]["scores"][metric] for item in shared],
                )
                for metric in metrics
            }
    return summary


def rag_breakdown(models: list) -> dict:
    """RAG answer quality split by whether the gold passage was among the retrieved documents."""
    breakdown = {}
    for lang in config.LANGUAGES:
        breakdown[lang] = {}
        for model in models:
            path = config.result_path(model, "rag_qa", lang)
            if not path.exists():
                continue
            rows = read_jsonl(path)
            for label, wanted in (("gold_retrieved", True), ("gold_missing", False)):
                subset = [row for row in rows if row["gold_in_context"] is wanted]
                if subset:
                    breakdown[lang].setdefault(model, {})[label] = {
                        "n": len(subset),
                        "f1": mean(row["scores"]["f1"] for row in subset),
                        "exact_match": mean(row["scores"]["exact_match"] for row in subset),
                    }
    return breakdown


def judge_summary(models: list) -> dict:
    summary = {}
    for path in sorted(glob.glob(str(config.RESULTS_DIR / "judgements" / "*" / "*.jsonl"))):
        verdicts = read_jsonl(path)
        if not verdicts or verdicts[0]["model"] not in models:
            continue
        head = verdicts[0]
        target = summary.setdefault(head["judge"], {}).setdefault(head["task"], {}).setdefault(head["lang"], {})
        if "correct" in head:
            target[head["model"]] = {"judged_accuracy": stats.mean_with_interval([float(v["correct"]) for v in verdicts])}
        else:
            block = {field: stats.mean_with_interval([v[field] for v in verdicts]) for field in JUDGE_RUBRIC_FIELDS}
            block["in_expected_language_share"] = mean(float(v["in_expected_language"]) for v in verdicts)
            target[head["model"]] = block
    return summary


def rubric_differences(models: list) -> dict:
    """Paired difference of each model's overall rubric score to the reference model, per judge and language."""
    verdicts = {}
    for path in sorted(glob.glob(str(config.RESULTS_DIR / "judgements" / "*" / "open_ended_*.jsonl"))):
        rows = read_jsonl(path)
        if rows and rows[0]["model"] in models and "overall" in rows[0]:
            verdicts[(rows[0]["judge"], rows[0]["lang"], rows[0]["model"])] = {row["id"]: row["overall"] for row in rows}
    summary = {}
    for (judge, lang, model), scores in verdicts.items():
        reference = verdicts.get((judge, lang, config.REFERENCE_MODEL))
        if model == config.REFERENCE_MODEL or reference is None:
            continue
        shared = sorted(set(scores) & set(reference))
        summary.setdefault(judge, {}).setdefault(lang, {})[model] = stats.paired_difference([scores[item] for item in shared], [reference[item] for item in shared])
    return summary


def read_verdicts() -> dict:
    """Every stored verdict as {judge: {(task, lang, model, item id): verdict}}."""
    verdicts = {}
    for path in sorted(glob.glob(str(config.RESULTS_DIR / "judgements" / "*" / "*.jsonl"))):
        for row in read_jsonl(path):
            verdicts.setdefault(row["judge"], {})[(row["task"], row["lang"], row["model"], row["id"])] = row
    return verdicts


def pearson(first: list, second: list) -> float:
    mean_first, mean_second = mean(first), mean(second)
    covariance = sum((a - mean_first) * (b - mean_second) for a, b in zip(first, second))
    spread = (sum((a - mean_first) ** 2 for a in first) * sum((b - mean_second) ** 2 for b in second)) ** 0.5
    return covariance / spread if spread else 0.0


def cohen_kappa(first: list, second: list) -> float:
    observed = mean(float(a == b) for a, b in zip(first, second))
    expected = mean(first) * mean(second) + (1 - mean(first)) * (1 - mean(second))
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def judge_agreement() -> dict:
    """Agreement of every pair of judges on the answers both of them scored."""
    verdicts = read_verdicts()
    judges = sorted(verdicts)
    agreement = {}
    for index, first_judge in enumerate(judges):
        for second_judge in judges[index + 1:]:
            shared = sorted(set(verdicts[first_judge]) & set(verdicts[second_judge]))
            rubric = [key for key in shared if "overall" in verdicts[first_judge][key] and "overall" in verdicts[second_judge][key]]
            binary = [key for key in shared if "correct" in verdicts[first_judge][key] and "correct" in verdicts[second_judge][key]]
            block = {}
            if rubric:
                first = [verdicts[first_judge][key]["overall"] for key in rubric]
                second = [verdicts[second_judge][key]["overall"] for key in rubric]
                gaps = [abs(a - b) for a, b in zip(first, second)]
                block["rubric_overall"] = {
                    "answers": len(rubric), "pearson_r": pearson(first, second), "mean_absolute_gap": mean(gaps),
                    "identical_share": mean(float(gap == 0) for gap in gaps), "within_one_point_share": mean(float(gap <= 1) for gap in gaps),
                    "mean_first": mean(first), "mean_second": mean(second),
                }
            if binary:
                first = [float(verdicts[first_judge][key]["correct"]) for key in binary]
                second = [float(verdicts[second_judge][key]["correct"]) for key in binary]
                block["binary_correct"] = {"answers": len(binary), "agreement_share": mean(float(a == b) for a, b in zip(first, second)), "cohen_kappa": cohen_kappa(first, second)}
            if block:
                agreement[f"{first_judge} vs {second_judge}"] = block
    return agreement


def read_telemetry() -> list:
    path = config.ROOT / "logs" / "gpu_telemetry.csv"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as handle:
        return [
            (float(row["epoch_s"]), float(row["power_w"]), float(row["memory_mib"]))
            for row in csv.DictReader(handle) if row["power_w"] not in ("", "[N/A]")
        ]


def window_power(telemetry: list, started_at: float, finished_at: float) -> dict:
    samples = [(power, memory) for epoch, power, memory in telemetry if started_at <= epoch <= finished_at]
    if not samples:
        return {}
    return {"mean_power_w": mean(power for power, _ in samples), "peak_memory_mib": max(memory for _, memory in samples)}


def throughput_summary(models: list) -> dict:
    telemetry = read_telemetry()
    summary = {}
    for model in models:
        path = config.RESULTS_DIR / model / "perf_throughput.json"
        if not path.exists():
            continue
        levels = json.loads(path.read_text())
        for level in levels:
            power = window_power(telemetry, level["started_at"], level["finished_at"])
            level.update(power)
            if power:
                level["joules_per_output_token"] = power["mean_power_w"] * level["wall_time_s"] / level["output_tokens"]
        summary[model] = levels
    return summary


def throughput_control(models: list) -> dict:
    """Repeat throughput runs made on an otherwise idle machine, next to the original run of the same load."""
    control = {}
    for model in models:
        quiet_path = config.RESULTS_DIR / model / "perf_throughput_quiet.json"
        if not quiet_path.exists():
            continue
        original = {(level["lang"], level["concurrency"]): level for level in json.loads((config.RESULTS_DIR / model / "perf_throughput.json").read_text())}
        control[model] = [
            {
                "lang": level["lang"],
                "concurrency": level["concurrency"],
                "original_tokens_per_s": original[(level["lang"], level["concurrency"])]["throughput_tokens_per_s"],
                "control_tokens_per_s": level["throughput_tokens_per_s"],
                "relative_difference": level["throughput_tokens_per_s"] / original[(level["lang"], level["concurrency"])]["throughput_tokens_per_s"] - 1,
            }
            for level in json.loads(quiet_path.read_text())
        ]
    return control


def reviewer_consistency() -> dict:
    """How closely a reviewer's second scoring of hidden anchor answers matches the first (overall score, 1-5)."""
    summary = {}
    for path in sorted(glob.glob(str(config.RESULTS_DIR / "judgements" / "*" / "anchors_*.json"))):
        pairs = json.loads(Path(path).read_text())
        gaps = [abs(pair["first"]["overall"] - pair["second"]["overall"]) for pair in pairs]
        summary.setdefault(Path(path).parent.name, {})[Path(path).stem] = {
            "anchors": len(pairs),
            "mean_first": mean(pair["first"]["overall"] for pair in pairs),
            "mean_second": mean(pair["second"]["overall"] for pair in pairs),
            "mean_absolute_gap": mean(gaps),
            "identical_share": mean(float(gap == 0) for gap in gaps),
            "within_one_point_share": mean(float(gap <= 1) for gap in gaps),
        }
    return summary


def tokenizer_summary(models: list) -> dict:
    summary = {}
    for model in models:
        path = config.RESULTS_DIR / model / "tokenizer_efficiency.json"
        if path.exists():
            summary[model] = json.loads(path.read_text())
    return summary


def pooled_accuracy(merged: dict, prefix: str) -> dict:
    """Sample-weighted accuracy over the sub-tasks of a benchmark that lm-eval reports only per subject."""
    parts = [entry for task, entry in merged.items() if task.startswith(prefix) and entry["samples"]]
    total = sum(entry["samples"] for entry in parts)
    accuracy = sum(entry["samples"] * entry["metrics"]["acc,none"] for entry in parts) / total
    variance = sum((entry["samples"] * entry["metrics"]["acc_stderr,none"]) ** 2 for entry in parts) / total ** 2
    return {"metrics": {"acc,none": accuracy, "acc_stderr,none": variance ** 0.5}, "samples": total, "num_fewshot": None}


def lm_eval_summary(models: list) -> dict:
    """Latest lm-evaluation-harness result per model and task (several runs are merged)."""
    summary = {}
    for model in models:
        merged = {}
        for path in sorted(glob.glob(str(config.RESULTS_DIR / "lm_eval" / model / "**" / "results_*.json"), recursive=True)):
            payload = json.loads(open(path, encoding="utf-8").read())
            for task, values in payload["results"].items():
                merged[task] = {
                    "metrics": {key: value for key, value in values.items() if key != "alias"},
                    "samples": payload.get("n-samples", {}).get(task, {}).get("effective"),
                    "num_fewshot": payload.get("n-shot", {}).get(task),
                }
        if any(task.startswith("turkishmmlu_") for task in merged):
            merged["turkishmmlu"] = pooled_accuracy(merged, "turkishmmlu_")
        if merged:
            summary[model] = merged
    return summary


def retrieval_summary() -> dict:
    summary = {}
    for path in sorted(glob.glob(str(config.DATA_DIR / "rag_retrieval*.json"))):
        payload = json.loads(open(path, encoding="utf-8").read())
        summary[payload["meta"]["embedding"]] = {"meta": payload["meta"], "metrics": payload["metrics"]}
    return summary


def main() -> None:
    models = config.models_with_results()
    summary = {
        "models": {key: config.MODELS[key].__dict__ for key in models},
        "generation": generation_summary(models),
        "rag_breakdown": rag_breakdown(models),
        "judge": judge_summary(models),
        "rubric_vs_reference": rubric_differences(models),
        "reviewer_consistency": reviewer_consistency(),
        "judge_agreement": judge_agreement(),
        "throughput": throughput_summary(models),
        "throughput_control": throughput_control(models),
        "tokenizer": tokenizer_summary(models),
        "lm_eval": lm_eval_summary(models),
        "retrieval": retrieval_summary(),
    }
    path = config.RESULTS_DIR / "summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("written", path)


if __name__ == "__main__":
    main()
