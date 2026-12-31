"""Prints the report's tables from results/summary.json as compact tab-separated text.

Usage: python -m bench.report.tables [section ...]
Sections: tokenizer generation open_ended rag lm_eval subjects throughput derived chart_rows (default: all).
"""
import json
import sys

from .. import config

LM_EVAL_TASKS = (
    "bilgem_arc_challenge_tr", "bilgem_arc_challenge_en", "bilgem_piqa_tr", "bilgem_piqa_en", "bilgem_hellaswag_tr",
    "hellaswag", "belebele_tur_Latn", "belebele_eng_Latn", "xnli_tr", "xnli_en", "xcopa_tr", "turkishmmlu",
    "include_base_44_turkish", "global_mmlu_full_tr", "global_mmlu_full_en", "bilgem_gsm8k_tr", "bilgem_gsm8k_en",
)
ACCURACY_KEYS = ("acc,none", "exact_match,strict-match")


def percent(value: float) -> str:
    return f"{100 * value:.1f}"


def interval(block: dict, scale: float = 100) -> str:
    return f"{scale * block['mean']:.1f} [{scale * block['ci_low']:.1f}-{scale * block['ci_high']:.1f}]"


def emit(*cells) -> None:
    print("\t".join(str(cell) for cell in cells))


def tokenizer(summary: dict) -> None:
    emit("# tokenizer: tokens per word TR / EN, TR/EN token ratio")
    for model, block in summary["tokenizer"].items():
        cells = [f"{corpus}: {v['tr']['tokens_per_word']:.3f}/{v['en']['tokens_per_word']:.3f} r={v['tr_to_en_token_ratio']:.3f}" for corpus, v in block["corpora"].items()]
        emit(model, f"vocab={block['vocabulary_size']}", *cells)


def generation(summary: dict) -> None:
    emit("# generation: metric [95% CI] | second metric | difference to bilge [CI] p(bootstrap) p(McNemar) | prompt/completion tokens, truncated % | ttft p50 s, latency p50 s, decode tok/s")
    for task, block in summary["generation"].items():
        if task == "open_ended":
            continue
        for lang in config.LANGUAGES:
            for model, values in block[lang]["models"].items():
                metrics = [name for name in values if name not in ("tokens", "latency")]
                versus = block[lang]["vs_reference"].get(model, {}).get(metrics[0])
                difference = "" if not versus else (
                    f"{100 * versus['difference']:+.1f} [{100 * versus['ci_low']:+.1f},{100 * versus['ci_high']:+.1f}] p={versus['p_value']:.4f}"
                    + (f" mcnemar={versus['mcnemar']['p_value']:.1e}" if "mcnemar" in versus else "")
                )
                tokens, latency = values["tokens"], values.get("latency", {})
                emit(task, lang, model, interval(values[metrics[0]]), *(percent(values[name]["mean"]) for name in metrics[1:]), difference,
                     f"tok {tokens['prompt_mean']:.0f}/{tokens['completion_mean']:.0f} trunc {percent(tokens['truncated_share'])}",
                     f"ttft {latency.get('ttft_p50_s', 0):.3f} lat {latency.get('latency_p50_s', 0):.2f} dec {latency.get('decode_tokens_per_s', 0):.0f}")
        for model, gap in block["language_gap"].items():
            first = next(iter(gap.values()))
            emit(task, "TR-EN", model, f"{100 * first['difference']:+.1f} [{100 * first['ci_low']:+.1f},{100 * first['ci_high']:+.1f}] p={first['p_value']:.4f}")


def open_ended(summary: dict) -> None:
    emit("# open-ended: judge, lang, model, overall [CI], correctness, completeness, fluency, in-language %, completion tokens, truncated %")
    for judge, tasks in summary["judge"].items():
        for lang, models in tasks.get("open_ended", {}).items():
            for model, block in models.items():
                tokens = summary["generation"]["open_ended"][lang]["models"][model]["tokens"]
                emit(judge, lang, model, interval(block["overall"], 1), *(f"{block[name]['mean']:.2f}" for name in ("correctness", "completeness", "fluency")),
                     percent(block["in_expected_language_share"]), f"{tokens['completion_mean']:.0f}", percent(tokens["truncated_share"]))
        for task, langs in tasks.items():
            for lang, models in langs.items():
                for model, block in models.items():
                    if "judged_accuracy" in block:
                        emit(judge, task, lang, model, "judged accuracy", interval(block["judged_accuracy"]))
    for judge, langs in summary.get("rubric_vs_reference", {}).items():
        for lang, models in langs.items():
            for model, d in models.items():
                emit(judge, lang, model, "overall minus bilge", f"{d['difference']:+.2f} [{d['ci_low']:+.2f},{d['ci_high']:+.2f}] p={d['p_value']:.4f}")
    emit("# reviewer consistency", json.dumps(summary.get("reviewer_consistency", {})))
    for pair, block in summary.get("judge_agreement", {}).items():
        emit("# agreement", pair, json.dumps({kind: {key: round(value, 3) for key, value in values.items()} for kind, values in block.items()}))


def rag(summary: dict) -> None:
    emit("# retrieval: embedding, lang, recall@1/3/5, MRR@10")
    for embedding, block in summary["retrieval"].items():
        for lang, m in block["metrics"].items():
            emit(embedding, block["meta"]["dimension"], lang, percent(m["recall_at_1"]), percent(m["recall_at_3"]), percent(m["recall_at_5"]), f"{m['mrr_at_10']:.3f}")
    emit("# RAG F1 by whether the gold passage was retrieved: lang, model, n/F1 retrieved, n/F1 missing")
    for lang, models in summary["rag_breakdown"].items():
        for model, block in models.items():
            emit(lang, model, *(f"{block[part]['n']}/{percent(block[part]['f1'])}" for part in ("gold_retrieved", "gold_missing")))


def lm_eval(summary: dict) -> None:
    models = list(summary["lm_eval"])
    emit("# lm-eval accuracy % (stderr)", *models)
    for task in LM_EVAL_TASKS:
        cells = []
        for model in models:
            metrics = summary["lm_eval"][model].get(task, {}).get("metrics", {})
            key = next((name for name in ACCURACY_KEYS if name in metrics), None)
            cells.append("-" if key is None else f"{percent(metrics[key])} ({100 * metrics[key.replace(',', '_stderr,')]:.1f})")
        emit(task, summary["lm_eval"][models[0]].get(task, {}).get("samples"), *cells)


def subjects(summary: dict) -> None:
    models = list(summary["lm_eval"])
    emit("# TurkishMMLU and INCLUDE by subject, accuracy %", *models)
    names = [task for task in summary["lm_eval"][models[0]] if task.startswith(("turkishmmlu_", "include_base_44_turkish_"))]
    for task in names:
        emit(task, *(percent(summary["lm_eval"][model][task]["metrics"]["acc,none"]) if task in summary["lm_eval"][model] else "-" for model in models))


def throughput(summary: dict) -> None:
    emit("# throughput: model, lang, concurrency, tokens/s, ttft p50 ms, latency p50 s, J/token, mean W, peak MiB")
    for model, levels in summary["throughput"].items():
        for level in levels:
            emit(model, level["lang"], level["concurrency"], f"{level['throughput_tokens_per_s']:.0f}", f"{1000 * level['ttft_p50_s']:.0f}", f"{level['latency_p50_s']:.2f}",
                 f"{level.get('joules_per_output_token', 0):.2f}", f"{level.get('mean_power_w', 0):.0f}", f"{level.get('peak_memory_mib', 0):.0f}")
    for model, levels in summary.get("throughput_control", {}).items():
        for level in levels:
            emit("control", model, level["lang"], level["concurrency"], f"{level['original_tokens_per_s']:.1f}", f"{level['control_tokens_per_s']:.1f}", f"{100 * level['relative_difference']:+.2f}%")


PARALLEL_PAIRS = (
    ("bilgem_arc_challenge_tr", "bilgem_arc_challenge_en"), ("bilgem_piqa_tr", "bilgem_piqa_en"), ("belebele_tur_Latn", "belebele_eng_Latn"),
    ("xnli_tr", "xnli_en"), ("global_mmlu_full_tr", "global_mmlu_full_en"), ("bilgem_gsm8k_tr", "bilgem_gsm8k_en"),
)
TURKISH_TASKS = tuple(task for task in LM_EVAL_TASKS if task not in ("hellaswag",) and not task.endswith(("_en", "eng_Latn")))


def lm_eval_accuracy(summary: dict, model: str, task: str):
    metrics = summary["lm_eval"][model].get(task, {}).get("metrics", {})
    key = next((name for name in ACCURACY_KEYS if name in metrics), None)
    return None if key is None else metrics[key]


def generated_tokens_per_word(model: str, lang: str) -> float:
    """Tokens per whitespace-separated word in the model's own open-ended answers that ended naturally."""
    rows = [json.loads(line) for line in open(config.result_path(model, "open_ended", lang), encoding="utf-8")]
    finished = [row for row in rows if row["finish_reason"] == "stop" and row["answer"].split()]
    return sum(row["completion_tokens"] for row in finished) / sum(len(row["answer"].split()) for row in finished)


def derived(summary: dict) -> None:
    emit("# Turkish words per second = TR tokens/s divided by TR tokens per word (XQuAD passages); model, c=1, c=32, tokens/word of own TR / EN answers")
    for model, levels in summary["throughput"].items():
        per_word = summary["tokenizer"][model]["corpora"]["xquad_passages"]["tr"]["tokens_per_word"]
        rate = {level["concurrency"]: level["throughput_tokens_per_s"] / per_word for level in levels if level["lang"] == "tr"}
        emit(model, f"{rate[1]:.1f}", f"{rate[32]:.0f}", f"{generated_tokens_per_word(model, 'tr'):.2f}", f"{generated_tokens_per_word(model, 'en'):.2f}")
    models = list(summary["lm_eval"])
    emit("# TR minus EN accuracy (points) on parallel benchmarks, then mean", *models)
    gaps = {model: [] for model in models}
    for turkish, english in PARALLEL_PAIRS:
        cells = []
        for model in models:
            first, second = lm_eval_accuracy(summary, model, turkish), lm_eval_accuracy(summary, model, english)
            if first is None or second is None:
                cells.append("-")
                continue
            gaps[model].append(100 * (first - second))
            cells.append(f"{100 * (first - second):+.1f}")
        emit(turkish, *cells)
    emit("mean", *(f"{sum(values) / len(values):+.1f}" if values else "-" for values in gaps.values()))
    emit("# rank on Turkish benchmarks (1 = best)", *models)
    totals = {model: [] for model in models}
    for task in TURKISH_TASKS:
        scores = {model: lm_eval_accuracy(summary, model, task) for model in models}
        if any(score is None for score in scores.values()):
            continue
        ordered = sorted(models, key=lambda model: -scores[model])
        for model in models:
            totals[model].append(ordered.index(model) + 1)
        emit(task, *(ordered.index(model) + 1 for model in models))
    emit("mean rank / mean accuracy", *(f"{sum(values) / len(values):.2f}" if values else "-" for values in totals.values()))
    emit("mean TR accuracy", *(percent(sum(lm_eval_accuracy(summary, model, task) or 0 for task in TURKISH_TASKS) / len(TURKISH_TASKS)) for model in models))


TASK_LABELS = {
    "bilgem_arc_challenge_tr": "ARC-Challenge-TR", "bilgem_piqa_tr": "PIQA-TR", "bilgem_hellaswag_tr": "HellaSwag-TR", "belebele_tur_Latn": "Belebele (Türkçe)",
    "xnli_tr": "XNLI (Türkçe)", "xcopa_tr": "XCOPA (Türkçe)", "turkishmmlu": "TurkishMMLU", "include_base_44_turkish": "INCLUDE (Türkçe)",
    "global_mmlu_full_tr": "Global-MMLU (Türkçe)", "bilgem_gsm8k_tr": "GSM8K-TR",
}
PRIMARY_RUBRIC_JUDGE = "claude-opus-5-5"
PAIR_LABELS = ("ARC-Challenge", "PIQA", "Belebele", "XNLI", "Global-MMLU", "GSM8K")


def js_rows(rows: list) -> str:
    """Rows as a JavaScript array literal (single-quoted strings), ready to paste into a chart's `sources`."""
    def literal(value):
        return f"'{value}'" if isinstance(value, str) else f"{value:g}"
    return "[" + ",".join("{" + ", ".join(f"{key}:{literal(value)}" for key, value in row.items()) + "}" for row in rows) + "]"


def chart_rows(summary: dict) -> None:
    names = {key: spec["display_name"] for key, spec in summary["models"].items()}
    generation_metric = {"closed_book_qa": "f1", "math_gsm8k": "correct", "context_qa": "f1", "rag_qa": "f1"}
    for task, metric in generation_metric.items():
        block = summary["generation"][task]
        rows = [{"model": names[m], "mslug": m, "tr": round(100 * block["tr"]["models"][m][metric]["mean"], 1), "en": round(100 * block["en"]["models"][m][metric]["mean"], 1)} for m in block["tr"]["models"]]
        emit(f"## {task}", js_rows(rows))
    review = summary["judge"][PRIMARY_RUBRIC_JUDGE]["open_ended"]
    emit("## open_ended", js_rows([{"model": names[m], "mslug": m, "tr": round(review["tr"][m]["overall"]["mean"], 2), "en": round(review["en"][m]["overall"]["mean"], 2)} for m in summary["models"] if m in review["tr"]]))
    models = list(summary["lm_eval"])
    strip = [{"task": TASK_LABELS[task], "tslug": task.replace("_", "-"), "model": names[m], "mslug": m, "acc": round(100 * lm_eval_accuracy(summary, m, task), 1)}
             for task in TURKISH_TASKS for m in models if lm_eval_accuracy(summary, m, task) is not None]
    emit("## lm_eval_turkish", js_rows(strip))
    gaps = [{"pair": label, "model": names[m], "mslug": m, "gap": round(100 * (lm_eval_accuracy(summary, m, tr) - lm_eval_accuracy(summary, m, en)), 1)}
            for label, (tr, en) in zip(PAIR_LABELS, PARALLEL_PAIRS) for m in models if lm_eval_accuracy(summary, m, tr) is not None and lm_eval_accuracy(summary, m, en) is not None]
    emit("## tr_en_gap", js_rows(gaps))
    speed = []
    for m, levels in summary["throughput"].items():
        by_level = {level["concurrency"]: level for level in levels if level["lang"] == "tr"}
        speed.append({"model": names[m], "mslug": m, "tps1": round(by_level[1]["throughput_tokens_per_s"], 1), "tps32": round(by_level[32]["throughput_tokens_per_s"]),
                      "tpw": round(summary["tokenizer"][m]["corpora"]["xquad_passages"]["tr"]["tokens_per_word"], 3)})
    emit("## throughput", js_rows(speed))


SECTIONS = {"tokenizer": tokenizer, "generation": generation, "open_ended": open_ended, "rag": rag, "lm_eval": lm_eval, "subjects": subjects, "throughput": throughput, "derived": derived, "chart_rows": chart_rows}


def main() -> None:
    summary = json.loads((config.RESULTS_DIR / "summary.json").read_text())
    for name in sys.argv[1:] or SECTIONS:
        SECTIONS[name](summary)


if __name__ == "__main__":
    main()
