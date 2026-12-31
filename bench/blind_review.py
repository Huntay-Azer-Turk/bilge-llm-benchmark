"""Second, independent rating of the open-ended answers by a reviewer who cannot see the model.

`export` groups the answers of the chosen models by question, shuffles them, gives each an
anonymous code and writes a review sheet plus a private key file. Answers that the same
reviewer scored in an earlier batch can be mixed in as hidden anchors (`--anchors`), which
measures how consistently the reviewer scores across batches. `import` reads the reviewer's
scores (keyed by anonymous code) and stores them, mapped back to the models, in the same
format as the automatic judge; anchor scores are stored next to their first-pass scores.
Usage: python -m bench.blind_review export [--models a,b --tag batch2 --anchors 10 --reviewer NAME]
       python -m bench.blind_review import --scores FILE --reviewer NAME [--tag batch2]
"""
import argparse
import json
import random

from . import config

TASK = "open_ended"
SHUFFLE_SEED = 77
SCORE_FIELDS = ("correctness", "completeness", "fluency", "overall")


def sheet_paths(tag: str) -> tuple:
    suffix = f"_{tag}" if tag else ""
    return config.DATA_DIR / f"blind_review_sheet{suffix}.json", config.DATA_DIR / f"blind_review_key{suffix}.json"


def judgement_path(reviewer: str, lang: str, model_key: str):
    return config.RESULTS_DIR / "judgements" / reviewer / f"{TASK}_{lang}_{model_key}.jsonl"


def read_jsonl(path) -> list:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def read_answers(model_key: str, lang: str) -> list:
    return read_jsonl(config.result_path(model_key, TASK, lang))


def pick_anchors(batch_models: list, lang: str, count: int, reviewer: str, rng: random.Random) -> list:
    """Answers of models outside this batch that `reviewer` has already scored, drawn at random."""
    pool = []
    for model in config.MODELS:
        if model not in batch_models and judgement_path(reviewer, lang, model).exists():
            pool.extend((model, row) for row in read_answers(model, lang))
    return rng.sample(pool, min(count, len(pool)))


def export_sheet(models: list, tag: str, anchors_per_language: int, reviewer: str) -> None:
    sheet_path, key_path = sheet_paths(tag)
    if key_path.exists():
        raise SystemExit(f"{key_path} exists; exporting again would break the link to scores already given")
    rng = random.Random(SHUFFLE_SEED)
    sheet, key = [], {}
    for lang in config.LANGUAGES:
        entries = [(model, row, False) for model in models for row in read_answers(model, lang)]
        entries += [(model, row, True) for model, row in pick_anchors(models, lang, anchors_per_language, reviewer, rng)]
        rng.shuffle(entries)
        questions = {}
        for index, (model, row, is_anchor) in enumerate(entries):
            code = f"{tag or 'batch1'}-{lang}-{index:03d}"
            key[code] = {"model": model, "id": row["id"], "lang": lang, "anchor": is_anchor}
            question = questions.setdefault(
                row["id"], {"lang": lang, "id": row["id"], "question": row["question"], "key_points": row["reference"], "answers": []}
            )
            question["answers"].append({"code": code, "answer": row["answer"]})
        sheet.extend(questions[question_id] for question_id in sorted(questions))
    sheet_path.write_text(json.dumps(sheet, ensure_ascii=False, indent=1), encoding="utf-8")
    key_path.write_text(json.dumps(key, indent=1), encoding="utf-8")
    print("answers to review:", len(key), "of which anchors:", sum(entry["anchor"] for entry in key.values()))


def to_record(entry: dict, verdict: dict, reviewer: str) -> dict:
    record = {"id": entry["id"], "model": entry["model"], "task": TASK, "lang": entry["lang"], "judge": reviewer}
    record.update({field: int(verdict[field]) for field in SCORE_FIELDS})
    record["in_expected_language"] = bool(verdict["in_expected_language"])
    return record


def write_model_scores(records: list, reviewer: str) -> None:
    grouped = {}
    for record in records:
        grouped.setdefault((record["lang"], record["model"]), []).append(record)
    for (lang, model), group in grouped.items():
        path = judgement_path(reviewer, lang, model)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            for record in sorted(group, key=lambda item: item["id"]):
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_anchor_scores(records: list, reviewer: str, tag: str) -> None:
    """Store the second-pass score of every anchor next to the score the same reviewer gave it before."""
    pairs = []
    for record in records:
        first = next(row for row in read_jsonl(judgement_path(reviewer, record["lang"], record["model"])) if row["id"] == record["id"])
        pairs.append({
            "id": record["id"], "model": record["model"], "lang": record["lang"],
            "first": {field: first[field] for field in SCORE_FIELDS},
            "second": {field: record[field] for field in SCORE_FIELDS},
        })
    path = config.RESULTS_DIR / "judgements" / reviewer / f"anchors_{tag or 'batch1'}.json"
    path.write_text(json.dumps(pairs, indent=1), encoding="utf-8")


def import_scores(scores_path: str, reviewer: str, tag: str) -> None:
    key = json.loads(sheet_paths(tag)[1].read_text())
    with open(scores_path, encoding="utf-8") as handle:
        scores = json.load(handle)
    missing = sorted(set(key) - set(scores))
    if missing:
        raise SystemExit(f"missing scores for {len(missing)} answers, e.g. {missing[:5]}")
    model_records, anchor_records = [], []
    for code, entry in key.items():
        target = anchor_records if entry.get("anchor") else model_records
        target.append(to_record(entry, scores[code], reviewer))
    write_model_scores(model_records, reviewer)
    if anchor_records:
        write_anchor_scores(anchor_records, reviewer, tag)
    print("imported", len(model_records), "scores and", len(anchor_records), "anchor scores for", reviewer)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("export", "import"))
    parser.add_argument("--models", default=",".join(config.MODELS), help="comma-separated model keys of this batch")
    parser.add_argument("--tag", default="", help="batch name; gives the sheet, key and anchor files their own names")
    parser.add_argument("--anchors", type=int, default=0, help="already-scored answers per language to mix in")
    parser.add_argument("--scores")
    parser.add_argument("--reviewer")
    arguments = parser.parse_args()
    if arguments.action == "export":
        export_sheet(arguments.models.split(","), arguments.tag, arguments.anchors, arguments.reviewer or "")
    else:
        import_scores(arguments.scores, arguments.reviewer, arguments.tag)


if __name__ == "__main__":
    main()
