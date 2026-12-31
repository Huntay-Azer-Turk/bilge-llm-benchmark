"""How many tokens each model's tokenizer needs for the same content in Turkish and English.

Uses professionally aligned parallel text (XQuAD passages and questions, GSM8K
problems and solutions), so the TR/EN ratio reflects the tokenizer, not the content.
Usage: python -m bench.tokenizer_efficiency --models qwen,bilge
"""
import argparse
import json

from transformers import AutoTokenizer

from . import config, data_sources


def parallel_corpora() -> dict:
    """name -> {'tr': [texts], 'en': [texts]} with aligned positions."""
    xquad = data_sources.load_xquad()
    gsm8k = data_sources.load_gsm8k()["test"]
    seen, passages = set(), {"tr": [], "en": []}
    for item in xquad:
        if item["context"]["en"] not in seen:
            seen.add(item["context"]["en"])
            for lang in config.LANGUAGES:
                passages[lang].append(item["context"][lang])
    return {
        "xquad_passages": passages,
        "xquad_questions": {lang: [item["question"][lang] for item in xquad] for lang in config.LANGUAGES},
        "gsm8k_problems": {lang: [item["question"][lang] for item in gsm8k] for lang in config.LANGUAGES},
        "gsm8k_solutions": {lang: [item["answer"][lang] for item in gsm8k] for lang in config.LANGUAGES},
    }


def measure(tokenizer, texts: list) -> dict:
    token_counts = [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]
    tokens = sum(token_counts)
    words = sum(len(text.split()) for text in texts)
    characters = sum(len(text) for text in texts)
    return {
        "texts": len(texts), "tokens": tokens, "words": words, "characters": characters,
        "tokens_per_word": tokens / words, "characters_per_token": characters / tokens,
        "token_counts": token_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=",".join(config.MODELS))
    arguments = parser.parse_args()
    corpora = parallel_corpora()
    for model_key in arguments.models.split(","):
        tokenizer = AutoTokenizer.from_pretrained(config.MODELS[model_key].hf_id)
        report = {"model": model_key, "vocabulary_size": len(tokenizer), "corpora": {}}
        for name, texts in corpora.items():
            per_lang = {lang: measure(tokenizer, texts[lang]) for lang in config.LANGUAGES}
            ratios = [tr / en for tr, en in zip(per_lang["tr"].pop("token_counts"), per_lang["en"].pop("token_counts")) if en]
            per_lang["tr_to_en_token_ratio"] = per_lang["tr"]["tokens"] / per_lang["en"]["tokens"]
            per_lang["tr_to_en_token_ratio_per_text_mean"] = sum(ratios) / len(ratios)
            report["corpora"][name] = per_lang
            print(model_key, name, {lang: round(per_lang[lang]["tokens_per_word"], 3) for lang in config.LANGUAGES},
                  "TR/EN", round(per_lang["tr_to_en_token_ratio"], 3))
        path = config.RESULTS_DIR / model_key / "tokenizer_efficiency.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
