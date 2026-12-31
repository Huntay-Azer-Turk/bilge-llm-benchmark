"""Builds the shared retrieval layer of the RAG test and stores what was retrieved.

One embedding model and one vector store serve both generator models, so the
documents each model sees are identical. Run once, before the generators:
    python -m bench.rag_index --embedding bge-m3
The primary embedding writes data/rag_retrieval.json (used by the RAG task);
any other embedding writes data/rag_retrieval_<key>.json for the retrieval-only
embedding comparison.
"""
import argparse
import json
from dataclasses import dataclass

from datasets import load_dataset
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from . import config, data_sources
from .tasks.context_qa import split_demonstrations

QDRANT_URL = "http://127.0.0.1:6333"
PRIMARY_EMBEDDING = "bge-m3"
CORPUS_LANG = "tr"
WIKIPEDIA_REPO, WIKIPEDIA_CONFIG = "wikimedia/wikipedia", "20231101.tr"
DISTRACTOR_TARGET = 8000
PASSAGES_PER_ARTICLE = 3
MIN_WORDS, MAX_WORDS = 60, 220
SEARCH_DEPTH = 10
STORED_PASSAGES = 5


@dataclass(frozen=True)
class EmbeddingSpec:
    hf_id: str
    dimension: int
    trust_remote_code: bool = False


EMBEDDINGS = {
    "bge-m3": EmbeddingSpec("BAAI/bge-m3", 1024),
    "qwen3-embedding-0.6b": EmbeddingSpec("Qwen/Qwen3-Embedding-0.6B", 1024),
    "bilge-embedding-1b": EmbeddingSpec("BILGEM-AI/Bilge-embedding-1B", 2048, trust_remote_code=True),
}


def collect_distractors() -> list:
    """Turkish Wikipedia paragraphs that make retrieval non-trivial."""
    passages = []
    articles = load_dataset(WIKIPEDIA_REPO, WIKIPEDIA_CONFIG, split="train", streaming=True)
    for article in articles:
        taken = 0
        for paragraph in article["text"].split("\n\n"):
            paragraph = " ".join(paragraph.split())
            if MIN_WORDS <= len(paragraph.split()) <= MAX_WORDS:
                passages.append({"text": paragraph, "source": "wikipedia", "title": article["title"]})
                taken += 1
                if taken == PASSAGES_PER_ARTICLE:
                    break
        if len(passages) >= DISTRACTOR_TARGET:
            break
    return passages[:DISTRACTOR_TARGET]


def build_corpus(xquad_items: list) -> tuple:
    """Returns (passages, gold passage index per XQuAD passage text)."""
    passages, gold_index = [], {}
    for item in xquad_items:
        text = item["context"][CORPUS_LANG]
        if text not in gold_index:
            gold_index[text] = len(passages)
            passages.append({"text": text, "source": "xquad", "title": ""})
    passages.extend(collect_distractors())
    return passages, gold_index


def index_corpus(client: QdrantClient, collection: str, spec: EmbeddingSpec, vectors, passages: list) -> None:
    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(
        collection, vectors_config=models.VectorParams(size=spec.dimension, distance=models.Distance.COSINE)
    )
    batch_size = 256
    for start in range(0, len(passages), batch_size):
        batch = range(start, min(start + batch_size, len(passages)))
        client.upsert(
            collection,
            points=[models.PointStruct(id=index, vector=vectors[index].tolist(), payload=passages[index]) for index in batch],
        )


def search(client: QdrantClient, collection: str, vector) -> list:
    """Exact (brute-force) nearest neighbours, so index approximation is not a variable."""
    response = client.query_points(
        collection, query=vector.tolist(), limit=SEARCH_DEPTH,
        search_params=models.SearchParams(exact=True), with_payload=True,
    )
    return [(point.id, point.payload["text"]) for point in response.points]


def retrieval_metrics(gold_ranks: list) -> dict:
    total = len(gold_ranks)
    return {
        "queries": total,
        "recall_at_1": sum(0 < rank <= 1 for rank in gold_ranks) / total,
        "recall_at_3": sum(0 < rank <= 3 for rank in gold_ranks) / total,
        "recall_at_5": sum(0 < rank <= 5 for rank in gold_ranks) / total,
        "mrr_at_10": sum(1 / rank for rank in gold_ranks if rank) / total,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding", default=PRIMARY_EMBEDDING, choices=sorted(EMBEDDINGS))
    arguments = parser.parse_args()
    spec = EMBEDDINGS[arguments.embedding]
    collection = f"rag_{arguments.embedding.replace('-', '_').replace('.', '_')}"

    xquad_items = data_sources.load_xquad()
    demonstrations, evaluation = split_demonstrations(xquad_items)
    passages, gold_index = build_corpus(xquad_items)

    model = SentenceTransformer(spec.hf_id, trust_remote_code=spec.trust_remote_code, device="cuda")
    model.max_seq_length = 512
    passage_vectors = model.encode_document(
        [passage["text"] for passage in passages], batch_size=32, normalize_embeddings=True, show_progress_bar=True
    )
    client = QdrantClient(url=QDRANT_URL, timeout=120)
    index_corpus(client, collection, spec, passage_vectors, passages)

    output = {
        "meta": {
            "embedding": spec.hf_id, "dimension": spec.dimension, "vector_store": "Qdrant",
            "distance": "cosine", "search": "exact", "corpus_passages": len(passages),
            "gold_passages": len(gold_index), "distractor_passages": len(passages) - len(gold_index),
            "distractor_source": f"{WIKIPEDIA_REPO}:{WIKIPEDIA_CONFIG}",
        },
        "demonstrations": {}, "queries": {}, "metrics": {},
    }
    for lang in config.LANGUAGES:
        def retrieve(items: list) -> list:
            vectors = model.encode_query(
                [item["question"][lang] for item in items], batch_size=64, normalize_embeddings=True
            )
            return [search(client, collection, vector) for vector in vectors]

        demo_blocks = []
        for position, (demo, hits) in enumerate(zip(demonstrations, retrieve(demonstrations))):
            gold_text = demo["context"][CORPUS_LANG]
            other_text = next(text for _, text in hits if text != gold_text)
            ordered = [gold_text, other_text] if position % 2 == 0 else [other_text, gold_text]
            demo_blocks.append({"id": demo["id"], "passages": ordered})
        output["demonstrations"][lang] = demo_blocks

        queries, gold_ranks = {}, []
        for item, hits in zip(evaluation, retrieve(evaluation)):
            gold_id = gold_index[item["context"][CORPUS_LANG]]
            rank = next((position for position, (hit_id, _) in enumerate(hits, start=1) if hit_id == gold_id), 0)
            gold_ranks.append(rank)
            queries[item["id"]] = {"passages": [text for _, text in hits[:STORED_PASSAGES]], "gold_rank": rank}
        output["queries"][lang] = queries
        output["metrics"][lang] = retrieval_metrics(gold_ranks)
        print(lang, json.dumps(output["metrics"][lang]))

    suffix = "" if arguments.embedding == PRIMARY_EMBEDDING else f"_{arguments.embedding}"
    path = config.DATA_DIR / f"rag_retrieval{suffix}.json"
    path.write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
    print("written", path)


if __name__ == "__main__":
    main()
