"""Read-only live ON/OFF retrieval evaluation for chat query rewriting."""
import argparse
import json
import time
from pathlib import Path

from weaviate.classes.query import Filter

from app.config import COLLECTION_NAME, DISTANCE_THRESHOLD
from app.services.embeddings import _query_cache
from app.services.rag_service import prepare_rag_pipeline
from app.services.vector_store import close_weaviate_client, get_weaviate_client

DATASET = Path(__file__).with_name("eval_dataset_query_rewriting.json")
SOURCE = "Attention is all you need.pdf"
DEFAULT_TENANT = "71ed3d1d-25a2-43f8-b3e3-3ea4e85a1a5b"
TOP_K = 4


def verify_gold_chunks(tenant_id: str, dataset: list[dict]) -> None:
    client = get_weaviate_client()
    try:
        collection = client.collections.get(COLLECTION_NAME)
        tenant_names = collection.tenants.get()
        if tenant_id not in tenant_names:
            raise RuntimeError(f"Benchmark tenant is not present in {COLLECTION_NAME}.")
        tenant_collection = collection.with_tenant(tenant_id)
        for item in dataset:
            for gold in item["gold"]:
                filters = Filter.all_of([
                    Filter.by_property("source").equal(gold["source"]),
                    Filter.by_property("page").equal(gold["page"]),
                    Filter.by_property("chunk_index").equal(gold["chunk_index"]),
                ])
                found = tenant_collection.query.fetch_objects(
                    limit=1, filters=filters, return_properties=["source", "page", "chunk_index", "content"],
                ).objects
                if not found:
                    raise RuntimeError(f"Gold chunk missing for dataset question {item['id']}: {gold}")
                if not found[0].properties.get("content", "").strip():
                    raise RuntimeError(f"Gold chunk is empty for dataset question {item['id']}: {gold}")
    finally:
        close_weaviate_client()


def evaluate(tenant_id: str, dataset: list[dict], rewrite: bool) -> dict:
    reciprocal_ranks = []
    recall1, recall4, hit4 = [], [], []
    latency_ms = []
    cases = []
    for item in dataset:
        _query_cache.clear()  # equalize cache state and measure live embedding/retrieval latency
        started = time.perf_counter()
        result = prepare_rag_pipeline(
            question=item["question"],
            tenant_id=tenant_id,
            source_filter=SOURCE,
            use_rerank=False,
            top_k=TOP_K,
            distance_threshold=DISTANCE_THRESHOLD,
            search_mode="vector",
            chat_history=item["history"],
            enable_query_rewrite=rewrite,
        )
        latency_ms.append((time.perf_counter() - started) * 1000)
        ranked = result["selected_chunks"][:TOP_K]
        retrieved = [
            (chunk.get("source"), int(chunk.get("page", -1)), int(chunk.get("chunk_index", -1)))
            for chunk in ranked
        ]
        gold = {(x["source"], int(x["page"]), int(x["chunk_index"])) for x in item["gold"]}
        ranks = [i for i, chunk_id in enumerate(retrieved, start=1) if chunk_id in gold]
        found_at_1 = int(bool(ranks) and ranks[0] == 1)
        found_at_4 = int(bool(ranks))
        recall1.append(found_at_1 / len(gold))
        recall4.append(len(set(retrieved[:4]) & gold) / len(gold))
        hit4.append(found_at_4)
        reciprocal_ranks.append(1 / ranks[0] if ranks else 0.0)
        cases.append({
            "id": item["id"], "type": item["type"], "original_question": item["question"],
            "effective_query": result["effective_query"], "rewritten": result["rewritten"],
            "gold": sorted(gold), "retrieved": retrieved, "gold_rank": ranks[0] if ranks else None,
            "latency_ms": round(latency_ms[-1], 1),
        })
    n = len(dataset)
    return {
        "n": n,
        "recall_at_1": sum(recall1) / n,
        "recall_at_4": sum(recall4) / n,
        "hit_at_4": sum(hit4) / n,
        "mrr": sum(reciprocal_ranks) / n,
        "mean_latency_ms": sum(latency_ms) / n,
        "rewrites": sum(case["rewritten"] for case in cases),
        "failures": [case for case in cases if case["gold_rank"] is None],
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenant", default=DEFAULT_TENANT)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    if len(dataset) != 20:
        raise ValueError(f"Expected exactly 20 evaluation questions, found {len(dataset)}")
    verify_gold_chunks(args.tenant, dataset)
    try:
        output = {
            "tenant": args.tenant,
            "collection": COLLECTION_NAME,
            "source": SOURCE,
            "retrieval": {"mode": "vector", "distance_threshold": DISTANCE_THRESHOLD, "reranking": False, "top_k": TOP_K},
            "on": evaluate(args.tenant, dataset, True),
            "off": evaluate(args.tenant, dataset, False),
        }
    finally:
        close_weaviate_client()
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
