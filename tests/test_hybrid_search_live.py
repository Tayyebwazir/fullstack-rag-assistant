"""Opt-in, read-only checks against the existing Weaviate benchmark tenant."""

import os
from math import sqrt

import pytest
from weaviate.classes.query import MetadataQuery

from app.config import COLLECTION_NAME
from app.services.embeddings import embed_query
from app.services.rag_service import prepare_rag_pipeline
from app.services.vector_store import close_weaviate_client, get_weaviate_client
from evaluate_rag_harder import DEFAULT_DATASET_PATH, evaluate_single_configuration, load_eval_dataset


DISTANCE = 0.40
ALPHA = 0.25
NEAR_DOMAIN_QUESTIONS = (
    "Which optimizer does BERT use?",
    "What percentage of tokens does BERT select for masked language modeling during pretraining?",
    "Which activation function does the original BERT use in its feed-forward layers?",
    "How many encoder layers and attention heads does BERT-Large have?",
    "How does GPT-2 tokenize its training corpus?",
    "What is the training compute budget in FLOPs for GPT-3 175B?",
)


@pytest.fixture(scope="module")
def live_tenant():
    tenant_id = os.environ.get("WEAVIATE_LIVE_TEST_TENANT", "").strip()
    if not tenant_id:
        pytest.skip("Set WEAVIATE_LIVE_TEST_TENANT to an existing hybrid benchmark tenant")

    try:
        client = get_weaviate_client()
        collection = client.collections.get(COLLECTION_NAME)
        assert tenant_id in collection.tenants.get_by_names([tenant_id]), "Benchmark tenant must already exist"
        print(f"Weaviate version: {client.get_meta().get('version')}")
        yield tenant_id, collection.with_tenant(tenant_id)
    finally:
        close_weaviate_client()


def cosine_distance(left, right):
    dot = sum(x * y for x, y in zip(left, right, strict=True))
    return 1 - dot / sqrt(sum(x * x for x in left) * sum(y * y for y in right))


def test_live_hybrid_distance_gate(live_tenant):
    _, tenant = live_tenant
    query = "P100"
    far_vector = embed_query("What is the recipe and baking temperature for chocolate chip cookies?")
    lexical = tenant.query.bm25(
        query=query, query_properties=["content"], limit=20, include_vector=True,
    ).objects
    assert lexical, "Benchmark tenant needs indexed P100 chunks"
    vectors = {obj.uuid: next(iter(obj.vector.values())) for obj in lexical}
    distances = {uid: cosine_distance(far_vector, vector) for uid, vector in vectors.items()}
    far_ids = {uid for uid, distance in distances.items() if distance > DISTANCE}
    assert far_ids, "Probe requires a keyword match beyond the distance cutoff"

    def hybrid(vector, alpha, cutoff):
        return tenant.query.hybrid(
            query=query, query_properties=["content"], vector=vector, limit=20,
            alpha=alpha, max_vector_distance=cutoff, include_vector=True,
            return_metadata=MetadataQuery(score=True, explain_score=True),
        ).objects

    ungated = hybrid(far_vector, ALPHA, None)
    gated = hybrid(far_vector, ALPHA, DISTANCE)
    ungated_far_matches = {obj.uuid for obj in ungated} & far_ids
    assert ungated_far_matches, "Ungated hybrid must retrieve a distant keyword match"
    assert not ({obj.uuid for obj in gated} & far_ids)
    for obj in gated:
        assert cosine_distance(far_vector, next(iter(obj.vector.values()))) <= DISTANCE + 1e-6

    near_id, near_vector = next(iter(vectors.items()))
    assert near_id in {obj.uuid for obj in hybrid(near_vector, ALPHA, DISTANCE)}

    bm25_only = hybrid(far_vector, 0.0, None)
    gated_bm25_only = hybrid(far_vector, 0.0, DISTANCE)
    assert {obj.uuid for obj in bm25_only} == {obj.uuid for obj in gated_bm25_only}
    assert {obj.uuid for obj in gated_bm25_only} & far_ids
    print(f"P100 BM25 cosine distances: {min(distances.values()):.4f}–{max(distances.values()):.4f}")
    for label, objects in (
        ("alpha=0.25, cutoff unset", ungated), ("alpha=0.25, cutoff 0.40", gated),
        ("alpha=0.0, cutoff unset", bm25_only), ("alpha=0.0, cutoff 0.40", gated_bm25_only),
    ):
        above = len({obj.uuid for obj in objects} & far_ids)
        print(f"{label}: {len(objects)} returned, {above} distant BM25 matches")


def test_live_hybrid_score_and_out_of_scope(live_tenant):
    tenant_id, _ = live_tenant
    dataset = load_eval_dataset(DEFAULT_DATASET_PATH)
    in_scope = [item for item in dataset if not item["out_of_scope"]]
    original_oos = [item for item in dataset if item["out_of_scope"]]
    near_domain = [
        {"id": 100 + index, "type": "out_of_scope", "question": question, "out_of_scope": True}
        for index, question in enumerate(NEAR_DOMAIN_QUESTIONS, 1)
    ]
    settings = dict(
        tenant_id=tenant_id, search_mode="hybrid", alpha=ALPHA,
        distance_threshold=DISTANCE, use_rerank=False, top_k=4,
    )
    baseline = prepare_rag_pipeline(
        question=NEAR_DOMAIN_QUESTIONS[2], hybrid_score_threshold=0.0, **settings,
    )
    baseline_scores = [chunk["score"] for chunk in baseline["selected_chunks"]]
    assert baseline_scores and all(0.0 <= score <= 1.0 for score in baseline_scores)
    assert baseline_scores == sorted(baseline_scores, reverse=True)
    high_score = prepare_rag_pipeline(
        question=NEAR_DOMAIN_QUESTIONS[2], hybrid_score_threshold=0.90, **settings,
    )
    scores = [chunk["score"] for chunk in high_score["selected_chunks"]]
    assert scores == pytest.approx([score for score in baseline_scores if score >= 0.90])
    assert 0 < len(scores) < len(baseline_scores), "Cutoff should prune chunks but retain a near-domain false positive"
    print(f"BERT activation probe scores: {baseline_scores} (0.00), {scores} (0.90)")

    def evaluate(group, cutoff):
        return evaluate_single_configuration(
            eval_set=group, hybrid_score_threshold=cutoff,
            verbose=False, print_summary=False, **settings,
        )

    print("| Score cutoff | Hit@4 | KW@4 | Original OOS | Near-domain OOS | Overall OOS |")
    for cutoff in (0.0, 0.25, 0.50, 0.75, 0.90, 1.0):
        hits = evaluate(in_scope, cutoff)
        original = evaluate(original_oos, cutoff)["out_of_scope_rejected"]
        near = evaluate(near_domain, cutoff)["out_of_scope_rejected"]
        print(
            f"| {cutoff:.2f} | {hits['hit_at_4']:.1f}% | {hits['keyword_validated_hit_at_4']:.1f}% "
            f"| {original}/{len(original_oos)} | {near}/{len(near_domain)} "
            f"| {original + near}/{len(original_oos) + len(near_domain)} |"
        )
        if cutoff == 0.0:
            assert original == len(original_oos), "Original OOS queries should return no chunks on the benchmark tenant"
            assert near < len(near_domain), "Benchmark should expose near-domain retrieval failures"
