import uuid
import weaviate
from weaviate.classes.config import Configure, Property, DataType
from weaviate.classes.query import Filter, MetadataQuery
from weaviate.classes.tenants import Tenant
from app.config import (
    COLLECTION_NAME,
    WEAVIATE_MODE,
    WEAVIATE_URL,
    WEAVIATE_API_KEY,
    DISTANCE_THRESHOLD,
    SEARCH_MODE,
    HYBRID_ALPHA,
    HYBRID_SCORE_THRESHOLD,
)


def connect_weaviate():
    if WEAVIATE_MODE == "cloud":
        if not WEAVIATE_URL or not WEAVIATE_API_KEY:
            raise RuntimeError("Set Weaviate credentials in .env")
        import weaviate.classes as wvc
        return weaviate.connect_to_weaviate_cloud(
            cluster_url=WEAVIATE_URL,
            auth_credentials=weaviate.auth.AuthApiKey(WEAVIATE_API_KEY),
            skip_init_checks=True,
            additional_config=wvc.init.AdditionalConfig(
                timeout=wvc.init.Timeout(init=30, query=60, insert=60)
            ),
        )
    return weaviate.connect_to_local()


_weaviate_client: weaviate.WeaviateClient | None = None


def get_weaviate_client() -> weaviate.WeaviateClient:
    """Returns a process-wide reusable Weaviate client, reconnecting if disconnected."""
    global _weaviate_client
    if _weaviate_client is not None:
        try:
            if _weaviate_client.is_connected():
                return _weaviate_client
        except Exception:
            pass
    _weaviate_client = connect_weaviate()
    return _weaviate_client


def close_weaviate_client() -> None:
    """Closes the reusable Weaviate client on application shutdown."""
    global _weaviate_client
    if _weaviate_client is not None:
        try:
            _weaviate_client.close()
            print("[Weaviate] Successfully closed reusable client connection.")
        except Exception as err:
            print(f"[Weaviate] Error closing client: {err}")
        finally:
            _weaviate_client = None



def ensure_collection(client):
    if not client.collections.exists(COLLECTION_NAME):
        client.collections.create(
            name=COLLECTION_NAME,
            multi_tenancy_config=Configure.multi_tenancy(enabled=True),
            vector_config=Configure.Vectors.text2vec_google_gemini(
                source_properties=["content"],
                model="gemini-embedding-001",
                dimensions=3072,
            ),
            properties=[
                Property(name="content", data_type=DataType.TEXT),
                Property(name="source", data_type=DataType.TEXT),
                Property(name="page", data_type=DataType.INT),
                Property(name="chunk_index", data_type=DataType.INT),
                Property(name="doc_id", data_type=DataType.TEXT),
            ],
        )
    collection = client.collections.get(COLLECTION_NAME)
    # Ensure all required schema properties exist
    try:
        existing_props = {p.name for p in collection.config.get().properties}
        required_props = [
            Property(name="content", data_type=DataType.TEXT),
            Property(name="source", data_type=DataType.TEXT),
            Property(name="page", data_type=DataType.INT),
            Property(name="chunk_index", data_type=DataType.INT),
            Property(name="doc_id", data_type=DataType.TEXT),
        ]
        for prop in required_props:
            if prop.name not in existing_props:
                try:
                    collection.config.add_property(prop)
                    print(f"[Weaviate] Added missing property '{prop.name}' to schema.")
                except Exception as pe:
                    print(f"[Weaviate] Error adding property '{prop.name}': {pe}")
    except Exception as e:
        print(f"[Weaviate] Error checking schema properties: {e}")
    return collection


def get_weaviate_tenants() -> list[str]:
    """Retrieves all active tenant shards directly from Weaviate DB without any hardcoded fallbacks."""
    try:
        client = get_weaviate_client()
        if not client.collections.exists(COLLECTION_NAME):
            return []
        col = client.collections.get(COLLECTION_NAME)
        tenants = list(col.tenants.get().keys())
        return tenants
    except Exception as e:
        print(f"[Weaviate] Error fetching tenants: {e}")
        return []


def create_weaviate_tenant(tenant_id: str | None = None) -> str:
    """Creates a new tenant shard in Weaviate using a UUIDv4 (matching weaviate_connection.py)."""
    target = tenant_id.strip() if tenant_id and tenant_id.strip() else str(uuid.uuid4())
    client = get_weaviate_client()
    collection = ensure_collection(client)
    existing = list(collection.tenants.get().keys())
    if target not in existing:
        collection.tenants.create([Tenant(name=target)])
        print(f"[Weaviate] Dynamically provisioned dedicated UUID tenant shard: '{target}'")
    return target


def ensure_tenant(collection, tenant_id: str) -> str:
    """Verifies or dynamically creates the tenant shard in Weaviate."""
    if not tenant_id or not tenant_id.strip():
        raise ValueError("A valid tenant_id is strictly required. No default or fallback allowed.")
    target = tenant_id.strip()
    existing = list(collection.tenants.get().keys())
    if target not in existing:
        collection.tenants.create([Tenant(name=target)])
        print(f"[Weaviate] Dynamically provisioned new tenant shard: '{target}'")
    return target


def ingest_chunks(
    chunks: list[dict],
    source: str,
    vectors: list[list[float]],
    tenant_id: str,
    doc_id: str = "",
    replace_existing_source: bool = True,
) -> int:
    """Inserts chunk vectors strictly into the dynamically authorized tenant's shard."""
    if len(chunks) != len(vectors):
        raise ValueError("Each chunk must have exactly one vector")

    client = get_weaviate_client()
    collection = ensure_collection(client)
    active_tenant = ensure_tenant(collection, tenant_id)

    tenant_collection = collection.with_tenant(active_tenant)

    if doc_id:
        try:
            tenant_collection.data.delete_many(where=Filter.by_property("doc_id").equal(doc_id))
        except Exception:
            pass
    if replace_existing_source:
        tenant_collection.data.delete_many(where=Filter.by_property("source").equal(source))

    for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
        object_id = uuid.uuid5(uuid.NAMESPACE_URL, f"{active_tenant}:{doc_id or source}:{index}")
        tenant_collection.data.insert(
            uuid=object_id,
            properties={
                "content": chunk["content"],
                "source": source,
                "page": chunk["page"],
                "chunk_index": index,
                "doc_id": doc_id,
            },
            vector=vector,
        )
    return len(chunks)


def delete_tenant_document_by_id(doc_id: str, tenant_id: str) -> int:
    """Deletes all chunks belonging to doc_id inside the tenant's isolated shard."""
    client = get_weaviate_client()
    if not client.collections.exists(COLLECTION_NAME):
        return 0
    collection = client.collections.get(COLLECTION_NAME)
    target_tenant = ensure_tenant(collection, tenant_id)
    tenant_collection = collection.with_tenant(target_tenant)
    try:
        res = tenant_collection.data.delete_many(where=Filter.by_property("doc_id").equal(doc_id))
        return res.successful if hasattr(res, "successful") else 1
    except Exception as exc:
        print(f"[Weaviate] Delete error for doc_id {doc_id}: {exc}")
        return 0


def delete_tenant_document(source_name: str, tenant_id: str) -> int:
    """Deletes all chunks belonging to source_name inside tenant_id's shard."""
    client = get_weaviate_client()
    if not client.collections.exists(COLLECTION_NAME):
        return 0
    collection = client.collections.get(COLLECTION_NAME)
    target_tenant = ensure_tenant(collection, tenant_id)
    tenant_collection = collection.with_tenant(target_tenant)
    res = tenant_collection.data.delete_many(where=Filter.by_property("source").equal(source_name))
    return res.successful if hasattr(res, "successful") else 1


def get_tenant_documents_summary(tenant_id: str) -> list[dict]:
    """Returns unique document sources and their chunk count in tenant_id's shard."""
    client = get_weaviate_client()
    if not client.collections.exists(COLLECTION_NAME):
        return []
    collection = client.collections.get(COLLECTION_NAME)
    target_tenant = ensure_tenant(collection, tenant_id)
    tenant_collection = collection.with_tenant(target_tenant)

    counts = {}
    for obj in tenant_collection.iterator(return_properties=["source"]):
        src = obj.properties.get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1

    return [
        {"source": src, "chunk_count": count, "tenant": target_tenant}
        for src, count in counts.items()
    ]


def search_chunks(
    query_vector: list[float],
    tenant_id: str,
    source_filter: str | None = None,
    limit: int = 4,
    distance_threshold: float = DISTANCE_THRESHOLD,
    query_text: str | None = None,
    search_mode: str = SEARCH_MODE,
    alpha: float = HYBRID_ALPHA,
    hybrid_score_threshold: float = HYBRID_SCORE_THRESHOLD,
    doc_ids: list[str] | None = None,
) -> list[dict]:
    """Searches tenant chunks using either vector-only (near_vector) or native Weaviate hybrid (BM25 + vector)."""
    mode = (search_mode or "vector").strip().lower()
    if mode not in ("vector", "hybrid"):
        raise ValueError(f"Unsupported search_mode '{search_mode}'. Expected 'vector' or 'hybrid'.")

    if doc_ids is not None and not doc_ids:
        return []

    use_hybrid = mode == "hybrid" and bool(query_text and query_text.strip())

    filter_clauses = []
    if source_filter and source_filter != "all":
        filter_clauses.append(Filter.by_property("source").equal(source_filter))
    if doc_ids is not None:
        filter_clauses.append(Filter.any_of([
            Filter.by_property("doc_id").equal(doc_id) for doc_id in doc_ids
        ]))
    if len(filter_clauses) == 1:
        filters = filter_clauses[0]
    elif filter_clauses:
        filters = Filter.all_of(filter_clauses)
    else:
        filters = None
    allowed_doc_ids = set(doc_ids) if doc_ids is not None else None

    response = None
    last_exc = None
    for attempt in range(3):
        try:
            client = get_weaviate_client()
            if not client.collections.exists(COLLECTION_NAME):
                raise ValueError("No ingested collection found. Please ingest documents first.")

            collection = client.collections.get(COLLECTION_NAME)
            target_tenant = ensure_tenant(collection, tenant_id)
            tenant_collection = collection.with_tenant(target_tenant)

            if use_hybrid:
                response = tenant_collection.query.hybrid(
                    query=query_text.strip(),
                    vector=query_vector,
                    alpha=alpha,
                    query_properties=["content"],
                    max_vector_distance=distance_threshold,
                    filters=filters,
                    limit=limit,
                    return_metadata=MetadataQuery(score=True, explain_score=True, distance=True),
                )
            else:
                response = tenant_collection.query.near_vector(
                    near_vector=query_vector,
                    filters=filters,
                    limit=limit,
                    return_metadata=MetadataQuery(distance=True, certainty=True),
                )
            break
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                import time
                time.sleep(1.5 * (attempt + 1))
                close_weaviate_client()
                continue
            raise last_exc

    filtered_chunks = []
    for obj in response.objects:
        if allowed_doc_ids is not None and obj.properties.get("doc_id", "") not in allowed_doc_ids:
            continue
        dist = getattr(obj.metadata, "distance", None)
        score = getattr(obj.metadata, "score", None)
        explain_score = getattr(obj.metadata, "explain_score", None)

        if use_hybrid:
            # Hybrid fusion scores are similarity-based (higher is better); never apply cosine distance cutoff to score.
            if hybrid_score_threshold > 0.0 and score is not None and score < hybrid_score_threshold:
                continue
        else:
            # Vector-only cut off: Reject chunks with cosine distance greater than threshold
            if dist is not None and dist > distance_threshold:
                continue

        filtered_chunks.append({
            "source": obj.properties.get("source", "unknown"),
            "page": obj.properties.get("page", 1),
            "chunk_index": obj.properties.get("chunk_index", 0),
            "content": obj.properties.get("content", ""),
            "doc_id": obj.properties.get("doc_id", ""),
            "tenant": target_tenant,
            "distance": dist,
            "certainty": getattr(obj.metadata, "certainty", None),
            "score": score,
            "explain_score": explain_score,
        })

    return filtered_chunks
