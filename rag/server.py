"""Local HTTP API of the RAG sidecar. Bound to 127.0.0.1 by rag_engine.py.

The routes behind peer queries (`/centroids`, `/search_clusters`, and
`/retrieve` with proofs) answer for one version of the Merkle root and say
which.

The `/agent/*` routes are the language-model steps of the node's agent loop
(plan, reflect, answer); see rag/agent.py.
"""

import sys
import time
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from . import agent
from .merkle import centroid_bytes


class RetrieveRequest(BaseModel):
    query: str
    top_k: int = 5
    with_proofs: bool = False


class GenerateRequest(BaseModel):
    query: str
    chunks: List[dict]


class Document(BaseModel):
    id: str
    text: str


class IngestRequest(BaseModel):
    path: Optional[str] = None
    documents: Optional[List[Document]] = None


class EmbedRequest(BaseModel):
    texts: List[str]


class RerankRequest(BaseModel):
    query: str
    texts: List[str]


class CentroidsRequest(BaseModel):
    query: str
    n: int = Field(default=3, ge=0)


class SearchClustersRequest(BaseModel):
    query: str
    root_version: int
    clusters: List[int]
    per_cluster: int = Field(default=3, ge=0)


# The agent's prompts state the question twice, and a small model's context is
# soon full. The node refuses longer questions with the same limit.
MAX_QUESTION_CHARS = 2_000


class AgentPassage(BaseModel):
    """One numbered passage shown to the agent's model; `label` says where it came from."""
    # An unknown field means the node and this sidecar disagree on a name;
    # refusing it (422) shows the mismatch instead of silently using defaults.
    model_config = ConfigDict(extra="forbid")
    n: int = Field(ge=1, le=10_000)
    label: str = Field(default="", max_length=64)
    text: str


class AgentStepRequest(BaseModel):
    """Fields every `/agent/*` request carries.

    `model` None (or "") means the sidecar's own generator model.
    `timeout_secs` bounds the route's whole handling, model calls included.
    Unknown fields are refused, as in `AgentPassage`.
    """
    model_config = ConfigDict(extra="forbid")
    model: Optional[str] = Field(default=None, max_length=200)
    max_tokens: int = Field(default=256, ge=16, le=8192)
    timeout_secs: float = Field(default=120.0, gt=0, le=3600)


class AgentPlanRequest(AgentStepRequest):
    """Body of `POST /agent/plan`."""
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    max_queries: int = Field(default=3, ge=0, le=10)
    max_query_chars: int = Field(default=300, ge=20, le=10_000)


class AgentReflectRequest(AgentStepRequest):
    """Body of `POST /agent/reflect`."""
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    passages: List[AgentPassage] = Field(max_length=200)
    searched: List[str] = Field(default_factory=list, max_length=1000)
    max_queries: int = Field(default=2, ge=0, le=10)
    max_query_chars: int = Field(default=300, ge=20, le=10_000)
    passage_chars: int = Field(default=1000, ge=100, le=100_000)
    context_chars: int = Field(default=6000, ge=100, le=1_000_000)


class AgentAnswerRequest(AgentStepRequest):
    """Body of `POST /agent/answer`."""
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    passages: List[AgentPassage] = Field(max_length=200)
    passage_chars: int = Field(default=1000, ge=100, le=100_000)
    context_chars: int = Field(default=6000, ge=100, le=1_000_000)
    max_tokens: int = Field(default=384, ge=16, le=8192)
    # 2 allows the schema-free second try when the JSON answer is unusable.
    max_attempts: int = Field(default=2, ge=1, le=2)


NO_AGENT_LLM = "no agent LLM; start the sidecar with --generator ollama"


def create_app(store, generator, reranker=None, agent_llm=None):
    """Build the sidecar's HTTP app.

    `reranker` is a `rag.reranker.Reranker`, or None if this sidecar has none.
    `agent_llm` is a `rag.agent.OllamaAgentLLM` for the `/agent/*` routes, or
    None if this sidecar has no language model.
    """
    app = FastAPI(title="SLAKSHNA RAG sidecar")

    def embed_query(query):
        return store.embedder.embed_queries([query])[0]

    @app.get("/health")
    def health():
        summary = store.commitment_summary()
        return {
            "ready": True,
            "embedding_model": store.embedder.model_name,
            "dim": store.embedder.dim,
            "num_chunks": store.num_chunks,
            "num_documents": len(store.documents),
            "generator": generator.name,
            "generator_model": generator.model,
            "reranker_model": reranker.model_name if reranker else None,
            "agent_llm": agent_llm.model if agent_llm is not None else None,
            "commitment": {"root": summary["root"], "version": summary["version"]},
        }

    @app.get("/commitment")
    def commitment():
        # Unsigned: the Rust node signs it with its key.
        return store.commitment_summary()

    @app.post("/embed")
    def embed(request: EmbedRequest):
        vectors = store.embedder.embed(request.texts) if request.texts else []
        return {"dim": store.embedder.dim, "vectors": [centroid_bytes(v).hex() for v in vectors]}

    @app.post("/rerank")
    def rerank(request: RerankRequest):
        # Scores only; the node sorts. 409, not 404, so the node can tell
        # "this sidecar was started without a reranker" from a missing route.
        if reranker is None:
            raise HTTPException(status_code=409, detail="no reranker loaded; start with --reranker-model")
        started = time.perf_counter()
        scores = reranker.score(request.query, request.texts)
        return {
            "scores": scores,
            "model": reranker.model_name,
            "rerank_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    @app.post("/retrieve")
    def retrieve(request: RetrieveRequest):
        started = time.perf_counter()
        response = {"embedding_model": store.embedder.model_name}
        if request.with_proofs:
            with store.lock:
                response["root_version"] = store.version
                response.update(store.search(request.query, request.top_k, with_proofs=True))
        else:
            # The version lets the node tag local passages with the root
            # they belong to.
            with store.lock:
                response["root_version"] = store.version
                response["chunks"] = store.search(request.query, request.top_k)
        response["retrieve_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return response

    @app.get("/clusters")
    def clusters():
        # The whole centroid directory, for peers' directory mode.
        with store.lock:
            return {"root_version": store.version, "clusters": store.all_clusters()}

    @app.post("/centroids")
    def centroids(request: CentroidsRequest):
        q = embed_query(request.query)
        with store.lock:
            return {"root_version": store.version, "centroids": store.nearest_centroids(q, request.n)}

    @app.post("/search_clusters")
    def search_clusters(request: SearchClustersRequest):
        q = embed_query(request.query)
        with store.lock:
            if request.root_version != store.version:
                # The asker chose clusters from an older (or unknown) root;
                # cluster ids may mean something else now.
                raise HTTPException(status_code=409, detail={
                    "error": "stale_root",
                    "root": store.commitment_summary(),
                })
            try:
                result = store.search_clusters(q, request.clusters, request.per_cluster)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            return {"root_version": store.version, **result}

    @app.post("/generate")
    def generate(request: GenerateRequest):
        started = time.perf_counter()
        try:
            answer = generator.generate(request.query, request.chunks)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"generator failed: {e}")
        return {
            "answer": answer,
            "model": generator.model,
            "generate_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    def run_agent_step(route, step, **arguments):
        """Run one agent step; turn a missing model into 409 and a failed call into 502.

        The 502 detail and the log line name only the error type: the error's
        own text could quote the question or the passages.
        """
        # 409, not 404, so the node can tell "no model here" from a missing route.
        if agent_llm is None:
            raise HTTPException(status_code=409, detail=NO_AGENT_LLM)
        try:
            return step(agent_llm, **arguments)
        except Exception as e:  # noqa: BLE001 - any failure becomes the same safe reply
            kind = type(e).__name__
            print(f"sidecar: {route} failed: {kind}", file=sys.stderr)
            raise HTTPException(status_code=502, detail=f"agent LLM call failed ({kind})")

    def passage_dicts(passages):
        return [passage.model_dump() for passage in passages]

    @app.post("/agent/plan")
    def agent_plan(request: AgentPlanRequest):
        return run_agent_step(
            "/agent/plan", agent.plan, question=request.question, max_queries=request.max_queries,
            max_query_chars=request.max_query_chars, max_tokens=request.max_tokens,
            timeout_secs=request.timeout_secs, model=request.model)

    @app.post("/agent/reflect")
    def agent_reflect(request: AgentReflectRequest):
        return run_agent_step(
            "/agent/reflect", agent.reflect, question=request.question,
            passages=passage_dicts(request.passages), searched=request.searched,
            max_queries=request.max_queries, max_query_chars=request.max_query_chars,
            passage_chars=request.passage_chars, context_chars=request.context_chars,
            max_tokens=request.max_tokens, timeout_secs=request.timeout_secs, model=request.model)

    @app.post("/agent/answer")
    def agent_answer(request: AgentAnswerRequest):
        return run_agent_step(
            "/agent/answer", agent.answer, question=request.question,
            passages=passage_dicts(request.passages), passage_chars=request.passage_chars,
            context_chars=request.context_chars, max_tokens=request.max_tokens,
            timeout_secs=request.timeout_secs, model=request.model,
            max_attempts=request.max_attempts)

    @app.post("/ingest")
    def ingest(request: IngestRequest):
        if (request.path is None) == (request.documents is None):
            raise HTTPException(status_code=400, detail="give exactly one of 'path' or 'documents'")
        try:
            if request.path is not None:
                added = store.add_path(request.path)
            else:
                added = store.add_documents((doc.id, doc.text) for doc in request.documents)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        # A new root_version tells the node to sign its root again.
        with store.lock:
            return {"added_chunks": added, "num_chunks": store.num_chunks, "root_version": store.version}

    return app
