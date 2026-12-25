//! Client for, and launcher of, the local Python RAG sidecar.

use super::merkle::{ decode_f32le, ClusterEntry, Commitment };
use super::protocol::ProvenChunk;
use super::Chunk;
use crate::config::{ NodeConfig, RagConfig };
use crate::history::BoxError;
use serde::{ de::DeserializeOwned, Deserialize, Serialize };
use std::time::Duration;
use tracing::info;

/// How long to wait for a freshly started sidecar to load its embedding model.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(180);
const RETRIEVE_TIMEOUT: Duration = Duration::from_secs(30);
/// Generation runs a language model on CPU and can take most of a minute.
const GENERATE_TIMEOUT: Duration = Duration::from_secs(600);
const INGEST_TIMEOUT: Duration = Duration::from_secs(1800);
/// Reranking runs a cross-encoder over a few dozen chunks on CPU.
const RERANK_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Deserialize)]
pub struct RetrieveResponse {
    pub chunks: Vec<Chunk>,
    /// The index version the chunks were read from (older sidecars do not
    /// send it).
    #[serde(default)]
    pub root_version: Option<u64>,
}

#[derive(Debug, Deserialize)]
pub struct GenerateResponse {
    pub answer: String,
}

/// Round 1 of a peer query: this node's clusters nearest to a query.
#[derive(Debug, Deserialize)]
pub struct CentroidsResponse {
    pub root_version: u64,
    pub centroids: Vec<ClusterEntry>,
}

/// Chunks with proofs, plus the entries of the clusters they belong to.
#[derive(Debug, Deserialize)]
pub struct ProvenChunks {
    pub root_version: u64,
    pub clusters: Vec<ClusterEntry>,
    pub chunks: Vec<ProvenChunk>,
}

/// A node's whole centroid directory (`GET /clusters`).
#[derive(Debug, Deserialize)]
pub struct ClustersResponse {
    pub root_version: u64,
    pub clusters: Vec<ClusterEntry>,
}

/// Result of `/search_clusters`. Cluster ids only mean something under one
/// root, so the sidecar refuses a request made for another version.
#[derive(Debug)]
pub enum ClusterSearch {
    Found(ProvenChunks),
    /// The asker's version is not current; this is the commitment that is.
    StaleRoot(Commitment),
}

/// One passage as an agent step sees it: its number in the pool, the label
/// the node gave its holder ("local", "peer-1", …), and its text.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AgentPassage {
    pub n: usize,
    pub label: String,
    pub text: String,
}

/// Body of `POST /agent/plan`: split the question into search queries.
#[derive(Debug, Clone, Serialize)]
pub struct PlanRequest {
    pub question: String,
    pub max_queries: usize,
    pub max_query_chars: usize,
    /// Ollama model; none = the sidecar's generator model.
    pub model: Option<String>,
    pub max_tokens: u32,
    /// The sidecar's whole handling of the request must fit in this.
    pub timeout_secs: f64,
}

/// Body of `POST /agent/reflect`: is the evidence enough, and if not, what next?
#[derive(Debug, Clone, Serialize)]
pub struct ReflectRequest {
    pub question: String,
    pub passages: Vec<AgentPassage>,
    /// Queries already searched in this run.
    pub searched: Vec<String>,
    pub max_queries: usize,
    pub max_query_chars: usize,
    pub passage_chars: usize,
    pub context_chars: usize,
    pub model: Option<String>,
    pub max_tokens: u32,
    pub timeout_secs: f64,
}

/// Body of `POST /agent/answer`: write the answer, citing passage numbers.
#[derive(Debug, Clone, Serialize)]
pub struct AnswerRequest {
    pub question: String,
    pub passages: Vec<AgentPassage>,
    pub passage_chars: usize,
    pub context_chars: usize,
    pub model: Option<String>,
    pub max_tokens: u32,
    pub timeout_secs: f64,
    /// 1 or 2: whether the sidecar may make the schema-free second try when
    /// the JSON answer is unusable. Every try is a model call, so the node
    /// sends 1 when its call budget has only one left.
    pub max_attempts: u32,
}

/// Fields every agent-step reply carries that the node reads. When `ok` is
/// false the step's content fields must not be read; `error` and `raw` say
/// what went wrong. Other fields (`llm_ms`, `model`, anything new) are ignored.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct StepCommon {
    pub ok: bool,
    #[serde(default)]
    pub error: Option<String>,
    /// The model's reply, cut to 2,000 characters.
    #[serde(default)]
    pub raw: String,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    /// The model read far fewer tokens than it was sent, so Ollama probably
    /// cut the prompt to fit the model's context.
    #[serde(default)]
    pub prompt_cut: bool,
}

/// Reply of `POST /agent/plan`. An older sidecar sent a `reasoning` field
/// and no `type`; `reasoning` is ignored like any other unknown field.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct PlanReply {
    #[serde(flatten)]
    pub common: StepCommon,
    /// What kind of question the model thinks it is: "bridge" (one fact
    /// leads to the next), "comparison" or "other". None when not sent.
    #[serde(default, rename = "type")]
    pub plan_type: Option<String>,
    #[serde(default)]
    pub sub_queries: Vec<String>,
}

/// Reply of `POST /agent/reflect`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ReflectReply {
    #[serde(flatten)]
    pub common: StepCommon,
    /// A short answer to what the passages settle so far, written before
    /// the decision. None when not sent (an older sidecar).
    #[serde(default)]
    pub found: Option<String>,
    #[serde(default)]
    pub sufficient: bool,
    #[serde(default)]
    pub next_queries: Vec<String>,
    #[serde(default)]
    pub missing: String,
    /// Passage numbers actually placed in the prompt.
    #[serde(default)]
    pub shown: Vec<usize>,
}

/// Reply of `POST /agent/answer`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AnswerReply {
    #[serde(flatten)]
    pub common: StepCommon,
    #[serde(default)]
    pub answer: String,
    /// Passage numbers the answer says it used; the node checks each one.
    #[serde(default)]
    pub citations: Vec<i64>,
    #[serde(default)]
    pub explanation: String,
    /// Passage numbers actually placed in the prompt.
    #[serde(default)]
    pub shown: Vec<usize>,
    /// "structured", or "free_text" when the JSON answer was unusable and a
    /// second, schema-free try was used.
    #[serde(default)]
    pub mode: String,
    /// Calls to the language model this step made (1 or 2).
    #[serde(default)]
    pub attempts: u32,
}

/// An agent step that got no usable reply: the sidecar was unreachable,
/// timed out, answered with an HTTP error, or sent unreadable JSON.
///
/// `route` and `status` are safe to log. `detail` may hold the sidecar's own
/// error text, so it belongs only in the trace returned to the asker.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentStepError {
    pub route: &'static str,
    /// The HTTP status, if a reply arrived.
    pub status: Option<u16>,
    pub detail: String,
}

impl std::fmt::Display for AgentStepError {
    /// Route and status only, never `detail`, so printing it cannot leak text.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.status {
            Some(status) => write!(f, "RAG sidecar {} returned HTTP {}", self.route, status),
            None => write!(f, "RAG sidecar {} gave no reply", self.route),
        }
    }
}

impl std::error::Error for AgentStepError {}

/// Keep at most `max_chars` characters (not bytes) of `text`.
pub fn cut_chars(text: String, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((end, _)) => text[..end].to_string(),
        None => text,
    }
}

/// Decode a sidecar reply, turning an HTTP error status into an error.
async fn read_json<R: DeserializeOwned>(path: &str, response: reqwest::Response) -> Result<R, BoxError> {
    let status = response.status();
    if !status.is_success() {
        let detail = response.text().await.unwrap_or_default();
        return Err(format!("RAG sidecar {} returned {}: {}", path, status, detail).into());
    }
    Ok(response.json::<R>().await?)
}

#[derive(Clone)]
pub struct SidecarClient {
    base_url: String,
    http: reqwest::Client,
}

impl SidecarClient {
    pub fn new(port: u16) -> Self {
        SidecarClient {
            base_url: format!("http://127.0.0.1:{}", port),
            http: reqwest::Client::new(),
        }
    }

    async fn send<B: Serialize>(
        &self,
        path: &str,
        body: &B,
        timeout: Duration,
    ) -> Result<reqwest::Response, BoxError> {
        let response = self
            .http
            .post(format!("{}{}", self.base_url, path))
            .json(body)
            .timeout(timeout)
            .send()
            .await
            .map_err(|e| format!("RAG sidecar unreachable at {}: {}", self.base_url, e))?;
        Ok(response)
    }

    async fn post<B: Serialize, R: DeserializeOwned>(
        &self,
        path: &str,
        body: &B,
        timeout: Duration,
    ) -> Result<R, BoxError> {
        let response = self.send(path, body, timeout).await?;
        read_json(path, response).await
    }

    pub async fn health(&self) -> Result<serde_json::Value, BoxError> {
        let response = self
            .http
            .get(format!("{}/health", self.base_url))
            .timeout(Duration::from_secs(5))
            .send()
            .await?
            .error_for_status()?;
        Ok(response.json().await?)
    }

    pub async fn retrieve(&self, query: &str, top_k: usize) -> Result<RetrieveResponse, BoxError> {
        self.post(
            "/retrieve",
            &serde_json::json!({ "query": query, "top_k": top_k }),
            RETRIEVE_TIMEOUT,
        ).await
    }

    pub async fn generate(&self, query: &str, chunks: &[Chunk]) -> Result<GenerateResponse, BoxError> {
        self.post(
            "/generate",
            &serde_json::json!({ "query": query, "chunks": chunks }),
            GENERATE_TIMEOUT,
        ).await
    }

    /// Embed texts with this node's model: unit vectors, one per text.
    pub async fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, BoxError> {
        #[derive(Deserialize)]
        struct Embedded {
            dim: u32,
            vectors: Vec<String>,
        }
        let embedded: Embedded = self.post(
            "/embed",
            &serde_json::json!({ "texts": texts }),
            RETRIEVE_TIMEOUT,
        ).await?;
        embedded.vectors
            .iter()
            .map(|v| decode_f32le(v, embedded.dim))
            .collect()
    }

    /// Cross-encoder relevance scores for `texts` against `query`, one per
    /// text, in the same order; higher is more relevant.
    pub async fn rerank(&self, query: &str, texts: &[&str]) -> Result<Vec<f64>, BoxError> {
        #[derive(Deserialize)]
        struct Reranked {
            scores: Vec<f64>,
        }
        let reranked: Reranked = self.post(
            "/rerank",
            &serde_json::json!({ "query": query, "texts": texts }),
            RERANK_TIMEOUT,
        ).await?;
        if reranked.scores.len() != texts.len() {
            return Err(format!(
                "sidecar returned {} rerank scores for {} texts",
                reranked.scores.len(),
                texts.len()
            ).into());
        }
        Ok(reranked.scores)
    }

    /// This node's unsigned Merkle commitment; the node signs it.
    pub async fn commitment(&self) -> Result<Commitment, BoxError> {
        let response = self
            .http
            .get(format!("{}/commitment", self.base_url))
            .timeout(RETRIEVE_TIMEOUT)
            .send()
            .await
            .map_err(|e| format!("RAG sidecar unreachable at {}: {}", self.base_url, e))?;
        read_json("/commitment", response).await
    }

    /// Every cluster entry of the current root, for peers' directory mode.
    pub async fn clusters(&self) -> Result<ClustersResponse, BoxError> {
        let response = self
            .http
            .get(format!("{}/clusters", self.base_url))
            .timeout(RETRIEVE_TIMEOUT)
            .send()
            .await
            .map_err(|e| format!("RAG sidecar unreachable at {}: {}", self.base_url, e))?;
        read_json("/clusters", response).await
    }

    pub async fn centroids(&self, query: &str, n: usize) -> Result<CentroidsResponse, BoxError> {
        self.post(
            "/centroids",
            &serde_json::json!({ "query": query, "n": n }),
            RETRIEVE_TIMEOUT,
        ).await
    }

    pub async fn search_clusters(
        &self,
        query: &str,
        root_version: u64,
        clusters: &[u32],
        per_cluster: usize,
    ) -> Result<ClusterSearch, BoxError> {
        let body = serde_json::json!({
            "query": query,
            "root_version": root_version,
            "clusters": clusters,
            "per_cluster": per_cluster,
        });
        let response = self.send("/search_clusters", &body, RETRIEVE_TIMEOUT).await?;
        if response.status() == reqwest::StatusCode::CONFLICT {
            #[derive(Deserialize)]
            struct Stale {
                root: Commitment,
            }
            #[derive(Deserialize)]
            struct Conflict {
                detail: Stale,
            }
            let conflict: Conflict = response.json().await?;
            return Ok(ClusterSearch::StaleRoot(conflict.detail.root));
        }
        Ok(ClusterSearch::Found(read_json("/search_clusters", response).await?))
    }

    pub async fn retrieve_with_proofs(&self, query: &str, top_k: usize) -> Result<ProvenChunks, BoxError> {
        self.post(
            "/retrieve",
            &serde_json::json!({ "query": query, "top_k": top_k, "with_proofs": true }),
            RETRIEVE_TIMEOUT,
        ).await
    }

    /// Forward an ingest request body (`{path}` or `{documents}`) unchanged.
    pub async fn ingest(&self, body: &serde_json::Value) -> Result<serde_json::Value, BoxError> {
        self.post("/ingest", body, INGEST_TIMEOUT).await
    }

    /// The agent's plan step: search queries for a question.
    pub async fn agent_plan(&self, request: &PlanRequest) -> Result<PlanReply, AgentStepError> {
        self.agent_step("/agent/plan", request, request.timeout_secs).await
    }

    /// The agent's reflect step: whether the passages answer the question,
    /// and which queries to search next if not.
    pub async fn agent_reflect(&self, request: &ReflectRequest) -> Result<ReflectReply, AgentStepError> {
        self.agent_step("/agent/reflect", request, request.timeout_secs).await
    }

    /// The agent's answer step: an answer citing numbered passages.
    pub async fn agent_answer(&self, request: &AnswerRequest) -> Result<AnswerReply, AgentStepError> {
        self.agent_step("/agent/answer", request, request.timeout_secs).await
    }

    /// Send one agent step. The HTTP timeout is the step's own `timeout_secs`
    /// plus 5 s, so the sidecar gets the chance to report its own timeout.
    async fn agent_step<B: Serialize, R: DeserializeOwned>(
        &self,
        route: &'static str,
        body: &B,
        timeout_secs: f64,
    ) -> Result<R, AgentStepError> {
        let fail = |status: Option<u16>, detail: String| AgentStepError {
            route,
            status,
            detail: cut_chars(detail, 2000),
        };
        let seconds = if timeout_secs.is_finite() { timeout_secs.clamp(0.0, 86_400.0) } else { 0.0 };
        let response = self
            .http
            .post(format!("{}{}", self.base_url, route))
            .json(body)
            .timeout(Duration::from_secs_f64(seconds + 5.0))
            .send()
            .await
            .map_err(|e| {
                let detail = if e.is_timeout() { "timed out".to_string() } else { format!("unreachable: {}", e) };
                fail(None, detail)
            })?;
        let status = response.status();
        if !status.is_success() {
            let detail = response.text().await.unwrap_or_default();
            return Err(fail(Some(status.as_u16()), detail));
        }
        // Read the body under the same timeout as the request.
        response
            .json::<R>()
            .await
            .map_err(|e| fail(Some(status.as_u16()), format!("unreadable reply: {}", e)))
    }
}

/// Launch `rag_engine.py serve` for this node and wait until it answers.
///
/// The returned child must be kept alive for as long as the node runs. The
/// sidecar is also told to exit when this process does, so a node that is
/// killed outright does not leave one behind holding the port.
pub async fn spawn_sidecar(
    rag: &RagConfig,
    node: &NodeConfig,
    client: &SidecarClient,
) -> Result<tokio::process::Child, BoxError> {
    if client.health().await.is_ok() {
        return Err(format!(
            "port {} already answers as a RAG sidecar; stop it, or set [rag] spawn_sidecar = false to use it",
            rag.sidecar_port
        ).into());
    }

    info!("📚 Starting RAG sidecar on 127.0.0.1:{} ({})", rag.sidecar_port, rag.python);

    let mut child = tokio::process::Command::new(&rag.python)
        .arg("rag_engine.py")
        .arg("serve")
        .args(["--data-dir", &node.data_dir])
        .args(["--port", &rag.sidecar_port.to_string()])
        .args(["--embedding-model", &rag.embedding_model])
        .args(["--n-clusters", &rag.n_clusters.to_string()])
        .args(["--generator", &rag.generator])
        .args(["--generator-model", &rag.generator_model])
        .args(["--generator-url", &rag.generator_url])
        .args(["--reranker-model", rag.reranker_model.trim()])
        .arg("--exit-with-parent")
        .current_dir(".")
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("Failed to start RAG sidecar with '{}': {}", rag.python, e))?;

    let deadline = tokio::time::Instant::now() + STARTUP_TIMEOUT;
    loop {
        if client.health().await.is_ok() {
            return Ok(child);
        }
        if let Some(status) = child.try_wait()? {
            return Err(format!("RAG sidecar exited during startup ({})", status).into());
        }
        if tokio::time::Instant::now() >= deadline {
            return Err("RAG sidecar did not become ready in time".into());
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_replies_are_read_with_or_without_a_type() {
        let current: PlanReply = serde_json::from_str(
            r#"{"ok": true, "type": "bridge", "sub_queries": ["Halden Bridge architect"], "llm_ms": 3.0}"#,
        ).unwrap();
        assert_eq!(current.plan_type.as_deref(), Some("bridge"));
        assert_eq!(current.sub_queries, vec!["Halden Bridge architect".to_string()]);

        // An older sidecar: `reasoning` and no `type`.
        let older: PlanReply =
            serde_json::from_str(r#"{"ok": true, "sub_queries": ["q"], "reasoning": "two hops"}"#).unwrap();
        assert_eq!(older.plan_type, None);
        assert_eq!(older.sub_queries, vec!["q".to_string()]);

        // Both at once, and a null type.
        let both: PlanReply = serde_json::from_str(
            r#"{"ok": true, "type": "comparison", "reasoning": "two items", "sub_queries": []}"#,
        ).unwrap();
        assert_eq!(both.plan_type.as_deref(), Some("comparison"));
        let null: PlanReply = serde_json::from_str(r#"{"ok": false, "type": null, "sub_queries": []}"#).unwrap();
        assert_eq!(null.plan_type, None);
    }

    #[test]
    fn reflect_replies_are_read_with_or_without_found() {
        let current: ReflectReply = serde_json::from_str(
            r#"{"ok": true, "found": "Mira Okafor designed it", "sufficient": false,
                "next_queries": ["Mira Okafor birth year"], "missing": "her birth year", "shown": [1, 2]}"#,
        ).unwrap();
        assert_eq!(current.found.as_deref(), Some("Mira Okafor designed it"));
        assert!(!current.sufficient);
        assert_eq!(current.shown, vec![1, 2]);

        let older: ReflectReply =
            serde_json::from_str(r#"{"ok": true, "sufficient": true, "next_queries": [], "missing": ""}"#).unwrap();
        assert_eq!(older.found, None);
        assert!(older.sufficient);
    }
}
