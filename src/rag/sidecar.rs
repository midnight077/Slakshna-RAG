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
/// Embedding re-checks the peers' passages (up to a few dozen, each a few
/// hundred words) on CPU; with a 0.6B model that can take well over a minute.
const EMBED_TIMEOUT: Duration = Duration::from_secs(180);
/// Generation runs a language model on CPU and can take most of a minute.
const GENERATE_TIMEOUT: Duration = Duration::from_secs(600);
const INGEST_TIMEOUT: Duration = Duration::from_secs(1800);
/// Reranking runs a cross-encoder over a few dozen chunks on CPU.
const RERANK_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Deserialize)]
pub struct RetrieveResponse {
    pub chunks: Vec<Chunk>,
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

/// Decode a sidecar reply, turning an HTTP error status into an error.
async fn read_json<R: DeserializeOwned>(path: &str, response: reqwest::Response) -> Result<R, BoxError> {
    let status = response.status();
    if !status.is_success() {
        let detail = response.text().await.unwrap_or_default();
        return Err(format!("RAG sidecar {} returned {}: {}", path, status, detail).into());
    }
    Ok(response.json::<R>().await?)
}

/// A failed request to the sidecar in words: a timeout says so (reqwest's own
/// message for it, "error sending request", reads like a dead sidecar).
fn request_error(base_url: &str, path: &str, timeout: Duration, e: reqwest::Error) -> String {
    if e.is_timeout() {
        format!("RAG sidecar at {} did not answer {} within {:?}", base_url, path, timeout)
    } else {
        format!("RAG sidecar unreachable at {}: {}", base_url, e)
    }
}

/// Body of an `/embed` request. `query: true` makes the sidecar add the
/// embedding model's query instruction; passages are embedded without it.
fn embed_request(texts: &[&str], query: bool) -> serde_json::Value {
    serde_json::json!({ "texts": texts, "query": query })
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
            .map_err(|e| request_error(&self.base_url, path, timeout, e))?;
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

    /// Embed passages with this node's model: unit vectors, one per text.
    pub async fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, BoxError> {
        self.embed_body(&embed_request(texts, false)).await
    }

    /// Embed a question the way the sidecar does for its own searches: with
    /// the model's query instruction, if it has one (e.g. Qwen3-Embedding).
    /// Peers embed questions this way, so their scores match this vector.
    pub async fn embed_query(&self, query: &str) -> Result<Vec<f32>, BoxError> {
        self.embed_body(&embed_request(&[query], true))
            .await?
            .pop()
            .ok_or_else(|| "the sidecar returned no query embedding".into())
    }

    async fn embed_body(&self, body: &serde_json::Value) -> Result<Vec<Vec<f32>>, BoxError> {
        #[derive(Deserialize)]
        struct Embedded {
            dim: u32,
            vectors: Vec<String>,
        }
        let embedded: Embedded = self.post("/embed", body, EMBED_TIMEOUT).await?;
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
            .map_err(|e| request_error(&self.base_url, "/commitment", RETRIEVE_TIMEOUT, e))?;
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
            .map_err(|e| request_error(&self.base_url, "/clusters", RETRIEVE_TIMEOUT, e))?;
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
    use axum::{ routing::post, Json, Router };
    use std::time::Duration;
    use serde_json::{ json, Value };
    use std::sync::{ Arc, Mutex };

    /// A stand-in sidecar on a free local port: `/embed` answers with the
    /// unit vector (0.6, 0.8) for every text and keeps each request body.
    async fn fake_sidecar() -> (SidecarClient, Arc<Mutex<Vec<Value>>>) {
        // reqwest needs the crypto provider that `main` installs at start-up.
        let _ = rustls::crypto::ring::default_provider().install_default();
        let bodies = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&bodies);
        let app = Router::new().route("/embed", post(move |Json(body): Json<Value>| {
            let log = Arc::clone(&log);
            async move {
                let n = body["texts"].as_array().map_or(0, |texts| texts.len());
                log.lock().unwrap().push(body);
                let vector: String = [0.6f32, 0.8]
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .map(|b| format!("{:02x}", b))
                    .collect();
                Json(json!({ "dim": 2, "vectors": vec![vector; n] }))
            }
        })).route("/slow", post(|| async {
            tokio::time::sleep(Duration::from_secs(2)).await;
            Json(json!({}))
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (SidecarClient::new(port), bodies)
    }

    #[tokio::test]
    async fn questions_ask_for_the_query_instruction_and_passages_do_not() {
        let (client, bodies) = fake_sidecar().await;

        assert_eq!(client.embed_query("which drug?").await.unwrap(), vec![0.6, 0.8]);
        let passages = client.embed(&["passage one", "passage two"]).await.unwrap();
        assert_eq!(passages, vec![vec![0.6, 0.8], vec![0.6, 0.8]]);

        let bodies = bodies.lock().unwrap();
        assert_eq!(bodies[0], json!({ "texts": ["which drug?"], "query": true }));
        assert_eq!(bodies[1], json!({ "texts": ["passage one", "passage two"], "query": false }));
    }

    #[tokio::test]
    async fn a_timeout_is_reported_as_a_timeout_not_as_unreachable() {
        let (client, _) = fake_sidecar().await;
        let error = client.send("/slow", &json!({}), Duration::from_millis(200)).await.unwrap_err().to_string();
        assert!(error.contains("did not answer /slow within 200ms"), "{}", error);

        // Nothing listens on a port that was just freed: that is "unreachable".
        let port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap().local_addr().unwrap().port();
        let closed = SidecarClient::new(port);
        let error = closed.send("/embed", &json!({}), Duration::from_secs(5)).await.unwrap_err().to_string();
        assert!(error.contains("unreachable"), "{}", error);
    }
}
