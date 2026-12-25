//! Retrieval-augmented generation on top of the mesh.
//!
//! The node itself does no ML: document search and answer writing live in a
//! local Python sidecar (`rag_engine.py`). This module is the node's side of
//! that — the sidecar client and the query pipeline behind `POST /rag/query`.

pub mod adversary;
pub mod agent;
pub mod directory;
pub mod evidence;
pub mod merkle;
pub mod protocol;
pub mod registry;
pub mod retrieval;
pub mod sidecar;

use crate::config::{ RagConfig, Retrieval };
use crate::history::BoxError;
use directory::{ CentroidDirectory, DirectoryStatus };
use merkle::{ Commitment, SignedRoot };
use protocol::{ RagRequest, RequestBody, ResponseBody };
use registry::{ PeerRootStatus, RootOutcome, RootRegistry };
use serde::{ Deserialize, Serialize };
use sha2::{ Digest, Sha256 };
use sidecar::SidecarClient;
use std::collections::HashSet;
use std::sync::atomic::AtomicU64;
use std::sync::{ Arc, Mutex, MutexGuard };
use std::time::{ Duration, Instant };
use tokio::sync::RwLock;
use tracing::{ info, warn };

/// One retrieved passage. `node_id` records which node's index it came from;
/// the sidecar does not know it, so the node fills it in.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Chunk {
    pub chunk_id: String,
    pub source: String,
    pub text: String,
    /// For peers' chunks with `rescore` on, the score this node computed.
    pub score: f64,
    #[serde(default)]
    pub node_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_id: Option<u32>,
    /// "local", "verified", "verified_new_root" or "failed_proof".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<String>,
    /// The score the peer claimed, when this node recomputed it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claimed_score: Option<f64>,
    /// E.g. "score_mismatch".
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flags: Vec<String>,
    /// The reranker's relevance score, when this node reranked the chunk.
    /// `score` stays the similarity score, which the checks on peers rely on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_score: Option<f64>,
    /// The EndpointId (hex) whose signed root this chunk was checked against:
    /// the peer's for a peer chunk, this node's own for a local one. Unlike
    /// `node_id` and `source`, which the holder merely claims, this is what
    /// the proof check actually tied the text to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_id: Option<String>,
    /// The root version the chunk was proven against (for a local chunk, the
    /// version of the root this node last signed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_version: Option<u64>,
}

/// Query flag: the reranker could not be used, so contexts keep the similarity order.
pub const FLAG_RERANK_FAILED: &str = "rerank_failed";

/// Which indexes a query consults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    /// This node's index plus every reachable peer's.
    #[default]
    All,
    /// Only this node's index.
    Local,
    /// Only peers' indexes.
    Peers,
}

#[derive(Debug, Deserialize)]
pub struct QueryRequest {
    pub query: String,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub final_k: Option<usize>,
    #[serde(default)]
    pub scope: Scope,
    /// Overrides `[rag] retrieval` for this query ("two_round", "flat" or "directory").
    #[serde(default)]
    pub retrieval: Option<Retrieval>,
    /// Overrides `[rag] rerank` for this query; `false` keeps the similarity order.
    #[serde(default)]
    pub rerank: Option<bool>,
}

/// What a query needs from the mesh to reach other nodes.
pub struct PeerLink {
    pub endpoint: iroh::Endpoint,
    pub targets: Vec<iroh::EndpointId>,
    /// Ask every target, even one the registry would skip as down lately
    /// (`skipped_stale`). Peers caught equivocating are still refused. False
    /// for normal queries; the agent sets it on the peers it pinned at the
    /// start of a run, so one timeout does not hide a peer for the rest of it.
    pub ignore_stale: bool,
}

/// Outcome of asking one peer for chunks.
#[derive(Debug, Clone, Serialize)]
pub struct PeerResult {
    pub endpoint_id: String,
    /// "ok", "timeout", "error", "no_root" (its answers matched no signed
    /// root), "skipped_stale" (not asked: down lately), "refused" (not
    /// asked: caught equivocating) or "no_directory" (directory mode without
    /// fallback: no fresh directory entry).
    pub status: String,
    /// Chunks kept from this peer.
    pub chunks: usize,
    pub rtt_ms: u64,
    /// The root version the peer answered under.
    pub root_version: Option<u64>,
    /// Clusters (two_round) or cluster entries (flat) the peer offered.
    pub offered_clusters: usize,
    /// Clusters of this peer chosen in round 1; round 2 went only to peers with some.
    pub selected_clusters: Vec<u32>,
    /// Chunks dropped: failed proof, not requested, or over the requested count.
    pub rejected_chunks: usize,
    pub flags: Vec<String>,
    pub round1_ms: Option<u64>,
    pub round2_ms: Option<u64>,
    /// How this peer's clusters were chosen: "directory" or "round1".
    pub selected_via: Option<String>,
    /// JSON bytes sent to and received from this peer during this query, over
    /// every request (round 1, round 2, a search, or an inline `hello`).
    pub bytes_sent: u64,
    pub bytes_received: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Outcome of fetching one peer's signed root (`hello`).
#[derive(Debug, Clone, Serialize)]
pub struct PeerHello {
    pub endpoint_id: String,
    /// "ok", "timeout" or "error".
    pub status: String,
    pub rtt_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub root: Option<SignedRoot>,
    /// Whether `root` is signed by the key behind `endpoint_id`.
    pub signature_valid: bool,
    /// What the root registry made of `root`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outcome: Option<RootOutcome>,
    pub bytes_sent: u64,
    pub bytes_received: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl PeerResult {
    fn new(peer: iroh::EndpointId, status: &str) -> Self {
        PeerResult {
            endpoint_id: peer.to_string(),
            status: status.to_string(),
            chunks: 0,
            rtt_ms: 0,
            root_version: None,
            offered_clusters: 0,
            selected_clusters: Vec::new(),
            rejected_chunks: 0,
            flags: Vec::new(),
            round1_ms: None,
            round2_ms: None,
            selected_via: None,
            bytes_sent: 0,
            bytes_received: 0,
            error: None,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Timings {
    pub local_retrieve: u64,
    /// `select + fetch + rescore`.
    pub peer_retrieve: u64,
    /// Round 1 and cluster selection (two_round only).
    pub select: u64,
    /// Round 2, or the single round of flat mode.
    pub fetch: u64,
    /// Re-embedding peers' chunks.
    pub rescore: u64,
    /// Scoring the pooled candidates with the reranker (0 when not reranked).
    pub rerank: u64,
    pub generate: u64,
    pub total: u64,
}

#[derive(Debug, Serialize)]
pub struct QueryResponse {
    pub retrieval: Retrieval,
    pub answer: String,
    pub contexts: Vec<Chunk>,
    pub peers: Vec<PeerResult>,
    pub timings_ms: Timings,
    /// The reranker model that ordered `contexts`, or none if they are in
    /// similarity order (reranking switched off, failed, or nothing to rerank).
    pub reranker: Option<String>,
    /// Notes about the whole query (e.g. "select_by_centroid_for_directory").
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub flags: Vec<String>,
}

/// What one search produced, before any answer is written: the kept chunks
/// (every peer chunk proof-checked and re-scored, then reranked if asked) and
/// how the search went. `POST /rag/query` adds an answer to it; the agent
/// (`agent.rs`) runs several searches and pools them.
#[derive(Debug, Default)]
pub struct Retrieved {
    pub retrieval: Retrieval,
    pub contexts: Vec<Chunk>,
    pub peers: Vec<PeerResult>,
    pub flags: Vec<String>,
    /// The reranker model that ordered `contexts`, or none (similarity order).
    pub reranker: Option<String>,
    pub local_retrieve_ms: u64,
    pub select_ms: u64,
    pub fetch_ms: u64,
    pub rescore_ms: u64,
    pub rerank_ms: u64,
}

/// Pool chunks from several nodes into one ranked list of at most `final_k`.
///
/// Every node embeds with the same model, so cosine scores are comparable
/// across nodes and a plain sort is a fair ranking. Chunks with identical text
/// (the same document held by two nodes) are kept once, at their best score.
pub fn merge_chunks(mut chunks: Vec<Chunk>, final_k: usize) -> Vec<Chunk> {
    chunks.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.chunk_id.cmp(&b.chunk_id))
    });

    let mut seen = HashSet::new();
    chunks.retain(|chunk| seen.insert(Sha256::digest(chunk.text.as_bytes())));
    chunks.truncate(final_k);
    chunks
}

/// Order chunks by the reranker's `scores` (one per chunk, in the same order)
/// and keep the best `final_k`. Ties go to the higher similarity score, then
/// to the smaller chunk id, so the order is repeatable.
pub fn apply_rerank(mut chunks: Vec<Chunk>, scores: &[f64], final_k: usize) -> Vec<Chunk> {
    debug_assert_eq!(chunks.len(), scores.len());
    for (chunk, score) in chunks.iter_mut().zip(scores) {
        chunk.rerank_score = Some(*score);
    }
    let key = |c: &Chunk| c.rerank_score.unwrap_or(f64::NEG_INFINITY);
    chunks.sort_by(|a, b| {
        key(b)
            .partial_cmp(&key(a))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| a.chunk_id.cmp(&b.chunk_id))
    });
    chunks.truncate(final_k);
    chunks
}

pub struct RagService {
    pub config: RagConfig,
    pub sidecar: SidecarClient,
    node_id: String,
    /// This node's Iroh transport key; its public half is our EndpointId, so
    /// peers can check our root's signature against the id they dial.
    secret_key: iroh::SecretKey,
    /// Our latest signed Merkle root, served to peers in `hello`.
    own_root: RwLock<Option<SignedRoot>>,
    /// Peers' signed roots and when each peer last answered.
    registry: Mutex<RootRegistry>,
    /// `hello` answers given, used only by `[rag] adversary = "equivocate"`.
    hellos_served: AtomicU64,
    /// Verified copies of peers' centroids (directory mode).
    directory: Mutex<CentroidDirectory>,
    /// One permit per agent run allowed at once (`[rag.agent] max_concurrent_runs`).
    agent_runs: tokio::sync::Semaphore,
}

impl RagService {
    pub fn new(config: RagConfig, sidecar: SidecarClient, node_id: String, secret_key: iroh::SecretKey) -> Self {
        let agent_runs = tokio::sync::Semaphore::new(config.agent.max_concurrent_runs.max(1));
        RagService {
            config,
            sidecar,
            node_id,
            secret_key,
            own_root: RwLock::new(None),
            registry: Mutex::new(RootRegistry::default()),
            hellos_served: AtomicU64::new(0),
            directory: Mutex::new(CentroidDirectory::default()),
            agent_runs,
        }
    }

    /// The centroid directory. Never hold the guard across an `.await`.
    fn directory(&self) -> MutexGuard<'_, CentroidDirectory> {
        self.directory.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The directory's view of every peer, for `GET /rag/status`.
    pub fn directory_status(&self) -> DirectoryStatus {
        self.directory().status(self.config.directory, Instant::now())
    }

    /// The root registry. Never hold the guard across an `.await`.
    fn registry(&self) -> MutexGuard<'_, RootRegistry> {
        // A panic while holding the lock leaves the data usable; keep going.
        self.registry.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The registry's view of every peer, for `GET /rag/status`.
    pub fn registry_status(&self, targets: &[iroh::EndpointId]) -> Vec<PeerRootStatus> {
        self.registry().status(targets, Instant::now(), Duration::from_secs(self.config.peer_stale_secs))
    }

    pub fn node_id(&self) -> &str {
        &self.node_id
    }

    pub async fn own_root(&self) -> Option<SignedRoot> {
        self.own_root.read().await.clone()
    }

    /// Sign `commitment` and make it the root served to peers.
    pub async fn adopt_commitment(&self, commitment: &Commitment) -> Result<SignedRoot, BoxError> {
        let signed = SignedRoot::sign(&self.secret_key, commitment)?;
        let mut own_root = self.own_root.write().await;
        if own_root.as_ref().map(|r| r.version) != Some(signed.version) {
            info!(
                "🔏 Signed RAG root {:.16}… (version {}, {} chunks in {} clusters)",
                signed.root,
                signed.version,
                signed.num_chunks,
                signed.num_clusters
            );
        }
        *own_root = Some(signed.clone());
        Ok(signed)
    }

    /// Fetch the sidecar's current commitment and sign it. Run at startup and
    /// after every ingest.
    pub async fn refresh_own_root(&self) -> Result<SignedRoot, BoxError> {
        let commitment = self.sidecar.commitment().await?;
        self.adopt_commitment(&commitment).await
    }

    /// Our signed root, signing one first if there is none yet.
    pub async fn current_root(&self) -> Result<SignedRoot, BoxError> {
        match self.own_root().await {
            Some(root) => Ok(root),
            None => self.refresh_own_root().await,
        }
    }

    /// Re-sign if the sidecar answered under a root version we have not signed
    /// (an ingest that bypassed the node), so `hello` matches what we serve.
    pub async fn ensure_root_version(&self, version: u64) {
        if self.own_root().await.map(|r| r.version) != Some(version) {
            if let Err(e) = self.refresh_own_root().await {
                warn!("⚠️ Could not re-sign the RAG root: {}", e);
            }
        }
    }

    /// Fetch one peer's signed root, check its signature against the peer's
    /// EndpointId, and record it in the registry. Never fails; problems are
    /// reported in the result.
    pub async fn hello_peer(&self, endpoint: &iroh::Endpoint, peer: iroh::EndpointId) -> PeerHello {
        let started = Instant::now();
        let request = RagRequest::new(RequestBody::Hello);
        let mut bytes = protocol::ByteCount::default();
        let outcome = tokio::time::timeout(
            Duration::from_millis(self.config.select_timeout_ms),
            protocol::request_peer(endpoint, peer, &request, self.config.max_message_bytes, &mut bytes),
        ).await;

        let mut result = PeerHello {
            endpoint_id: peer.to_string(),
            status: "ok".to_string(),
            rtt_ms: started.elapsed().as_millis() as u64,
            node_id: None,
            root: None,
            signature_valid: false,
            outcome: None,
            bytes_sent: bytes.sent,
            bytes_received: bytes.received,
            error: None,
        };
        let now = Instant::now();
        match outcome {
            Ok(Ok(response)) => {
                result.node_id = Some(response.node_id);
                if let ResponseBody::Hello { root } = response.body {
                    result.signature_valid = root.verify(&peer);
                    let outcome = self.registry().record_root(peer, root.clone(), now);
                    match outcome {
                        RootOutcome::Accepted => info!(
                            "📜 Accepted RAG root {:.16}… (version {}) from peer {}",
                            root.root,
                            root.version,
                            peer.fmt_short()
                        ),
                        RootOutcome::Unchanged => {}
                        flagged => warn!("🚩 Peer {} sent a root flagged {:?}", peer.fmt_short(), flagged),
                    }
                    result.outcome = Some(outcome);
                    result.root = Some(root);
                }
            }
            Ok(Err(e)) => {
                result.status = "error".to_string();
                result.error = Some(e.to_string());
                self.registry().record_failure(peer, e.to_string(), now);
            }
            Err(_) => {
                result.status = "timeout".to_string();
                self.registry().record_failure(peer, "hello timed out".to_string(), now);
            }
        }
        result
    }

    /// Fetch every target's signed root at once. Run in the background by
    /// `run_root_refresh`, and by `GET /rag/debug/hello`.
    pub async fn refresh_peer_roots(&self, link: &PeerLink) -> Vec<PeerHello> {
        futures::future::join_all(link.targets.iter().map(|peer| self.hello_peer(&link.endpoint, *peer))).await
    }

    /// This node's EndpointId (hex): the public half of the key that signs our root.
    pub fn endpoint_id(&self) -> String {
        self.secret_key.public().to_string()
    }

    /// Chunks from this node's own index, tagged with this node's ids and the
    /// version of the root we last signed.
    pub async fn retrieve_local(&self, query: &str, top_k: usize) -> Result<Vec<Chunk>, BoxError> {
        let found = self.sidecar.retrieve(query, top_k).await?;
        let mut chunks = found.chunks;
        let endpoint_id = self.endpoint_id();
        // Tag local passages with the index version they were read from. If
        // the sidecar is ahead of the root we last signed (an ingest that
        // bypassed the node), sign again first. A version we could not sign
        // is left out: no root of ours vouches for those passages.
        if let Some(version) = found.root_version {
            self.ensure_root_version(version).await;
        }
        let root_version = self.own_root().await
            .map(|root| root.version)
            .filter(|signed| found.root_version.is_none_or(|read| read == *signed));
        for chunk in &mut chunks {
            chunk.node_id = Some(self.node_id.clone());
            chunk.verification = Some(retrieval::LOCAL.to_string());
            chunk.endpoint_id = Some(endpoint_id.clone());
            chunk.root_version = root_version;
        }
        Ok(chunks)
    }

    /// Run the full pipeline for one query: retrieve, merge, generate.
    ///
    /// `link` is the way to other nodes; without it only the local index is used.
    pub async fn query(
        self: &Arc<Self>,
        request: QueryRequest,
        link: Option<PeerLink>,
    ) -> Result<QueryResponse, BoxError> {
        let started = Instant::now();
        let found = self.retrieve(&request, link.as_ref(), started).await?;

        // With nothing retrieved the generator would answer from its own
        // memory, which is exactly what RAG is meant to avoid.
        let generate_started = Instant::now();
        let answer = if found.contexts.is_empty() {
            String::new()
        } else {
            self.sidecar.generate(&request.query, &found.contexts).await?.answer
        };
        let generate = generate_started.elapsed().as_millis() as u64;

        Ok(QueryResponse {
            flags: found.flags,
            retrieval: found.retrieval,
            reranker: found.reranker,
            answer,
            contexts: found.contexts,
            peers: found.peers,
            timings_ms: Timings {
                local_retrieve: found.local_retrieve_ms,
                peer_retrieve: found.select_ms + found.fetch_ms + found.rescore_ms,
                select: found.select_ms,
                fetch: found.fetch_ms,
                rescore: found.rescore_ms,
                rerank: found.rerank_ms,
                generate,
                total: started.elapsed().as_millis() as u64,
            },
        })
    }

    /// Search the local index and the peers for one query, merge, and rerank:
    /// everything `query` does except writing the answer.
    ///
    /// `query_started` is when the caller's work began: a peer root first
    /// seen after it counts as new (`require_prior_root`). The agent passes
    /// the start of its whole run, so a root that appears between two of its
    /// searches is treated as new in both.
    pub async fn retrieve(
        self: &Arc<Self>,
        request: &QueryRequest,
        link: Option<&PeerLink>,
        query_started: Instant,
    ) -> Result<Retrieved, BoxError> {
        let started = query_started;
        let top_k = request.top_k.unwrap_or(self.config.top_k);
        let final_k = request.final_k.unwrap_or(self.config.final_k);
        let mode = request.retrieval.unwrap_or(self.config.retrieval);
        let rerank = request.rerank.unwrap_or(self.config.rerank);

        // The local index and every peer are consulted at the same time, so
        // retrieval takes as long as the slowest one, not the sum.
        let local = async {
            let local_started = Instant::now();
            let chunks = if request.scope != Scope::Peers {
                self.retrieve_local(&request.query, top_k).await?
            } else {
                Vec::new()
            };
            Ok::<_, BoxError>((chunks, local_started.elapsed().as_millis() as u64))
        };

        let remote = async {
            match link.filter(|_| request.scope != Scope::Local) {
                Some(link) => match mode {
                    Retrieval::TwoRound => self.two_round(&request.query, link, started).await,
                    Retrieval::Flat => self.flat(&request.query, top_k, link, started).await,
                    Retrieval::Directory => self.directory_mode(&request.query, link, started).await,
                },
                None => Ok(retrieval::RemoteRetrieval::default()),
            }
        };

        let (local, remote) = tokio::join!(local, remote);
        let (mut pooled, local_retrieve) = local?;
        let remote = remote?;
        pooled.extend(remote.chunks);
        let peers = remote.peers;
        let mut flags = remote.flags.clone();

        // Without reranking, the best `final_k` by similarity. With it, the
        // best `rerank_candidates` by similarity are scored by the reranker,
        // and the best `final_k` by that score are kept. Either way only
        // verified text is used, and every score is computed by this node.
        let rerank_started = Instant::now();
        let mut reranker = None;
        let contexts = if rerank {
            let candidates = merge_chunks(pooled, self.config.rerank_candidates.max(final_k));
            let texts: Vec<&str> = candidates.iter().map(|c| c.text.as_str()).collect();
            if texts.is_empty() {
                candidates
            } else {
                match self.sidecar.rerank(&request.query, &texts).await {
                    Ok(scores) => {
                        reranker = Some(self.config.reranker_model.clone());
                        apply_rerank(candidates, &scores, final_k)
                    }
                    Err(e) => {
                        warn!("⚠️ Reranking failed; keeping the similarity order: {}", e);
                        flags.push(FLAG_RERANK_FAILED.to_string());
                        let mut candidates = candidates;
                        candidates.truncate(final_k);
                        candidates
                    }
                }
            }
        } else {
            merge_chunks(pooled, final_k)
        };
        let rerank_ms = if rerank { rerank_started.elapsed().as_millis() as u64 } else { 0 };

        Ok(Retrieved {
            retrieval: mode,
            contexts,
            peers,
            flags,
            reranker,
            local_retrieve_ms: local_retrieve,
            select_ms: remote.select_ms,
            fetch_ms: remote.fetch_ms,
            rescore_ms: remote.rescore_ms,
            rerank_ms,
        })
    }
}

/// Fetch every peer's signed root 5 s after startup and then every
/// `root_refresh_secs`, so the registry knows who is up before queries arrive.
pub async fn run_root_refresh(
    service: Arc<RagService>,
    network: Arc<RwLock<crate::network::mesh::MeshNetwork>>,
) {
    tokio::time::sleep(Duration::from_secs(5)).await;
    loop {
        let link = network.read().await.rag_link().await;
        if let Some(link) = link {
            let results = service.refresh_peer_roots(&link).await;
            let ok = results.iter().filter(|r| r.status == "ok").count();
            tracing::debug!("Refreshed RAG roots: {} of {} peers answered", ok, results.len());
            // Directory mode: fetch the centroids of peers whose root changed.
            if service.config.directory {
                service.refresh_directories(&link).await;
            }
        }
        tokio::time::sleep(Duration::from_secs(service.config.root_refresh_secs)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(id: &str, text: &str, score: f64) -> Chunk {
        Chunk {
            chunk_id: id.to_string(),
            source: "doc".to_string(),
            text: text.to_string(),
            score,
            ..Default::default()
        }
    }

    #[test]
    fn merge_sorts_by_score_and_truncates() {
        let merged = merge_chunks(
            vec![chunk("a", "one", 0.2), chunk("b", "two", 0.9), chunk("c", "three", 0.5)],
            2,
        );
        let ids: Vec<_> = merged.iter().map(|c| c.chunk_id.as_str()).collect();
        assert_eq!(ids, vec!["b", "c"]);
    }

    #[test]
    fn merge_keeps_duplicate_text_once_at_best_score() {
        let merged = merge_chunks(
            vec![chunk("n1#0", "same text", 0.4), chunk("n2#0", "same text", 0.7), chunk("x", "other", 0.1)],
            5,
        );
        let ids: Vec<_> = merged.iter().map(|c| c.chunk_id.as_str()).collect();
        assert_eq!(ids, vec!["n2#0", "x"]);
    }

    #[test]
    fn rerank_orders_by_rerank_score_and_keeps_similarity_scores() {
        let candidates = vec![chunk("a", "one", 0.9), chunk("b", "two", 0.8), chunk("c", "three", 0.7)];
        let reranked = apply_rerank(candidates, &[0.1, 5.0, 2.0], 2);
        let ids: Vec<_> = reranked.iter().map(|c| c.chunk_id.as_str()).collect();
        assert_eq!(ids, vec!["b", "c"]);
        assert_eq!(reranked[0].rerank_score, Some(5.0));
        // `score` is still the similarity score, which the checks on peers compare with.
        assert_eq!(reranked[0].score, 0.8);
    }

    #[test]
    fn rerank_ties_go_to_similarity_then_chunk_id() {
        let candidates = vec![chunk("z", "one", 0.5), chunk("y", "two", 0.9), chunk("x", "three", 0.5)];
        let reranked = apply_rerank(candidates, &[1.0, 1.0, 1.0], 3);
        let ids: Vec<_> = reranked.iter().map(|c| c.chunk_id.as_str()).collect();
        assert_eq!(ids, vec!["y", "x", "z"]);
    }

    #[test]
    fn a_query_can_switch_reranking_off() {
        let request: QueryRequest = serde_json::from_str(r#"{"query": "q", "rerank": false}"#).unwrap();
        assert_eq!(request.rerank, Some(false));
        let request: QueryRequest = serde_json::from_str(r#"{"query": "q"}"#).unwrap();
        assert_eq!(request.rerank, None);
    }

    #[test]
    fn reranking_is_on_by_default_and_needs_a_model() {
        let example = include_str!("../../examples/rag-2node/node1.toml");
        let config = load_config("rerank-default", example).unwrap();
        assert!(config.rag.rerank);
        assert_eq!(config.rag.reranker_model, "cross-encoder/ms-marco-MiniLM-L-6-v2");
        assert_eq!(config.rag.rerank_candidates, 40);

        let no_model = example.replace("[rag]\n", "[rag]\nreranker_model = \"\"\n");
        let error = load_config("rerank-no-model", &no_model).unwrap_err().to_string();
        assert!(error.contains("rag.reranker_model"), "{}", error);

        let off = example.replace("[rag]\n", "[rag]\nreranker_model = \"\"\nrerank = false\n");
        assert!(!load_config("rerank-off", &off).unwrap().rag.rerank);
    }

    #[test]
    fn a_query_can_ask_for_directory_mode() {
        let request: QueryRequest = serde_json::from_str(r#"{"query": "q", "retrieval": "directory"}"#).unwrap();
        assert_eq!(request.retrieval, Some(Retrieval::Directory));
    }

    /// Write `toml` to a temporary file and load it as a node config.
    fn load_config(name: &str, toml: &str) -> Result<crate::config::Config, BoxError> {
        let path = std::env::temp_dir().join(format!("slakshna-test-{}-{}.toml", std::process::id(), name));
        std::fs::write(&path, toml).unwrap();
        let loaded = crate::config::Config::load(path.to_str().unwrap());
        std::fs::remove_file(&path).ok();
        loaded
    }

    #[test]
    fn example_configs_load_and_directory_mode_needs_the_switch() {
        let example = include_str!("../../examples/rag-2node/node1.toml");
        let config = load_config("example", example).unwrap();
        assert!(config.rag.directory);
        assert!(config.rag.directory_fallback);
        assert_eq!(config.rag.retrieval, Retrieval::TwoRound);

        // Every config in examples/ still loads (cargo runs tests from the crate root).
        for dir in std::fs::read_dir("examples").unwrap() {
            for file in std::fs::read_dir(dir.unwrap().path()).unwrap() {
                let path = file.unwrap().path();
                if path.extension().is_some_and(|e| e == "toml") {
                    crate::config::Config::load(path.to_str().unwrap())
                        .unwrap_or_else(|e| panic!("{} no longer loads: {}", path.display(), e));
                }
            }
        }

        // A config from before M8 (no directory settings) still loads, switched off.
        let older = load_config("older", &example.replace("directory = true", "")).unwrap();
        assert!(!older.rag.directory);

        let with_mode = example.replace("directory = true", "directory = true\nretrieval = \"directory\"");
        assert_eq!(load_config("mode", &with_mode).unwrap().rag.retrieval, Retrieval::Directory);

        let without_switch = example.replace("directory = true", "retrieval = \"directory\"");
        let error = load_config("no-switch", &without_switch).unwrap_err().to_string();
        assert!(error.contains("rag.directory = true"), "{}", error);
    }

    #[test]
    fn scope_defaults_to_all_and_parses_lowercase() {
        let request: QueryRequest = serde_json::from_str(r#"{"query": "q"}"#).unwrap();
        assert_eq!(request.scope, Scope::All);
        let request: QueryRequest = serde_json::from_str(r#"{"query": "q", "scope": "local"}"#).unwrap();
        assert_eq!(request.scope, Scope::Local);
    }

    #[test]
    fn the_agent_table_loads_and_is_checked_only_when_enabled() {
        let example = include_str!("../../examples/rag-2node/node1.toml");
        let config = load_config("agent", example).unwrap();
        assert!(config.rag.agent.enabled);
        assert!(config.rag.directory);
        assert_eq!(config.rag.agent.max_rounds, 3);
        assert_eq!(config.rag.agent.answer_k, 8);
        assert_eq!(config.rag.agent.followups_to_peers, crate::config::FollowupsToPeers::Filtered);
        let node2 = load_config("agent-node2", include_str!("../../examples/rag-2node/node2.toml")).unwrap();
        assert!(node2.rag.agent.enabled && node2.rag.directory);

        // The agent's steps need Ollama, but a switched-off table is not checked.
        let no_llm = example.replace("generator = \"ollama\"", "generator = \"none\"");
        let error = load_config("agent-no-llm", &no_llm).unwrap_err().to_string();
        assert!(error.contains("rag.generator"), "{}", error);
        let off = no_llm.replace("[rag.agent]\nenabled = true", "[rag.agent]\nenabled = false");
        assert!(!load_config("agent-off", &off).unwrap().rag.agent.enabled);

        // A misspelt key is refused instead of silently ignored.
        let typo = example.replace("[rag.agent]\nenabled = true", "[rag.agent]\nenabled = true\nmax_round = 2");
        assert!(load_config("agent-typo", &typo).is_err());

        for (line, key) in [
            ("max_rounds = 11", "max_rounds"),
            ("keep_question = 9", "keep_question"),
            ("step_timeout_secs = 4", "step_timeout_secs"),
            ("deadline_secs = 60", "deadline_secs"),
            ("context_chars = 500", "context_chars"),
            ("leak_run_words = 1", "leak_run_words"),
        ] {
            let bad = example.replace("[rag.agent]\nenabled = true", &format!("[rag.agent]\nenabled = true\n{}", line));
            let error = load_config("agent-bound", &bad).unwrap_err().to_string();
            assert!(error.contains(key), "{}: {}", line, error);
        }
        let all = example.replace("[rag.agent]\nenabled = true", "[rag.agent]\nenabled = true\nfollowups_to_peers = \"all\"");
        assert_eq!(load_config("agent-all", &all).unwrap().rag.agent.followups_to_peers, crate::config::FollowupsToPeers::All);

        // A config from before the agent loads with it switched off.
        let older = example.replace("[rag.agent]\nenabled = true\n", "");
        assert!(!older.contains("\n[rag.agent]\n"));
        assert!(!load_config("agent-older", &older).unwrap().rag.agent.enabled);
    }

    // ---- A fake sidecar: fixed JSON in the shapes of rag/server.py ----

    type RequestLog = Arc<Mutex<Vec<(String, serde_json::Value)>>>;

    const FILM: &str = "Sinister is a 2012 American horror film directed by Scott Derrickson.";
    const WOOD: &str = "Ed Wood was an American filmmaker and actor.";
    const BORN: &str = "Scott Derrickson (born July 16, 1966) is an American director.";

    /// Add the fields every agent-step reply carries.
    fn with_step_fields(mut fields: serde_json::Value) -> serde_json::Value {
        let common = serde_json::json!({
            "ok": true, "error": null, "llm_ms": 5.0, "model": "fake-llm", "raw": "{}",
            "prompt_tokens": 50, "output_tokens": 7
        });
        for (key, value) in common.as_object().unwrap() {
            fields[key.as_str()] = value.clone();
        }
        fields
    }

    /// The fake sidecar's reply to `path`.
    fn fake_reply(path: &str, body: &serde_json::Value) -> serde_json::Value {
        let chunk = |id: &str, source: &str, text: &str, score: f64| {
            serde_json::json!({ "chunk_id": id, "source": source, "text": text, "score": score })
        };
        match path {
            "/commitment" => serde_json::json!({
                "root": "ab".repeat(32), "version": 3, "num_chunks": 3, "num_clusters": 1,
                "dim": 4, "embedding_model": "fake-embedder"
            }),
            "/retrieve" => {
                let query = body["query"].as_str().unwrap_or_default();
                let chunks = if query.contains("birthplace") {
                    vec![chunk("doc-c#0", "c.txt", BORN, 0.7), chunk("doc-a#0", "a.txt", FILM, 0.4)]
                } else {
                    vec![chunk("doc-a#0", "a.txt", FILM, 0.8), chunk("doc-b#0", "b.txt", WOOD, 0.5)]
                };
                let mut reply =
                    serde_json::json!({ "embedding_model": "fake-embedder", "chunks": chunks, "retrieve_ms": 1.0 });
                // "read at N" makes the sidecar say it read version N; without
                // it the reply is that of an older sidecar, which says nothing.
                if let Some((_, version)) = query.split_once("read at ") {
                    reply["root_version"] = version.parse::<u64>().unwrap().into();
                }
                reply
            }
            // Prefers the passage about Ed Wood, so reranking visibly changes the order.
            "/rerank" => {
                let scores: Vec<f64> = body["texts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|text| if text.as_str().unwrap().contains("Ed Wood") { 5.0 } else { 1.0 })
                    .collect();
                serde_json::json!({ "scores": scores, "model": "fake-reranker", "rerank_ms": 1.0 })
            }
            "/generate" => serde_json::json!({
                "answer": "Scott Derrickson directed Sinister.", "model": "fake-llm", "generate_ms": 1.0
            }),
            "/embed" => {
                let n = body["texts"].as_array().map_or(0, |texts| texts.len());
                serde_json::json!({ "dim": 4, "vectors": vec!["0000803f000000000000000000000000"; n] })
            }
            // `reasoning` (from an older sidecar) and `a_new_field` must be ignored.
            "/agent/plan" => with_step_fields(serde_json::json!({
                "type": "bridge", "sub_queries": ["Scott Derrickson birthplace"], "reasoning": "two hops",
                "a_new_field": true
            })),
            "/agent/reflect" => with_step_fields(serde_json::json!({
                "found": "Scott Derrickson directed Sinister", "sufficient": true, "next_queries": [],
                "missing": "", "shown": [1, 2, 3]
            })),
            "/agent/answer" => with_step_fields(serde_json::json!({
                "answer": "United States", "citations": [2, 3],
                "explanation": "Derrickson directed Sinister [2] and is American [3].",
                "shown": [1, 2, 3], "mode": "structured", "attempts": 1
            })),
            _ => serde_json::json!({ "detail": "Not Found" }),
        }
    }

    /// Serve `fake_reply` on 127.0.0.1 and record every request.
    async fn start_fake_sidecar() -> (u16, RequestLog) {
        let log: RequestLog = Arc::new(Mutex::new(Vec::new()));
        let recorded = log.clone();
        let app = axum::Router::new().fallback(move |uri: axum::http::Uri, body: axum::body::Bytes| {
            let recorded = recorded.clone();
            async move {
                let request: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                let reply = fake_reply(uri.path(), &request);
                recorded.lock().unwrap().push((uri.path().to_string(), request));
                axum::Json(reply)
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (port, log)
    }

    /// A service with the agent on, signed root at version 3, talking to a fake sidecar.
    async fn fake_service() -> (Arc<RagService>, RequestLog) {
        // reqwest needs a crypto provider before any client is made (see the
        // note on `rustls` in Cargo.toml).
        let _ = rustls::crypto::ring::default_provider().install_default();
        let (port, log) = start_fake_sidecar().await;
        let config = RagConfig {
            enabled: true,
            agent: crate::config::AgentConfig { enabled: true, ..Default::default() },
            ..Default::default()
        };
        let key = iroh::SecretKey::from_bytes(&[7; 32]);
        let service = Arc::new(RagService::new(config, SidecarClient::new(port), "slakshna1test".to_string(), key));
        service.refresh_own_root().await.unwrap();
        (service, log)
    }

    fn paths(log: &RequestLog) -> Vec<String> {
        log.lock().unwrap().iter().map(|(path, _)| path.clone()).collect()
    }

    fn body_of(log: &RequestLog, path: &str) -> serde_json::Value {
        log.lock().unwrap().iter().find(|(p, _)| p == path).map(|(_, body)| body.clone()).unwrap()
    }

    #[tokio::test]
    async fn a_local_query_through_a_fake_sidecar_keeps_its_behaviour() {
        let (service, log) = fake_service().await;
        let request: QueryRequest =
            serde_json::from_str(r#"{"query": "Who directed Sinister?", "scope": "local"}"#).unwrap();
        let response = service.query(request, None).await.unwrap();

        assert_eq!(response.answer, "Scott Derrickson directed Sinister.");
        let ids: Vec<&str> = response.contexts.iter().map(|c| c.chunk_id.as_str()).collect();
        assert_eq!(ids, vec!["doc-b#0", "doc-a#0"]); // reranked
        assert_eq!(response.contexts[0].rerank_score, Some(5.0));
        assert_eq!(response.contexts[0].score, 0.5); // still the similarity score
        assert_eq!(response.reranker.as_deref(), Some("cross-encoder/ms-marco-MiniLM-L-6-v2"));
        assert!(response.peers.is_empty() && response.flags.is_empty());
        for chunk in &response.contexts {
            assert_eq!(chunk.verification.as_deref(), Some("local"));
            assert_eq!(chunk.node_id.as_deref(), Some("slakshna1test"));
            assert_eq!(chunk.endpoint_id.as_deref(), Some(service.endpoint_id().as_str()));
            assert_eq!(chunk.root_version, Some(3));
        }

        let json = serde_json::to_value(&response).unwrap();
        assert_eq!(json["retrieval"], "two_round");
        assert_eq!(json["contexts"][0]["endpoint_id"], service.endpoint_id());
        for key in ["local_retrieve", "peer_retrieve", "select", "fetch", "rescore", "rerank", "generate", "total"] {
            assert!(json["timings_ms"][key].is_u64(), "{}", key);
        }

        assert_eq!(paths(&log), vec!["/commitment", "/retrieve", "/rerank", "/generate"]);
        assert_eq!(body_of(&log, "/retrieve")["top_k"], 5);
        let generate = body_of(&log, "/generate");
        assert_eq!(generate["query"], "Who directed Sinister?");
        assert_eq!(generate["chunks"][0]["chunk_id"], "doc-b#0");
    }

    #[tokio::test]
    async fn local_passages_carry_only_a_root_version_this_node_signed() {
        let (service, log) = fake_service().await; // signed: version 3
        let versions = |chunks: &[Chunk]| chunks.iter().map(|c| c.root_version).collect::<Vec<_>>();
        let chunks = service.retrieve_local("read at 3", 2).await.unwrap();
        assert_eq!(versions(&chunks), vec![Some(3), Some(3)]);
        assert_eq!(paths(&log), vec!["/commitment", "/retrieve"]); // nothing to sign again

        // The index moved to version 4 but the commitment still says 3: the
        // node tries to sign again, cannot, and reports no version.
        let chunks = service.retrieve_local("read at 4", 2).await.unwrap();
        assert_eq!(versions(&chunks), vec![None, None]);
        assert_eq!(paths(&log)[2..], ["/retrieve", "/commitment"]);
    }

    #[tokio::test]
    async fn peers_left_out_of_a_run_are_reported_by_its_searches() {
        use agent::AgentTools;
        let (service, _) = fake_service().await;
        let endpoint = iroh::Endpoint::builder(iroh::endpoint::presets::N0)
            .clear_address_lookup()
            .relay_mode(iroh::RelayMode::Disabled)
            .bind_addr("127.0.0.1:0".parse::<std::net::SocketAddr>().unwrap())
            .unwrap()
            .bind()
            .await
            .unwrap();
        let down = iroh::SecretKey::from_bytes(&[2; 32]).public();
        service.registry().record_failure(down, "request timed out".to_string(), Instant::now());
        let link = PeerLink { endpoint, targets: vec![down], ignore_stale: false };
        let request: agent::AgentRequest = serde_json::from_str(r#"{"question": "q"}"#).unwrap();
        let settings = agent::AgentSettings::resolve(&service.config.agent, &request).unwrap();
        let tools = agent::LiveTools::new(service.clone(), Some(&link), &settings);

        let found = tools.search("Who directed Sinister?".to_string(), Scope::All).await.unwrap();
        let peers: Vec<_> = found.peers.iter().map(|p| (p.endpoint_id.as_str(), p.status.as_str())).collect();
        assert_eq!(peers, vec![(down.to_string().as_str(), "skipped_stale")]);
        // A search that stays local could not have reached the peer anyway.
        let found = tools.search("Who directed Sinister?".to_string(), Scope::Local).await.unwrap();
        assert!(found.peers.is_empty());
    }

    #[tokio::test]
    async fn a_local_agent_run_through_a_fake_sidecar() {
        let (service, log) = fake_service().await;
        let question = "Which country was the director of Sinister born in?";
        let request: agent::AgentRequest =
            serde_json::from_str(&format!(r#"{{"question": "  {}  ", "scope": "local"}}"#, question)).unwrap();
        let response = service.agent(request, None).await.unwrap();
        let json = serde_json::to_value(&response).unwrap();

        assert_eq!(json["answer"], "United States");
        assert_eq!(json["stopped"], "sufficient");
        assert_eq!(json["rounds"], 1);
        assert_eq!(json["flags"], serde_json::json!([]));
        assert_eq!(json["usage"]["llm_calls"], 3);
        assert_eq!(json["usage"]["searches"], 2);
        assert_eq!(json["usage"]["prompt_tokens"], 150);

        // Question search: [b, a] after reranking; plan search: [c, a]. The
        // pool is numbered in the order it was filled: the question's own
        // passages in their order, then the plan search's rank 1.
        let contexts = json["contexts"].as_array().unwrap();
        let ids: Vec<&str> = contexts.iter().map(|c| c["chunk_id"].as_str().unwrap()).collect();
        assert_eq!(ids, vec!["doc-b#0", "doc-a#0", "doc-c#0"]);
        let vias: Vec<&str> = contexts.iter().map(|c| c["via"].as_str().unwrap()).collect();
        assert_eq!(vias, vec!["question", "question", "coverage"]);
        assert!(contexts.iter().all(|c| c["label"] == "local" && c["shown"] == true));
        assert_eq!(contexts[0]["rerank_score"], 5.0);
        assert_eq!(contexts[1]["found_by"], serde_json::json!([0, 1]));
        assert_eq!(contexts[1]["n"], 2);
        assert_eq!(contexts[1]["text"], FILM);
        assert_eq!(contexts[1]["rerank_score"], 1.0);
        // Found by two searches, so it has the best fused score, yet it is second.
        assert!(contexts[1]["rrf_score"].as_f64().unwrap() > contexts[0]["rrf_score"].as_f64().unwrap());

        let citations = json["citations"].as_array().unwrap();
        let cited: Vec<u64> = citations.iter().map(|c| c["n"].as_u64().unwrap()).collect();
        assert_eq!(cited, vec![2, 3]);
        let first = &citations[0];
        assert_eq!(first["chunk_id"], "doc-a#0");
        assert_eq!(first["endpoint_id"], service.endpoint_id());
        assert_eq!(first["root_version"], 3);
        assert_eq!(first["leaf_hash"], hex::encode(merkle::leaf_hash("doc-a#0", FILM)));
        assert_eq!(first["verification"], "local");
        assert_eq!(first["node_id"], "slakshna1test");
        assert_eq!(first["source"], "a.txt");

        let trace = &json["trace"];
        assert_eq!(trace["plan"]["status"], "ok");
        assert_eq!(trace["plan"]["type"], "bridge");
        assert!(trace["plan"].get("reasoning").is_none());
        assert_eq!(trace["plan"]["sub_queries"], serde_json::json!(["Scott Derrickson birthplace"]));
        assert_eq!(trace["searches"][0]["query"], question);
        assert_eq!(trace["searches"][0]["scope"], "local");
        assert_eq!(trace["searches"][1]["origin"], "plan");
        assert_eq!(trace["searches"][1]["chunks"], serde_json::json!(["doc-c#0", "doc-a#0"]));
        assert_eq!(trace["reflections"][0]["sufficient"], true);
        assert_eq!(trace["reflections"][0]["found"], "Scott Derrickson directed Sinister");
        assert_eq!(trace["answer"]["mode"], "structured");
        assert_eq!(trace["answer"]["rejected_citations"], serde_json::json!([]));

        // What the sidecar was sent.
        let plan = body_of(&log, "/agent/plan");
        assert_eq!(plan["question"], question);
        assert_eq!(plan["model"], serde_json::Value::Null);
        assert_eq!(plan["max_tokens"], 256);
        assert_eq!(plan["timeout_secs"], 120.0);
        assert_eq!(plan["max_queries"], 3);
        let answer = body_of(&log, "/agent/answer");
        assert_eq!(answer["passages"][0], serde_json::json!({ "n": 1, "label": "local", "text": WOOD }));
        assert_eq!(answer["passages"][1], serde_json::json!({ "n": 2, "label": "local", "text": FILM }));
        assert_eq!((answer["passage_chars"].as_u64(), answer["context_chars"].as_u64()), (Some(1000), Some(6000)));
        let reflect = body_of(&log, "/agent/reflect");
        assert_eq!(reflect["searched"], serde_json::json!([question, "Scott Derrickson birthplace"]));
        assert!(!paths(&log).iter().any(|path| path == "/generate"));
    }

    fn service_with(config: RagConfig) -> Arc<RagService> {
        let _ = rustls::crypto::ring::default_provider().install_default();
        // Port 9 is never contacted: every request below is refused first.
        Arc::new(RagService::new(config, SidecarClient::new(9), "n".to_string(), iroh::SecretKey::from_bytes(&[7; 32])))
    }

    #[tokio::test]
    async fn agent_requests_are_checked_before_anything_runs() {
        use agent::AgentError;
        let ask = |json: &str| -> agent::AgentRequest { serde_json::from_str(json).unwrap() };
        let agent_on = crate::config::AgentConfig { enabled: true, ..Default::default() };

        let off = service_with(RagConfig { enabled: true, ..Default::default() });
        assert_eq!(off.agent(ask(r#"{"question": "q"}"#), None).await.unwrap_err(), AgentError::Disabled);

        let on = service_with(RagConfig { enabled: true, agent: agent_on.clone(), ..Default::default() });
        let refused = [
            (r#"{"question": "   "}"#, "empty_question", 400),
            (r#"{"question": "q", "retrieval": "directory"}"#, "directory_disabled", 400),
            (r#"{"question": "q", "max_rounds": 9}"#, "bad_request", 400),
        ];
        for (json, code, status) in refused {
            let error = on.agent(ask(json), None).await.unwrap_err();
            assert_eq!((error.code(), error.http_status()), (code, status), "{}", json);
        }
        // A question longer than the sidecar accepts is refused up front.
        let long = serde_json::json!({ "question": "word ".repeat(2001) }).to_string();
        let error = on.agent(ask(&long), None).await.unwrap_err();
        assert_eq!((error.code(), error.http_status()), ("bad_request", 400));
        let _slot = on.agent_runs.try_acquire().unwrap();
        let busy = on.agent(ask(r#"{"question": "q"}"#), None).await.unwrap_err();
        assert_eq!((busy.code(), busy.http_status()), ("agent_busy", 429));

        let no_reranker = service_with(RagConfig {
            enabled: true,
            rerank: false,
            reranker_model: String::new(),
            agent: agent_on,
            ..Default::default()
        });
        let error = no_reranker.agent(ask(r#"{"question": "q", "rerank": true}"#), None).await.unwrap_err();
        assert_eq!(error, AgentError::RerankerDisabled);
        assert_eq!(AgentError::Disabled.http_status(), 409);
    }
}
