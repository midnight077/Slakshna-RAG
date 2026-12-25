use serde::{Deserialize, Serialize};
use std::fs;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub federation: FederationConfig,
    #[serde(default)]
    pub training: TrainingConfig,
    #[serde(default)]
    pub compression: CompressionConfig,
    pub node: NodeConfig,
    pub network: NetworkConfig,
    #[serde(default)]
    pub discovery: DiscoveryConfig,
    #[serde(default)]
    pub rag: RagConfig,
    pub logging: LoggingConfig,
}

/// Identifies the federation a node participates in. Every node sharing an `id`
/// derives the same gossip topic and therefore trains together.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FederationConfig {
    pub id: String,
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingConfig {
    /// Whether this node runs the federated training loop. Set to false on
    /// machines that only take part in the mesh (e.g. CPU-only RAG nodes):
    /// the node still joins the federation but never launches the ML engine.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Length of a federated epoch. Nodes align to this on the wall clock so
    /// that independently started peers land on the same boundary.
    #[serde(default = "default_epoch_duration")]
    pub epoch_duration_secs: u64,
    /// How far into the epoch a node waits for peer updates to arrive before
    /// aggregating with whatever it has.
    #[serde(default = "default_sync_deadline")]
    pub sync_deadline_secs: u64,
    /// Number of participants expected in the federation. Once updates from
    /// this many nodes are on record, the sync barrier is released early.
    #[serde(default = "default_expected_peers")]
    pub expected_peers: usize,
}

fn default_epoch_duration() -> u64 {
    600
}
fn default_sync_deadline() -> u64 {
    300
}
fn default_expected_peers() -> usize {
    6
}

impl Default for TrainingConfig {
    fn default() -> Self {
        TrainingConfig {
            enabled: true,
            epoch_duration_secs: default_epoch_duration(),
            sync_deadline_secs: default_sync_deadline(),
            expected_peers: default_expected_peers(),
        }
    }
}

/// Settings for model-delta transport.  The payload itself remains opaque to
/// the Rust gossip layer; these values are passed to the Python ML engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompressionConfig {
    #[serde(default = "default_compression_enabled")]
    pub enabled: bool,
    #[serde(default = "default_sparsity")]
    pub sparsity: f64,
    #[serde(default = "default_quantization")]
    pub quantization: String,
    #[serde(default)]
    pub allow_legacy_delta_format: bool,
    #[serde(default = "default_max_payload_bytes")]
    pub max_payload_bytes: usize,
    #[serde(default = "default_max_tensor_elements")]
    pub max_tensor_elements: usize,
}

fn default_compression_enabled() -> bool { true }
fn default_sparsity() -> f64 { 0.1 }
fn default_quantization() -> String { "symmetric_int8".to_string() }
// Base64 expands by roughly 4/3; retain room under gossip's 10 MiB message cap.
fn default_max_payload_bytes() -> usize { 7 * 1024 * 1024 }
fn default_max_tensor_elements() -> usize { 10_000_000 }

impl Default for CompressionConfig {
    fn default() -> Self {
        Self {
            enabled: default_compression_enabled(),
            sparsity: default_sparsity(),
            quantization: default_quantization(),
            allow_legacy_delta_format: false,
            max_payload_bytes: default_max_payload_bytes(),
            max_tensor_elements: default_max_tensor_elements(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeConfig {
    pub id: String,
    pub data_dir: String,
    #[serde(default)]
    pub gpu_id: Option<u32>,
    #[serde(default)]
    pub num_gpus: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NetworkConfig {
    pub host: String,
    pub p2p_port: u16,
    pub ws_port: u16,
    pub api_port: u16,
    /// Optional seed peers, as Iroh EndpointId strings, each optionally suffixed
    /// with `@host:port` to pin a direct address on closed networks.
    ///
    /// Every entry is an equal member of the federation — there is no privileged
    /// node here. The list may be empty: a node that finds no seeds still starts,
    /// advertises itself over mDNS and the mainline DHT, and merges into the swarm
    /// as soon as any peer shows up. Peers learned at runtime are remembered in
    /// `{data_dir}/rocksdb` and redialled automatically on the next start.
    #[serde(default, alias = "boot_nodes")]
    pub peers: Option<Vec<String>>,
    /// Optional list of allowed Iroh EndpointId strings.
    /// If non-empty, only these peers may connect (whitelisting).
    #[serde(default)]
    pub allowed_peers: Option<Vec<String>>,
}

/// Which serverless discovery mechanisms this node participates in. All of them
/// are symmetric: a node both advertises itself and looks others up.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveryConfig {
    /// mDNS on the local network. Zero-config discovery of federation members on
    /// the same LAN or the same host, scoped to the federation id.
    #[serde(default = "default_true")]
    pub mdns: bool,
    /// BitTorrent mainline DHT. Resolves an EndpointId to its current address
    /// anywhere on the internet without contacting any server we operate.
    #[serde(default = "default_true")]
    pub dht: bool,
    /// Number 0's public pkarr/DNS address lookup. Fastest resolution path, but
    /// it is third-party infrastructure — turn it off for a fully self-contained
    /// federation and rely on `mdns` + `dht`.
    #[serde(default = "default_true")]
    pub dns: bool,
    /// Use public relay servers as a fallback transport when direct hole punching
    /// fails. Relays only forward encrypted QUIC; they cannot read traffic.
    #[serde(default = "default_true")]
    pub relay: bool,
}

fn default_true() -> bool {
    true
}

impl Default for DiscoveryConfig {
    fn default() -> Self {
        DiscoveryConfig { mdns: true, dht: true, dns: true, relay: true }
    }
}

/// How a query reaches peers' indexes (see README, "Retrieval modes").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Retrieval {
    /// Round 1 asks every peer for its nearest cluster centroids; round 2
    /// fetches chunks only from the peers whose clusters were chosen.
    #[default]
    TwoRound,
    /// One round: every peer sends its best chunks. The evaluation baseline.
    Flat,
    /// Clusters are chosen locally from a verified copy of every peer's
    /// centroids; only round 2 goes over the network. Needs `directory = true`.
    Directory,
}

/// What round 1 ranks clusters by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SelectBy {
    /// Similarity of the query to the centroid, computed by the asker (verifiable).
    #[default]
    Centroid,
    /// The peer's claimed best chunk score in the cluster (checked in round 2).
    BestChunk,
}

/// A simulated misbehaving peer (`src/rag/adversary.rs`). For
/// experiments only: the node answers peers honestly, then corrupts the answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Adversary {
    /// Honest (the default).
    #[default]
    None,
    /// Change one word in every chunk sent to peers.
    TamperText,
    /// Add 0.3 to every chunk score and every claimed best chunk score.
    InflateScore,
    /// Replace every centroid sent with the query's embedding, to win round 1.
    FakeCentroid,
    /// On every other `hello`, sign a different root under the same version.
    Equivocate,
    /// Leave the highest-numbered cluster out of every `directory` answer.
    HideCluster,
}

/// Retrieval-augmented generation. Off unless `[rag] enabled = true`.
///
/// The ML work is done by a local Python sidecar (`rag_engine.py`) that the
/// node launches and talks to over HTTP on 127.0.0.1.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagConfig {
    #[serde(default)]
    pub enabled: bool,
    /// Local port of this node's sidecar. Must be unique per node on a shared machine.
    #[serde(default = "default_sidecar_port")]
    pub sidecar_port: u16,
    /// Launch the sidecar as a child process. Set false to use one started by hand.
    #[serde(default = "default_true")]
    pub spawn_sidecar: bool,
    /// Python interpreter that has the RAG dependencies installed.
    #[serde(default = "default_rag_python")]
    pub python: String,
    /// Folder of PDF/.txt/.md files to ingest at startup. Files already in the
    /// index are skipped, so this is cheap after the first run.
    #[serde(default)]
    pub corpus_dir: Option<String>,
    /// Must be the same on every node: chunks from different nodes are ranked
    /// against each other by their similarity scores.
    #[serde(default = "default_embedding_model")]
    pub embedding_model: String,
    /// Chunks requested from each node's index.
    #[serde(default = "default_rag_k")]
    pub top_k: usize,
    /// Chunks kept after merging, and passed to the generator.
    #[serde(default = "default_rag_k")]
    pub final_k: usize,
    /// How long to wait for one peer's chunks before answering without them.
    #[serde(default = "default_peer_timeout_ms")]
    pub peer_timeout_ms: u64,
    /// Largest request or response accepted on the peer RAG protocol.
    #[serde(default = "default_max_message_bytes")]
    pub max_message_bytes: usize,
    /// "ollama", or "none" to return retrieved chunks without an answer.
    #[serde(default = "default_generator")]
    pub generator: String,
    #[serde(default = "default_generator_model")]
    pub generator_model: String,
    #[serde(default = "default_generator_url")]
    pub generator_url: String,
    /// Timeout for fetching a peer's signed root (`hello`) and, later, for
    /// round 1 of a query. Shorter than `peer_timeout_ms` because round 2 waits on it.
    #[serde(default = "default_select_timeout_ms")]
    pub select_timeout_ms: u64,
    /// How often every peer's signed root is fetched again in the background.
    #[serde(default = "default_root_refresh_secs")]
    pub root_refresh_secs: u64,
    /// A peer not heard from for this long, or whose latest contact failed, is
    /// skipped at query time and left to the background refresh. Peers never
    /// tried yet are always asked.
    #[serde(default = "default_peer_stale_secs")]
    pub peer_stale_secs: u64,
    /// "two_round" (default), "flat" or "directory". A query may override it.
    #[serde(default)]
    pub retrieval: Retrieval,
    /// k-means clusters in this node's index; 0 = round(sqrt(number of chunks)).
    #[serde(default)]
    pub n_clusters: u32,
    /// Round 1: centroids each peer returns.
    #[serde(default = "default_centroids_per_peer")]
    pub centroids_per_peer: usize,
    /// Round 1: clusters kept over all peers.
    #[serde(default = "default_max_clusters")]
    pub max_clusters: usize,
    /// Round 1: clusters scoring below this are dropped; the best is always kept.
    #[serde(default = "default_min_centroid_score")]
    pub min_centroid_score: f64,
    #[serde(default)]
    pub select_by: SelectBy,
    /// Round 2: chunks fetched from each chosen cluster.
    #[serde(default = "default_chunks_per_cluster")]
    pub chunks_per_cluster: usize,
    /// Re-embed peers' chunks and use the recomputed scores, not the peers' own.
    #[serde(default = "default_true")]
    pub rescore: bool,
    /// Largest allowed |claimed - recomputed| score before a peer is flagged.
    #[serde(default = "default_score_tolerance")]
    pub score_tolerance: f64,
    /// Drop peer chunks whose proof fails (otherwise kept, marked "failed_proof").
    #[serde(default = "default_true")]
    pub drop_unverified: bool,
    /// Drop peer chunks proven against a root first seen during the query itself.
    #[serde(default)]
    pub require_prior_root: bool,
    /// EXPERIMENTS ONLY: make this node misbehave towards peers. "none" by default.
    #[serde(default)]
    pub adversary: Adversary,
    /// Directory mode (`src/rag/directory.rs`): serve this node's
    /// whole set of centroids to any allowed peer, and keep a verified copy of
    /// peers' centroids so queries can pick clusters locally. Off by default,
    /// because the directory reveals every topic this node holds.
    #[serde(default)]
    pub directory: bool,
    /// In directory mode, ask peers without a fresh directory entry with round 1.
    #[serde(default = "default_true")]
    pub directory_fallback: bool,
    /// Rerank the pooled chunks with a cross-encoder before keeping the best
    /// `final_k`. This is the default for queries; a query may override it.
    #[serde(default = "default_true")]
    pub rerank: bool,
    /// Cross-encoder the sidecar loads for reranking. Empty = none is loaded,
    /// and then `rerank` must be false.
    #[serde(default = "default_reranker_model")]
    pub reranker_model: String,
    /// How many of the best pooled chunks (by similarity) the reranker scores.
    #[serde(default = "default_rerank_candidates")]
    pub rerank_candidates: usize,
    /// Agentic RAG (`POST /rag/agent`), the `[rag.agent]` table. Off by default.
    #[serde(default)]
    pub agent: AgentConfig,
}

/// Where an agent's follow-up queries may be sent. Follow-ups are written
/// from the evidence found so far, which can include this node's own private
/// passages, so sending them to peers could leak that text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum FollowupsToPeers {
    /// To peers only if short enough and not copying a run of words from a
    /// local passage; otherwise the local index only.
    #[default]
    Filtered,
    /// Always to the peers the question went to.
    All,
    /// Never: follow-ups search the local index only.
    None,
}

/// Agentic RAG settings, the `[rag.agent]` table. Every key is optional.
///
/// In a config file this table must come after the last `[rag]` key: TOML
/// puts every key below a `[rag.agent]` header into this table.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AgentConfig {
    /// Serve `POST /rag/agent`. Needs `rag.generator = "ollama"`.
    pub enabled: bool,
    /// Ollama model for the agent's steps; empty = `rag.generator_model`.
    pub model: String,
    /// Search rounds per run, round 1 included (1..=10).
    pub max_rounds: usize,
    /// Planned queries kept in round 1 (0..=10; 0 = never plan).
    pub max_sub_queries: usize,
    /// New queries kept per reflection (1..=10).
    pub max_followups: usize,
    /// Searches per run, the question's own included (failed ones count).
    pub max_searches: usize,
    /// Calls to the language model per run, the answer's retry included.
    pub max_llm_calls: usize,
    /// Hard limit for one run, in seconds (at least twice
    /// `step_timeout_secs`: one step's worth for the plan, one kept back for
    /// the answer).
    pub deadline_secs: u64,
    /// Limit for each language-model step, in seconds (at least 5); also the
    /// time kept back for the answer.
    pub step_timeout_secs: u64,
    /// Runs at once; one more gets `429 agent_busy`.
    pub max_concurrent_runs: usize,
    /// Searches running at once within one run.
    pub search_concurrency: usize,
    /// Passages kept per search (that search's `final_k`, 1..=50).
    pub per_query_k: usize,
    /// Pool places kept for the question's own search (0..=`answer_k`).
    pub keep_question: usize,
    /// Pool places for the top passages of every other search.
    pub keep_per_query: usize,
    /// Passages in the evidence pool shown to reflect and answer (1..=50).
    pub answer_k: usize,
    /// Characters of one passage put in a prompt (at least 100).
    pub passage_chars: usize,
    /// Characters of passage text per prompt (at least `passage_chars`).
    pub context_chars: usize,
    /// Longest search query kept, in characters (at least 20).
    pub max_query_chars: usize,
    /// Longest follow-up sent to peers under `"filtered"` (at least 20).
    pub peer_query_chars: usize,
    /// Under `"filtered"`, a follow-up repeating this many consecutive words
    /// of a local passage stays local (at least 2).
    pub leak_run_words: usize,
    /// Where follow-up queries may go: "filtered", "all" or "none".
    pub followups_to_peers: FollowupsToPeers,
    /// Token limits per step (each at least 16).
    pub plan_tokens: u32,
    pub reflect_tokens: u32,
    pub answer_tokens: u32,
}

impl Default for AgentConfig {
    fn default() -> Self {
        AgentConfig {
            enabled: false,
            model: String::new(),
            max_rounds: 3,
            max_sub_queries: 3,
            max_followups: 2,
            max_searches: 8,
            max_llm_calls: 6,
            deadline_secs: 300,
            step_timeout_secs: 120,
            max_concurrent_runs: 1,
            search_concurrency: 2,
            per_query_k: 8,
            keep_question: 4,
            keep_per_query: 1,
            answer_k: 8,
            passage_chars: 1000,
            context_chars: 6000,
            max_query_chars: 300,
            peer_query_chars: 120,
            leak_run_words: 6,
            followups_to_peers: FollowupsToPeers::Filtered,
            plan_tokens: 256,
            reflect_tokens: 256,
            answer_tokens: 384,
        }
    }
}

impl AgentConfig {
    /// Check the settings. Only called when the agent is enabled, so a
    /// switched-off table never stops a node from starting.
    fn validate(&self, generator: &str) -> Result<(), BoxError> {
        if generator != "ollama" {
            return Err("rag.agent.enabled = true needs rag.generator = \"ollama\"".into());
        }
        let in_range = |name: &str, value: usize, low: usize, high: usize| -> Result<(), BoxError> {
            if value < low || value > high {
                return Err(format!("rag.agent.{} must be between {} and {}", name, low, high).into());
            }
            Ok(())
        };
        let at_least = |name: &str, value: u64, low: u64| -> Result<(), BoxError> {
            if value < low {
                return Err(format!("rag.agent.{} must be at least {}", name, low).into());
            }
            Ok(())
        };
        in_range("max_rounds", self.max_rounds, 1, 10)?;
        in_range("max_sub_queries", self.max_sub_queries, 0, 10)?;
        in_range("max_followups", self.max_followups, 1, 10)?;
        // The upper bounds below match what the sidecar accepts (rag/server.py),
        // so a config the node starts with never makes every step fail there.
        in_range("max_searches", self.max_searches, 1, 100)?;
        in_range("max_llm_calls", self.max_llm_calls, 1, 100)?;
        in_range("step_timeout_secs", self.step_timeout_secs as usize, 5, 3600)?;
        if self.model.chars().count() > 200 {
            return Err("rag.agent.model must be at most 200 characters".into());
        }
        // The answer step keeps step_timeout_secs of the deadline for itself,
        // so a shorter deadline leaves the plan step less than one step's
        // time, and none at all when the two are close (it is then skipped).
        // The 5 s on top are for the searches between the two steps.
        if self.deadline_secs < self.step_timeout_secs.saturating_mul(2).saturating_add(5) {
            return Err(format!(
                "rag.agent.deadline_secs ({}) must be at least 2 x rag.agent.step_timeout_secs ({}) + 5: \
                 the answer step keeps step_timeout_secs back, so a shorter deadline cuts short \
                 or skips the plan step",
                self.deadline_secs, self.step_timeout_secs
            ).into());
        }
        at_least("max_concurrent_runs", self.max_concurrent_runs as u64, 1)?;
        at_least("search_concurrency", self.search_concurrency as u64, 1)?;
        in_range("per_query_k", self.per_query_k, 1, 50)?;
        in_range("answer_k", self.answer_k, 1, 50)?;
        in_range("keep_question", self.keep_question, 0, self.answer_k)?;
        in_range("passage_chars", self.passage_chars, 100, 100_000)?;
        if self.context_chars < self.passage_chars {
            return Err("rag.agent.context_chars must be at least rag.agent.passage_chars".into());
        }
        in_range("context_chars", self.context_chars, 100, 1_000_000)?;
        in_range("max_query_chars", self.max_query_chars, 20, 10_000)?;
        at_least("peer_query_chars", self.peer_query_chars as u64, 20)?;
        at_least("leak_run_words", self.leak_run_words as u64, 2)?;
        in_range("plan_tokens", self.plan_tokens as usize, 16, 8192)?;
        in_range("reflect_tokens", self.reflect_tokens as usize, 16, 8192)?;
        in_range("answer_tokens", self.answer_tokens as usize, 16, 8192)?;
        Ok(())
    }
}

fn default_sidecar_port() -> u16 { 8600 }
fn default_rag_python() -> String { ".venv-rag/bin/python".to_string() }
fn default_embedding_model() -> String { "sentence-transformers/all-MiniLM-L6-v2".to_string() }
fn default_rag_k() -> usize { 5 }
fn default_peer_timeout_ms() -> u64 { 5000 }
fn default_max_message_bytes() -> usize { 1024 * 1024 }
fn default_generator() -> String { "ollama".to_string() }
fn default_generator_model() -> String { "qwen2.5:1.5b".to_string() }
fn default_generator_url() -> String { "http://127.0.0.1:11434".to_string() }
fn default_select_timeout_ms() -> u64 { 2000 }
fn default_root_refresh_secs() -> u64 { 60 }
fn default_peer_stale_secs() -> u64 { 180 }
fn default_centroids_per_peer() -> usize { 3 }
fn default_max_clusters() -> usize { 5 }
fn default_min_centroid_score() -> f64 { 0.2 }
fn default_chunks_per_cluster() -> usize { 3 }
fn default_score_tolerance() -> f64 { 0.01 }
fn default_reranker_model() -> String { "cross-encoder/ms-marco-MiniLM-L-6-v2".to_string() }
fn default_rerank_candidates() -> usize { 40 }

impl Default for RagConfig {
    fn default() -> Self {
        RagConfig {
            enabled: false,
            sidecar_port: default_sidecar_port(),
            spawn_sidecar: true,
            python: default_rag_python(),
            corpus_dir: None,
            embedding_model: default_embedding_model(),
            top_k: default_rag_k(),
            final_k: default_rag_k(),
            peer_timeout_ms: default_peer_timeout_ms(),
            max_message_bytes: default_max_message_bytes(),
            generator: default_generator(),
            generator_model: default_generator_model(),
            generator_url: default_generator_url(),
            select_timeout_ms: default_select_timeout_ms(),
            root_refresh_secs: default_root_refresh_secs(),
            peer_stale_secs: default_peer_stale_secs(),
            retrieval: Retrieval::default(),
            n_clusters: 0,
            centroids_per_peer: default_centroids_per_peer(),
            max_clusters: default_max_clusters(),
            min_centroid_score: default_min_centroid_score(),
            select_by: SelectBy::default(),
            chunks_per_cluster: default_chunks_per_cluster(),
            rescore: true,
            score_tolerance: default_score_tolerance(),
            drop_unverified: true,
            require_prior_root: false,
            adversary: Adversary::None,
            directory: false,
            directory_fallback: true,
            rerank: true,
            reranker_model: default_reranker_model(),
            rerank_candidates: default_rerank_candidates(),
            agent: AgentConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoggingConfig {
    pub level: String,
}

impl Config {
    pub fn load(path: &str) -> Result<Self, BoxError> {
        let content = fs::read_to_string(path)?;
        let config: Config = toml::from_str(&content)?;
        if !config.compression.sparsity.is_finite()
            || config.compression.sparsity <= 0.0
            || config.compression.sparsity > 1.0
        {
            return Err("compression.sparsity must be finite and in (0, 1]".into());
        }
        if config.compression.quantization != "symmetric_int8" {
            return Err("compression.quantization must be symmetric_int8".into());
        }
        if config.compression.max_payload_bytes == 0
            || config.compression.max_payload_bytes > 2000000000
        {
            return Err("compression.max_payload_bytes must be between 1 and 2000000000".into());
        }
        if config.compression.max_tensor_elements == 0 {
            return Err("compression.max_tensor_elements must be positive".into());
        }
        if config.rag.top_k == 0 || config.rag.final_k == 0 {
            return Err("rag.top_k and rag.final_k must be positive".into());
        }
        if config.rag.generator != "ollama" && config.rag.generator != "none" {
            return Err("rag.generator must be \"ollama\" or \"none\"".into());
        }
        if config.rag.select_timeout_ms == 0
            || config.rag.root_refresh_secs == 0
            || config.rag.peer_stale_secs == 0
        {
            return Err(
                "rag.select_timeout_ms, rag.root_refresh_secs and rag.peer_stale_secs must be positive".into()
            );
        }
        let rag = &config.rag;
        if rag.centroids_per_peer == 0 || rag.max_clusters == 0 || rag.chunks_per_cluster == 0 {
            return Err(
                "rag.centroids_per_peer, rag.max_clusters and rag.chunks_per_cluster must be positive".into()
            );
        }
        if !(0.0..=1.0).contains(&rag.min_centroid_score) {
            return Err("rag.min_centroid_score must be between 0 and 1".into());
        }
        if !rag.score_tolerance.is_finite() || rag.score_tolerance < 0.0 {
            return Err("rag.score_tolerance must be a non-negative number".into());
        }
        if rag.n_clusters > 64 {
            return Err("rag.n_clusters must be at most 64 (0 = automatic)".into());
        }
        if rag.retrieval == Retrieval::Directory && !rag.directory {
            return Err("rag.retrieval = \"directory\" needs rag.directory = true".into());
        }
        if rag.rerank && rag.reranker_model.trim().is_empty() {
            return Err("rag.rerank = true needs rag.reranker_model (or set rag.rerank = false)".into());
        }
        if rag.rerank_candidates == 0 {
            return Err("rag.rerank_candidates must be positive".into());
        }
        if rag.agent.enabled {
            rag.agent.validate(&rag.generator)?;
        }
        Ok(config)
    }

    pub fn save(&self, path: &str) -> Result<(), BoxError> {
        let content = toml::to_string_pretty(self)?;
        fs::write(path, content)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn agent(deadline_secs: u64, step_timeout_secs: u64) -> AgentConfig {
        AgentConfig { enabled: true, deadline_secs, step_timeout_secs, ..Default::default() }
    }

    #[test]
    fn the_agent_deadline_must_hold_two_step_timeouts() {
        // The defaults (300 s and 120 s) and exactly twice plus 5 s are fine.
        assert!(AgentConfig::default().validate("ollama").is_ok());
        assert!(agent(245, 120).validate("ollama").is_ok());
        assert!(agent(15, 5).validate("ollama").is_ok());

        // One second short, or a deadline equal to one step, is refused
        // with a message that names both keys.
        for (deadline, step) in [(244, 120), (120, 120), (10, 5)] {
            let error = agent(deadline, step).validate("ollama").unwrap_err().to_string();
            assert!(
                error.contains("rag.agent.deadline_secs") && error.contains("2 x rag.agent.step_timeout_secs"),
                "{}",
                error
            );
            assert!(error.contains(&format!("({})", deadline)) && error.contains(&format!("({})", step)), "{}", error);
            assert!(!error.contains("  ") && !error.contains('\r') && !error.contains('\n'), "{:?}", error);
        }

        // Twice a huge step timeout does not wrap round to a small number.
        assert!(agent(100, u64::MAX / 2 + 1).validate("ollama").is_err());
    }

    #[test]
    fn agent_limits_match_what_the_sidecar_accepts() {
        // Anything above the sidecar's own limits would make every step fail
        // there with a 422, so the node refuses it at startup instead.
        let too_big = [
            ("step_timeout_secs", AgentConfig { step_timeout_secs: 3601, deadline_secs: 8000, ..agent(300, 120) }),
            ("answer_tokens", AgentConfig { answer_tokens: 8193, ..agent(300, 120) }),
            ("max_query_chars", AgentConfig { max_query_chars: 10_001, ..agent(300, 120) }),
            ("passage_chars", AgentConfig { passage_chars: 100_001, context_chars: 200_000, ..agent(300, 120) }),
            ("context_chars", AgentConfig { context_chars: 1_000_001, ..agent(300, 120) }),
            ("max_searches", AgentConfig { max_searches: 101, ..agent(300, 120) }),
            ("model", AgentConfig { model: "m".repeat(201), ..agent(300, 120) }),
        ];
        for (key, config) in too_big {
            let error = config.validate("ollama").unwrap_err().to_string();
            assert!(error.contains(&format!("rag.agent.{}", key)), "{}: {}", key, error);
        }
        // The largest allowed values still pass.
        let largest = AgentConfig {
            step_timeout_secs: 3600,
            deadline_secs: 7205,
            answer_tokens: 8192,
            max_query_chars: 10_000,
            passage_chars: 100_000,
            context_chars: 1_000_000,
            max_searches: 100,
            ..agent(300, 120)
        };
        assert!(largest.validate("ollama").is_ok());
    }
}
