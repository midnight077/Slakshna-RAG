//! Agentic RAG (`POST /rag/agent`): a loop in which a language model plans
//! searches, looks at what came back, searches again for what is missing,
//! and answers with citations that may point only at passages this node has
//! verified.
//!
//! The loop, its budgets and every check run here, in the node. The language
//! model only fills in three small typed steps served by the sidecar
//! (`/agent/plan`, `/agent/reflect`, `/agent/answer`), and every search goes
//! through the normal pipeline (`RagService::retrieve`), so every peer
//! passage is proof-checked, re-scored and reranked exactly as for
//! `POST /rag/query`. The pure rules (query clean-up, evidence fusion,
//! citation checks) live in `evidence.rs`.
//!
//! The loop talks to the outside world only through the `AgentTools` trait:
//! `LiveTools` is the real implementation, and the tests at the bottom of
//! this file use a scripted fake.

use super::evidence::{self, Dropped, FuseLimits, Fused, Origin, SearchHits, Via};
use super::merkle::leaf_hash;
use super::retrieval::LOCAL;
use super::sidecar::{
    cut_chars, AgentPassage, AgentStepError, AnswerReply, AnswerRequest, PlanReply, PlanRequest,
    ReflectReply, ReflectRequest, StepCommon,
};
use super::{Chunk, PeerLink, PeerResult, QueryRequest, RagService, Retrieved, Scope};
use crate::config::{AgentConfig, FollowupsToPeers, Retrieval};
use crate::history::BoxError;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{info, warn};

/// Smallest timeout worth giving a plan or reflect step; below it the step
/// is skipped.
const MIN_STEP: Duration = Duration::from_secs(5);
/// Longest question accepted, the same as the sidecar's limit: the prompts
/// state the question twice, and a small model's context is soon full.
const MAX_QUESTION_CHARS: usize = 2_000;
/// Longest model reply or error text kept in the trace, in characters.
const TRACE_CHARS: usize = 2000;
/// Peer statuses that mean the peer was not asked at all.
const NOT_ASKED: &[&str] = &["skipped_stale", "refused", "no_directory"];

/// Run flags (`AgentResponse::flags`).
pub const FLAG_PLAN_FAILED: &str = "plan_failed";
pub const FLAG_SEARCH_FAILED: &str = "search_failed";
pub const FLAG_REFLECT_FAILED: &str = "reflect_failed";
pub const FLAG_ANSWER_FALLBACK: &str = "answer_fallback";
pub const FLAG_ANSWER_FAILED: &str = "answer_failed";
pub const FLAG_NO_EVIDENCE: &str = "no_evidence";
pub const FLAG_REJECTED_CITATIONS: &str = "rejected_citations";
pub const FLAG_MARKER_UNLISTED: &str = "explanation_marker_unlisted";
pub const FLAG_UNCITED_ANSWER: &str = "uncited_answer";
pub const FLAG_DEADLINE: &str = "deadline";
pub const FLAG_PROMPT_CUT: &str = "prompt_may_be_cut";
pub const FLAG_FOLLOWUP_KEPT_LOCAL: &str = "followup_kept_local";
pub const FLAG_FOLLOWUP_SKIPPED: &str = "followup_skipped";
pub const FLAG_DROPPED_REFUSED_PEER: &str = "dropped_refused_peer";

/// Body of `POST /rag/agent`. Only `question` is required; the limits can
/// only lower this node's `[rag.agent]` settings, never raise them.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AgentRequest {
    pub question: String,
    /// Which indexes the searches use, as for `/rag/query`.
    #[serde(default)]
    pub scope: Scope,
    /// "two_round", "flat" or "directory" (needs `[rag] directory = true`).
    #[serde(default)]
    pub retrieval: Option<Retrieval>,
    /// Rerank each search's passages; `true` needs `[rag] reranker_model`.
    #[serde(default)]
    pub rerank: Option<bool>,
    /// Chunks asked from this node's index per search (1..=50).
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Passages kept per search (1..=`[rag.agent] per_query_k`).
    #[serde(default)]
    pub per_query_k: Option<usize>,
    /// Passages in the evidence pool (1..=`[rag.agent] answer_k`).
    #[serde(default)]
    pub answer_k: Option<usize>,
    /// Search rounds (1..=`[rag.agent] max_rounds`).
    #[serde(default)]
    pub max_rounds: Option<usize>,
    /// `false`: round 1 searches only the question. Default true.
    #[serde(default)]
    pub plan: Option<bool>,
    /// `false`: return the evidence only, with no answer step. Default true.
    #[serde(default)]
    pub answer: Option<bool>,
}

/// Why `POST /rag/agent` gave no response; `code` and `http_status` become
/// the JSON error body and status.
#[derive(Debug, Clone, PartialEq)]
pub enum AgentError {
    /// `[rag.agent] enabled` is false.
    Disabled,
    /// Already running `max_concurrent_runs` runs.
    Busy,
    EmptyQuestion,
    /// A request limit out of range.
    BadRequest(String),
    DirectoryDisabled,
    RerankerDisabled,
    /// The question's own search failed, as `/rag/query` would have.
    Failed(String),
}

impl AgentError {
    /// The `error` code of the JSON error body.
    pub fn code(&self) -> &'static str {
        match self {
            AgentError::Disabled => "agent_disabled",
            AgentError::Busy => "agent_busy",
            AgentError::EmptyQuestion => "empty_question",
            AgentError::BadRequest(_) => "bad_request",
            AgentError::DirectoryDisabled => "directory_disabled",
            AgentError::RerankerDisabled => "reranker_disabled",
            AgentError::Failed(_) => "agent_failed",
        }
    }

    /// The HTTP status to answer with.
    pub fn http_status(&self) -> u16 {
        match self {
            AgentError::Disabled => 409,
            AgentError::Busy => 429,
            AgentError::Failed(_) => 502,
            _ => 400,
        }
    }
}

impl std::fmt::Display for AgentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AgentError::Disabled => write!(
                f,
                "the agent is not enabled on this node ([rag.agent] enabled = true)"
            ),
            AgentError::Busy => write!(f, "another agent run is in progress; try again later"),
            AgentError::EmptyQuestion => write!(f, "question must not be empty"),
            AgentError::BadRequest(message) => write!(f, "{}", message),
            AgentError::DirectoryDisabled => write!(
                f,
                "retrieval \"directory\" needs [rag] directory = true on this node"
            ),
            AgentError::RerankerDisabled => write!(
                f,
                "\"rerank\": true needs [rag] reranker_model on this node"
            ),
            AgentError::Failed(message) => {
                write!(f, "the question's own search failed: {}", message)
            }
        }
    }
}

impl std::error::Error for AgentError {}

/// The settings of one run: `[rag.agent]` with the request's overrides.
#[derive(Debug, Clone)]
pub struct AgentSettings {
    pub scope: Scope,
    pub retrieval: Option<Retrieval>,
    pub rerank: Option<bool>,
    pub top_k: Option<usize>,
    pub per_query_k: usize,
    pub answer_k: usize,
    pub max_rounds: usize,
    /// Run the plan step in round 1.
    pub plan: bool,
    /// Run the answer step at the end.
    pub answer: bool,
    pub max_sub_queries: usize,
    pub max_followups: usize,
    pub max_searches: usize,
    pub max_llm_calls: usize,
    /// Hard limit for the whole run.
    pub deadline: Duration,
    /// Limit for each language-model step; also the time kept for the answer.
    pub step_timeout: Duration,
    pub search_concurrency: usize,
    pub keep_question: usize,
    pub keep_per_query: usize,
    pub passage_chars: usize,
    pub context_chars: usize,
    pub max_query_chars: usize,
    pub peer_query_chars: usize,
    pub leak_run_words: usize,
    pub followups_to_peers: FollowupsToPeers,
    /// Ollama model for the steps; none = the sidecar's generator model.
    pub model: Option<String>,
    pub plan_tokens: u32,
    pub reflect_tokens: u32,
    pub answer_tokens: u32,
}

impl AgentSettings {
    /// Combine the node's `[rag.agent]` settings with a request. A request
    /// may lower `per_query_k`, `answer_k` and `max_rounds`, never raise
    /// them; anything out of range is a `BadRequest`.
    pub fn resolve(config: &AgentConfig, request: &AgentRequest) -> Result<Self, AgentError> {
        let lowered = |name: &str, value: Option<usize>, limit: usize| match value {
            None => Ok(limit),
            Some(value) if (1..=limit).contains(&value) => Ok(value),
            Some(_) => Err(AgentError::BadRequest(format!(
                "{} must be between 1 and {} (this node's [rag.agent] {})",
                name, limit, name
            ))),
        };
        let per_query_k = lowered("per_query_k", request.per_query_k, config.per_query_k)?;
        let answer_k = lowered("answer_k", request.answer_k, config.answer_k)?;
        let max_rounds = lowered("max_rounds", request.max_rounds, config.max_rounds)?;
        if request
            .top_k
            .is_some_and(|top_k| !(1..=50).contains(&top_k))
        {
            return Err(AgentError::BadRequest(
                "top_k must be between 1 and 50".to_string(),
            ));
        }
        let model = Some(config.model.trim())
            .filter(|model| !model.is_empty())
            .map(str::to_string);
        Ok(AgentSettings {
            scope: request.scope,
            retrieval: request.retrieval,
            rerank: request.rerank,
            top_k: request.top_k,
            per_query_k,
            answer_k,
            max_rounds,
            plan: request.plan.unwrap_or(true),
            answer: request.answer.unwrap_or(true),
            max_sub_queries: config.max_sub_queries,
            max_followups: config.max_followups,
            max_searches: config.max_searches,
            max_llm_calls: config.max_llm_calls,
            deadline: Duration::from_secs(config.deadline_secs),
            step_timeout: Duration::from_secs(config.step_timeout_secs),
            search_concurrency: config.search_concurrency.max(1),
            // A request may shrink the pool below the question's share.
            keep_question: config.keep_question.min(answer_k),
            keep_per_query: config.keep_per_query,
            passage_chars: config.passage_chars,
            context_chars: config.context_chars,
            max_query_chars: config.max_query_chars,
            peer_query_chars: config.peer_query_chars,
            leak_run_words: config.leak_run_words,
            followups_to_peers: config.followups_to_peers,
            model,
            plan_tokens: config.plan_tokens,
            reflect_tokens: config.reflect_tokens,
            answer_tokens: config.answer_tokens,
        })
    }
}

/// Reply of `POST /rag/agent`.
#[derive(Debug, Clone, Serialize)]
pub struct AgentResponse {
    pub run_id: String,
    /// Empty when `answer` was false, nothing was found, or the step failed.
    pub answer: String,
    pub explanation: String,
    /// Only passages that were shown to the model and that it listed.
    pub citations: Vec<Citation>,
    /// The numbered evidence pool the answer step was given, in the order
    /// it was filled (the question's passages, then coverage, then the rest
    /// by fused score).
    pub contexts: Vec<AgentContext>,
    pub stopped: StopReason,
    /// Search rounds run, round 1 included.
    pub rounds: usize,
    pub flags: Vec<String>,
    pub usage: Usage,
    pub timings_ms: AgentTimings,
    pub trace: Trace,
}

/// One valid citation, with what this node actually checked about it.
#[derive(Debug, Clone, Serialize)]
pub struct Citation {
    /// The passage's number in `contexts`.
    pub n: usize,
    pub chunk_id: String,
    /// The key that signed the root the passage was proven against (this
    /// node's own for a local passage).
    pub endpoint_id: Option<String>,
    pub root_version: Option<u64>,
    /// The passage's Merkle leaf, hex: anyone can re-ask the holder for its
    /// proof and check it against the root signed by `endpoint_id`.
    pub leaf_hash: String,
    /// "local", "verified" or "verified_new_root".
    pub verification: Option<String>,
    /// Claimed by the holder; no proof covers it.
    pub node_id: Option<String>,
    /// Claimed by the holder; no proof covers it.
    pub source: String,
}

/// One passage of the pool: every `Chunk` field plus its place in the run.
#[derive(Debug, Clone, Serialize)]
pub struct AgentContext {
    /// Its number in the prompts (1 = first).
    pub n: usize,
    /// The holder's label in prompts: "local", "peer-1", "peer-2", …
    pub label: String,
    /// Whether it fitted in the answer step's prompt.
    pub shown: bool,
    pub via: Via,
    pub rrf_score: f64,
    /// Indexes into `trace.searches` of the searches that found it.
    pub found_by: Vec<usize>,
    /// The round that first found it.
    pub first_round: usize,
    #[serde(flatten)]
    pub chunk: Chunk,
}

/// Why the search loop stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    Sufficient,
    MaxRounds,
    NoNewQueries,
    SearchBudget,
    LlmBudget,
    Deadline,
    ReflectFailed,
}

impl StopReason {
    /// The name used in JSON and in the log.
    pub fn as_str(&self) -> &'static str {
        match self {
            StopReason::Sufficient => "sufficient",
            StopReason::MaxRounds => "max_rounds",
            StopReason::NoNewQueries => "no_new_queries",
            StopReason::SearchBudget => "search_budget",
            StopReason::LlmBudget => "llm_budget",
            StopReason::Deadline => "deadline",
            StopReason::ReflectFailed => "reflect_failed",
        }
    }
}

/// What a run used.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Usage {
    /// Calls to the language model, the answer's retry included.
    pub llm_calls: usize,
    /// Tokens in and out, as Ollama counts them.
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    /// Searches run (failed ones included, skipped ones not).
    pub searches: usize,
    pub search_failures: usize,
    /// JSON bytes sent to and received from peers over every search.
    pub bytes_sent: u64,
    pub bytes_received: u64,
}

/// Time spent per phase, in milliseconds.
#[derive(Debug, Clone, Default, Serialize)]
pub struct AgentTimings {
    pub plan: u64,
    /// Wall-clock time of the search rounds (searches in one round overlap).
    pub search: u64,
    pub reflect: u64,
    pub answer: u64,
    pub total: u64,
}

/// Everything the run did, step by step.
#[derive(Debug, Clone, Serialize)]
pub struct Trace {
    pub plan: PlanTrace,
    pub searches: Vec<SearchTrace>,
    pub reflections: Vec<ReflectionTrace>,
    /// Null when the request had `"answer": false`.
    pub answer: Option<AnswerTrace>,
}

/// How a plan or reflect step went.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum StepStatus {
    Ok,
    /// The model answered, but not usably.
    Invalid,
    /// The call itself failed.
    Failed,
    /// Not run (switched off, budget or deadline).
    Skipped,
}

/// The plan step.
#[derive(Debug, Clone, Serialize)]
pub struct PlanTrace {
    pub status: StepStatus,
    /// The kind of question the plan saw ("bridge", "comparison" or
    /// "other"); null unless the step was ok and the sidecar said.
    #[serde(rename = "type")]
    pub plan_type: Option<String>,
    /// The planned queries kept, after clean-up.
    pub sub_queries: Vec<String>,
    pub dropped: Vec<Dropped>,
    pub error: Option<String>,
    /// The model's reply, only when the step was invalid.
    pub raw: Option<String>,
    pub ms: u64,
}

impl PlanTrace {
    fn skipped() -> Self {
        PlanTrace {
            status: StepStatus::Skipped,
            plan_type: None,
            sub_queries: Vec::new(),
            dropped: Vec::new(),
            error: None,
            raw: None,
            ms: 0,
        }
    }
}

/// How one search went.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchStatus {
    Ok,
    Failed,
    /// Not run: a follow-up that may not go to peers, with `scope: "peers"`.
    Skipped,
}

/// Why a follow-up did not go where the request's scope said.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ScopeReason {
    /// It repeats a run of words from one of this node's own passages.
    LocalText,
    /// Longer than `peer_query_chars`.
    TooLong,
    /// `followups_to_peers = "none"`.
    FollowupsNone,
}

/// One peer's part in one search.
#[derive(Debug, Clone, Serialize)]
pub struct PeerTrace {
    pub endpoint_id: String,
    pub status: String,
    /// Chunks kept from this peer.
    pub chunks: usize,
}

/// One search.
#[derive(Debug, Clone, Serialize)]
pub struct SearchTrace {
    pub index: usize,
    pub round: usize,
    pub origin: Origin,
    pub query: String,
    pub scope: Scope,
    pub scope_reason: Option<ScopeReason>,
    pub status: SearchStatus,
    /// Chunk ids kept, best first.
    pub chunks: Vec<String>,
    pub peers: Vec<PeerTrace>,
    pub peers_asked: usize,
    pub peers_ok: usize,
    pub peers_skipped: usize,
    /// True when the search failed after it may have contacted peers: the
    /// peer and byte counts here (and in `usage`) then miss that traffic.
    pub peers_unknown: bool,
    pub bytes_sent: u64,
    pub bytes_received: u64,
    /// The reranker that ordered the chunks, or none (similarity order).
    pub reranker: Option<String>,
    /// The search's own flags and its peers' flags (e.g. "score_mismatch").
    pub flags: Vec<String>,
    pub error: Option<String>,
    pub ms: u64,
}

/// One reflect step.
#[derive(Debug, Clone, Serialize)]
pub struct ReflectionTrace {
    /// The round whose results it looked at.
    pub round: usize,
    pub status: StepStatus,
    /// The model's short answer from the passages so far, written before it
    /// decided; empty unless the step was ok.
    pub found: String,
    /// Null unless the step was ok.
    pub sufficient: Option<bool>,
    pub missing: String,
    /// The follow-ups kept, after clean-up.
    pub next_queries: Vec<String>,
    pub dropped: Vec<Dropped>,
    /// How many passages fitted in the prompt.
    pub shown: usize,
    /// The chunk ids of the passages shown, in pool order (empty unless the
    /// step got a reply), so a reflection's decision can be checked against
    /// exactly what it saw.
    pub pool: Vec<String>,
    pub error: Option<String>,
    pub raw: Option<String>,
    pub ms: u64,
}

/// How the answer step went.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AnswerStatus {
    Ok,
    /// Answered by the schema-free second try.
    Fallback,
    Invalid,
    Failed,
    /// Not run: no evidence.
    Skipped,
}

/// The answer step.
#[derive(Debug, Clone, Serialize)]
pub struct AnswerTrace {
    pub status: AnswerStatus,
    /// "structured" or "free_text"; null when there was no usable reply.
    pub mode: Option<String>,
    /// Calls to the model this step made.
    pub attempts: u32,
    /// How many passages fitted in the prompt.
    pub shown: usize,
    /// Cited numbers that were not shown to the model, so not used.
    pub rejected_citations: Vec<i64>,
    /// `[n]` markers in the explanation that the citation list lacks.
    pub unlisted_markers: Vec<i64>,
    pub error: Option<String>,
    pub raw: Option<String>,
    pub ms: u64,
}

impl AnswerTrace {
    fn new(status: AnswerStatus) -> Self {
        AnswerTrace {
            status,
            mode: None,
            attempts: 0,
            shown: 0,
            rejected_citations: Vec::new(),
            unlisted_markers: Vec::new(),
            error: None,
            raw: None,
            ms: 0,
        }
    }
}

/// What the loop needs from the outside world. `LiveTools` is the real one.
///
/// Every method returns a `Send` future, so a run can be awaited inside an
/// HTTP handler.
pub trait AgentTools {
    /// Run one search through the normal retrieval pipeline.
    fn search(
        &self,
        query: String,
        scope: Scope,
    ) -> impl Future<Output = Result<Retrieved, BoxError>> + Send;

    /// The plan step.
    fn plan(
        &self,
        request: PlanRequest,
    ) -> impl Future<Output = Result<PlanReply, AgentStepError>> + Send;

    /// The reflect step.
    fn reflect(
        &self,
        request: ReflectRequest,
    ) -> impl Future<Output = Result<ReflectReply, AgentStepError>> + Send;

    /// The answer step.
    fn answer(
        &self,
        request: AnswerRequest,
    ) -> impl Future<Output = Result<AnswerReply, AgentStepError>> + Send;

    /// EndpointIds (hex) of the run's peers caught equivocating so far;
    /// their passages are dropped before the answer.
    fn refused_peers(&self) -> HashSet<String>;
}

/// One search the loop decided to make.
struct Job {
    query: String,
    origin: Origin,
    round: usize,
    scope: Scope,
    scope_reason: Option<ScopeReason>,
    /// Recorded in the trace but not run.
    skip: bool,
}

impl Job {
    fn new(query: String, origin: Origin, round: usize, scope: Scope) -> Self {
        Job {
            query,
            origin,
            round,
            scope,
            scope_reason: None,
            skip: false,
        }
    }
}

/// A search and the passages it kept.
struct SearchRecord {
    trace: SearchTrace,
    chunks: Vec<Chunk>,
}

/// A pool passage with its number and holder label.
struct Numbered {
    n: usize,
    label: String,
    passage: Fused,
}

/// What a reflect step decided.
enum Reflection {
    Sufficient,
    Failed,
    /// Follow-up queries kept after clean-up (possibly none).
    Next(Vec<String>),
}

/// What the answer step produced, after the citation check.
#[derive(Default)]
struct Answered {
    answer: String,
    explanation: String,
    /// Valid citation numbers, in the order cited.
    citations: Vec<usize>,
    /// Passage numbers placed in the prompt.
    shown: HashSet<usize>,
}

fn is_local(chunk: &Chunk) -> bool {
    chunk.verification.as_deref() == Some(LOCAL)
}

/// The error text kept in the trace: the HTTP status, if any, and the
/// sidecar's detail.
fn step_error_text(error: &AgentStepError) -> String {
    match error.status {
        Some(status) => format!("HTTP {}: {}", status, error.detail),
        None => error.detail.clone(),
    }
}

/// Log a failed step: route and status only, never the sidecar's text.
fn log_step_failure(error: &AgentStepError) {
    warn!("⚠️ Agent step failed: {}", error);
}

/// Log an unusable model reply: route only.
fn log_step_invalid(route: &str) {
    warn!("⚠️ Agent step {} gave an unusable reply", route);
}

/// The state of one run.
struct Run<'a, T> {
    tools: &'a T,
    settings: &'a AgentSettings,
    question: &'a str,
    started: Instant,
    searches: Vec<SearchRecord>,
    plan: PlanTrace,
    reflections: Vec<ReflectionTrace>,
    flags: Vec<String>,
    usage: Usage,
    timings: AgentTimings,
    /// Holder EndpointId to its "peer-N" label, in order of first appearance.
    labels: HashMap<String, String>,
}

impl<'a, T: AgentTools + Sync> Run<'a, T> {
    fn new(tools: &'a T, settings: &'a AgentSettings, question: &'a str) -> Self {
        Run {
            tools,
            settings,
            question,
            started: Instant::now(),
            searches: Vec::new(),
            plan: PlanTrace::skipped(),
            reflections: Vec::new(),
            flags: Vec::new(),
            usage: Usage::default(),
            timings: AgentTimings::default(),
            labels: HashMap::new(),
        }
    }

    /// Raise a run flag (once).
    fn flag(&mut self, flag: &str) {
        if !self.flags.iter().any(|f| f == flag) {
            self.flags.push(flag.to_string());
        }
    }

    fn time_left(&self) -> Duration {
        self.settings
            .deadline
            .saturating_sub(self.started.elapsed())
    }

    /// Time kept back for the answer step.
    fn answer_reserve(&self) -> Duration {
        if self.settings.answer {
            self.settings.step_timeout
        } else {
            Duration::ZERO
        }
    }

    /// The timeout a plan or reflect step would get now, or none if that is
    /// under `MIN_STEP` (the deadline is too close).
    fn step_timeout_now(&self) -> Option<Duration> {
        let room = self.time_left().saturating_sub(self.answer_reserve());
        Some(self.settings.step_timeout.min(room)).filter(|timeout| *timeout >= MIN_STEP)
    }

    /// Whether one more plan or reflect call leaves a call for the answer.
    fn llm_call_allowed(&self) -> bool {
        let reserved = usize::from(self.settings.answer);
        self.usage.llm_calls + 1 + reserved <= self.settings.max_llm_calls
    }

    /// Every query recorded so far, the question first.
    fn searched_queries(&self) -> Vec<String> {
        self.searches
            .iter()
            .map(|search| search.trace.query.clone())
            .collect()
    }

    /// Count a step's tokens, and pass on a warning that its prompt was cut.
    fn add_tokens(&mut self, common: &StepCommon) {
        if common.prompt_cut {
            self.flag(FLAG_PROMPT_CUT);
        }
        self.usage.prompt_tokens += common.prompt_tokens;
        self.usage.output_tokens += common.output_tokens;
    }

    /// Round 1's extra queries from the plan step (none if it is off, out of
    /// budget, too close to the deadline, or failed).
    async fn plan_step(&mut self) -> Vec<String> {
        let settings = self.settings;
        let max_queries = settings
            .max_sub_queries
            .min(settings.max_searches.saturating_sub(1));
        if !settings.plan || max_queries == 0 || !self.llm_call_allowed() {
            return Vec::new();
        }
        let Some(timeout) = self.step_timeout_now() else {
            self.flag(FLAG_DEADLINE);
            return Vec::new();
        };

        let started = Instant::now();
        let request = PlanRequest {
            question: self.question.to_string(),
            max_queries,
            max_query_chars: settings.max_query_chars,
            model: settings.model.clone(),
            max_tokens: settings.plan_tokens,
            timeout_secs: timeout.as_secs_f64(),
        };
        let reply = self.tools.plan(request).await;
        self.usage.llm_calls += 1;
        let mut trace = PlanTrace::skipped();
        let mut kept = Vec::new();
        match reply {
            Err(error) => {
                log_step_failure(&error);
                trace.status = StepStatus::Failed;
                trace.error = Some(step_error_text(&error));
                self.flag(FLAG_PLAN_FAILED);
            }
            Ok(reply) if !reply.common.ok => {
                log_step_invalid("/agent/plan");
                self.add_tokens(&reply.common);
                trace.status = StepStatus::Invalid;
                trace.error = reply.common.error;
                trace.raw = Some(cut_chars(reply.common.raw, TRACE_CHARS));
                self.flag(FLAG_PLAN_FAILED);
            }
            Ok(reply) => {
                self.add_tokens(&reply.common);
                let searched = [self.question.to_string()];
                let (queries, dropped) = evidence::clean_queries(
                    &reply.sub_queries,
                    &searched,
                    max_queries,
                    settings.max_query_chars,
                );
                trace.status = StepStatus::Ok;
                trace.plan_type = reply
                    .plan_type
                    .map(|kind| kind.trim().to_string())
                    .filter(|kind| !kind.is_empty());
                trace.sub_queries = queries.clone();
                trace.dropped = dropped;
                kept = queries;
            }
        }
        trace.ms = started.elapsed().as_millis() as u64;
        self.timings.plan += trace.ms;
        self.plan = trace;
        kept
    }

    /// Run one round's searches, at most `search_concurrency` at a time, and
    /// record every one (skipped ones too) in order.
    async fn run_round(&mut self, jobs: Vec<Job>) {
        let started = Instant::now();
        let tools = self.tools;
        // Every search but the question's own must end before the time kept
        // for the answer begins; the question's search runs like a plain
        // `/rag/query` would. This is one moment for the whole round, so
        // searches waiting for their turn do not each get the full time.
        let round_end = started + self.time_left().saturating_sub(self.answer_reserve());
        let runnable: Vec<(String, Scope, bool)> = jobs
            .iter()
            .filter(|job| !job.skip)
            .map(|job| (job.query.clone(), job.scope, job.origin != Origin::Question))
            .collect();
        // `buffered` keeps the results in the order of `runnable`.
        let mut results = futures::stream::iter(runnable)
            .map(move |(query, scope, limited)| async move {
                let started = Instant::now();
                let found = if limited {
                    let left = round_end.saturating_duration_since(started);
                    if left.is_zero() {
                        Err("search not started: the run's deadline was reached".into())
                    } else {
                        match tokio::time::timeout(left, tools.search(query, scope)).await {
                            Ok(found) => found,
                            Err(_) => Err("search stopped at the run's deadline".into()),
                        }
                    }
                } else {
                    tools.search(query, scope).await
                };
                (found, started.elapsed().as_millis() as u64)
            })
            .buffered(self.settings.search_concurrency)
            .collect::<Vec<_>>()
            .await
            .into_iter();

        for job in jobs {
            let mut trace = SearchTrace {
                index: self.searches.len(),
                round: job.round,
                origin: job.origin,
                query: job.query,
                scope: job.scope,
                scope_reason: job.scope_reason,
                status: SearchStatus::Skipped,
                chunks: Vec::new(),
                peers: Vec::new(),
                peers_asked: 0,
                peers_ok: 0,
                peers_skipped: 0,
                peers_unknown: false,
                bytes_sent: 0,
                bytes_received: 0,
                reranker: None,
                flags: Vec::new(),
                error: None,
                ms: 0,
            };
            let mut chunks = Vec::new();
            if !job.skip {
                let (found, ms) = results.next().expect("one result per search run");
                trace.ms = ms;
                self.usage.searches += 1;
                match found {
                    Ok(found) => chunks = self.record_found(&mut trace, found),
                    Err(error) => {
                        trace.status = SearchStatus::Failed;
                        trace.error = Some(error.to_string());
                        // The query may have reached peers before the search
                        // failed, so this must not read as "nobody was asked".
                        trace.peers_unknown = job.scope != Scope::Local;
                        self.usage.search_failures += 1;
                        // A failed question search fails the whole run instead.
                        if job.origin != Origin::Question {
                            self.flag(FLAG_SEARCH_FAILED);
                        }
                    }
                }
            }
            self.searches.push(SearchRecord { trace, chunks });
        }
        self.timings.search += started.elapsed().as_millis() as u64;
    }

    /// Fill a search's trace from what it found, and return its passages.
    fn record_found(&mut self, trace: &mut SearchTrace, found: Retrieved) -> Vec<Chunk> {
        trace.status = SearchStatus::Ok;
        trace.chunks = found.contexts.iter().map(|c| c.chunk_id.clone()).collect();
        trace.reranker = found.reranker;
        for flag in &found.flags {
            // Whole-query flags (e.g. "rerank_failed") are run flags too.
            self.flag(flag);
            push_once(&mut trace.flags, flag);
        }
        for peer in &found.peers {
            let skipped = NOT_ASKED.contains(&peer.status.as_str());
            trace.peers_skipped += usize::from(skipped);
            trace.peers_asked += usize::from(!skipped);
            trace.peers_ok += usize::from(peer.status == "ok");
            trace.bytes_sent += peer.bytes_sent;
            trace.bytes_received += peer.bytes_received;
            for flag in &peer.flags {
                push_once(&mut trace.flags, flag);
            }
            trace.peers.push(PeerTrace {
                endpoint_id: peer.endpoint_id.clone(),
                status: peer.status.clone(),
                chunks: peer.chunks,
            });
        }
        self.usage.bytes_sent += trace.bytes_sent;
        self.usage.bytes_received += trace.bytes_received;
        found.contexts
    }

    /// The error of the question's own search, if it failed.
    fn question_failure(&self) -> Option<String> {
        self.searches
            .first()
            .filter(|search| search.trace.status == SearchStatus::Failed)
            .map(|search| search.trace.error.clone().unwrap_or_default())
    }

    /// Fuse every successful search into the evidence pool, leaving out
    /// passages held by `refused` peers.
    fn fused(&self, refused: &HashSet<String>) -> Vec<Fused> {
        let kept: Vec<Vec<Chunk>> = self
            .searches
            .iter()
            .map(|search| {
                search
                    .chunks
                    .iter()
                    .filter(|chunk| !held_by(chunk, refused))
                    .cloned()
                    .collect()
            })
            .collect();
        let hits: Vec<SearchHits> = self
            .searches
            .iter()
            .zip(&kept)
            .filter(|(search, _)| search.trace.status == SearchStatus::Ok)
            .map(|(search, chunks)| SearchHits {
                index: search.trace.index,
                round: search.trace.round,
                origin: search.trace.origin,
                chunks,
            })
            .collect();
        let limits = FuseLimits {
            answer_k: self.settings.answer_k,
            keep_question: self.settings.keep_question,
            keep_per_query: self.settings.keep_per_query,
        };
        evidence::fuse(&hits, limits)
    }

    /// Number a pool 1…n in the order `evidence::fuse` filled it, and label
    /// each passage's holder: "local", or "peer-1", "peer-2", … in order of
    /// first appearance in the run. A label never changes once given.
    fn number(&mut self, pool: Vec<Fused>) -> Vec<Numbered> {
        let mut numbered = Vec::with_capacity(pool.len());
        for (i, passage) in pool.into_iter().enumerate() {
            let label = if is_local(&passage.chunk) {
                LOCAL.to_string()
            } else {
                let holder = holder_of(&passage.chunk);
                let next = format!("peer-{}", self.labels.len() + 1);
                self.labels.entry(holder).or_insert(next).clone()
            };
            numbered.push(Numbered {
                n: i + 1,
                label,
                passage,
            });
        }
        numbered
    }

    /// Ask whether the pool answers the question, and what to search next.
    async fn reflect_step(
        &mut self,
        round: usize,
        pool: &[Numbered],
        timeout: Duration,
    ) -> Reflection {
        let settings = self.settings;
        let started = Instant::now();
        let searched = self.searched_queries();
        let room = settings.max_searches.saturating_sub(self.usage.searches);
        let max_queries = settings.max_followups.min(room);
        let request = ReflectRequest {
            question: self.question.to_string(),
            passages: passages(pool),
            searched: searched.clone(),
            max_queries,
            max_query_chars: settings.max_query_chars,
            passage_chars: settings.passage_chars,
            context_chars: settings.context_chars,
            model: settings.model.clone(),
            max_tokens: settings.reflect_tokens,
            timeout_secs: timeout.as_secs_f64(),
        };
        let reply = self.tools.reflect(request).await;
        self.usage.llm_calls += 1;
        let mut trace = ReflectionTrace {
            round,
            status: StepStatus::Failed,
            found: String::new(),
            sufficient: None,
            missing: String::new(),
            next_queries: Vec::new(),
            dropped: Vec::new(),
            shown: 0,
            pool: Vec::new(),
            error: None,
            raw: None,
            ms: 0,
        };
        let outcome = match reply {
            Err(error) => {
                log_step_failure(&error);
                trace.error = Some(step_error_text(&error));
                self.flag(FLAG_REFLECT_FAILED);
                Reflection::Failed
            }
            // The content fields of an unusable reply must not be read.
            Ok(reply) if !reply.common.ok => {
                log_step_invalid("/agent/reflect");
                self.add_tokens(&reply.common);
                trace.status = StepStatus::Invalid;
                trace.error = reply.common.error;
                trace.raw = Some(cut_chars(reply.common.raw, TRACE_CHARS));
                (trace.shown, trace.pool) = shown_chunks(&reply.shown, pool);
                self.flag(FLAG_REFLECT_FAILED);
                Reflection::Failed
            }
            Ok(reply) => {
                self.add_tokens(&reply.common);
                trace.status = StepStatus::Ok;
                trace.found = reply.found.unwrap_or_default();
                trace.sufficient = Some(reply.sufficient);
                trace.missing = reply.missing;
                (trace.shown, trace.pool) = shown_chunks(&reply.shown, pool);
                if reply.sufficient {
                    Reflection::Sufficient
                } else {
                    let (kept, dropped) = evidence::clean_queries(
                        &reply.next_queries,
                        &searched,
                        max_queries,
                        settings.max_query_chars,
                    );
                    trace.next_queries = kept.clone();
                    trace.dropped = dropped;
                    Reflection::Next(kept)
                }
            }
        };
        trace.ms = started.elapsed().as_millis() as u64;
        self.timings.reflect += trace.ms;
        self.reflections.push(trace);
        outcome
    }

    /// Where a follow-up may go, and why if not where the request's scope
    /// said. Follow-ups are written from the evidence, which can include this
    /// node's private passages, so under "filtered" a long one, or one that
    /// copies local text, stays local.
    fn followup_restriction(
        &self,
        query: &str,
        local_texts: &[&str],
        public_texts: &[&str],
    ) -> Option<ScopeReason> {
        let settings = self.settings;
        if settings.scope == Scope::Local {
            return None; // it stays here anyway
        }
        match settings.followups_to_peers {
            FollowupsToPeers::All => None,
            FollowupsToPeers::None => Some(ScopeReason::FollowupsNone),
            FollowupsToPeers::Filtered => {
                if query.chars().count() > settings.peer_query_chars {
                    Some(ScopeReason::TooLong)
                } else if evidence::copies_local_text(
                    query,
                    local_texts,
                    public_texts,
                    settings.leak_run_words,
                ) {
                    Some(ScopeReason::LocalText)
                } else {
                    None
                }
            }
        }
    }

    /// The searches for a round of follow-ups, each with its scope.
    fn followup_jobs(&mut self, queries: Vec<String>, round: usize) -> Vec<Job> {
        // Compare with every passage found in the run, not only the current
        // pool: text from a passage that has left the pool can still reach
        // the model through the list of queries already searched. Text that a
        // peer returned is no secret to peers, even if this node holds it too.
        let found = || self.searches.iter().flat_map(|search| &search.chunks);
        let local_texts: Vec<&str> = found()
            .filter(|chunk| is_local(chunk))
            .map(|chunk| chunk.text.as_str())
            .collect();
        let mut public_texts: Vec<&str> = vec![self.question];
        public_texts.extend(
            found()
                .filter(|chunk| !is_local(chunk))
                .map(|chunk| chunk.text.as_str()),
        );
        let mut skipped = false;
        let mut kept_local = false;
        let scope = self.settings.scope;
        let mut jobs = Vec::with_capacity(queries.len());
        for query in queries {
            let restriction = self.followup_restriction(&query, &local_texts, &public_texts);
            let mut job = Job::new(query, Origin::Followup, round, scope);
            if let Some(reason) = restriction {
                job.scope_reason = Some(reason);
                if scope == Scope::Peers {
                    job.skip = true;
                    skipped = true;
                } else {
                    job.scope = Scope::Local;
                    kept_local = true;
                }
            }
            jobs.push(job);
        }
        if skipped {
            self.flag(FLAG_FOLLOWUP_SKIPPED);
        }
        if kept_local {
            self.flag(FLAG_FOLLOWUP_KEPT_LOCAL);
        }
        jobs
    }

    /// Ask for the answer and check its citations.
    async fn answer_step(&mut self, pool: &[Numbered]) -> (AnswerTrace, Answered) {
        let settings = self.settings;
        let started = Instant::now();
        // The answer runs even near the deadline, but only for the time that
        // is left (at least MIN_STEP), so the run ends close to the deadline.
        let timeout = settings.step_timeout.min(self.time_left().max(MIN_STEP));
        // The schema-free second try is a second model call: allow it only if
        // the call budget still has room for it.
        let calls_left = settings.max_llm_calls.saturating_sub(self.usage.llm_calls);
        let request = AnswerRequest {
            question: self.question.to_string(),
            passages: passages(pool),
            passage_chars: settings.passage_chars,
            context_chars: settings.context_chars,
            model: settings.model.clone(),
            max_tokens: settings.answer_tokens,
            timeout_secs: timeout.as_secs_f64(),
            max_attempts: calls_left.clamp(1, 2) as u32,
        };
        let reply = self.tools.answer(request).await;
        let mut trace = AnswerTrace::new(AnswerStatus::Failed);
        let mut answered = Answered::default();
        match reply {
            Err(error) => {
                log_step_failure(&error);
                // The sidecar may have called the model before failing.
                self.usage.llm_calls += 1;
                trace.attempts = 1;
                trace.error = Some(step_error_text(&error));
                self.flag(FLAG_ANSWER_FAILED);
            }
            Ok(reply) if !reply.common.ok => {
                log_step_invalid("/agent/answer");
                self.usage.llm_calls += reply.attempts.max(1) as usize;
                self.add_tokens(&reply.common);
                trace.status = AnswerStatus::Invalid;
                trace.attempts = reply.attempts.max(1);
                trace.error = reply.common.error;
                trace.raw = Some(cut_chars(reply.common.raw, TRACE_CHARS));
                // Which passages fitted in the prompt is the sidecar's own
                // formatting, not model output, so it is still true here.
                answered.shown = shown_numbers(&reply.shown, pool.len());
                trace.shown = answered.shown.len();
                self.flag(FLAG_ANSWER_FAILED);
            }
            Ok(reply) => {
                self.usage.llm_calls += reply.attempts.max(1) as usize;
                self.add_tokens(&reply.common);
                trace.attempts = reply.attempts.max(1);
                trace.status = if reply.mode == "free_text" {
                    self.flag(FLAG_ANSWER_FALLBACK);
                    AnswerStatus::Fallback
                } else {
                    AnswerStatus::Ok
                };
                trace.mode = Some(reply.mode.clone());
                answered = self.check_answer(reply, pool.len(), &mut trace);
            }
        }
        trace.ms = started.elapsed().as_millis() as u64;
        self.timings.answer += trace.ms;
        (trace, answered)
    }

    /// Keep only citations the model listed and was shown; report the rest.
    fn check_answer(
        &mut self,
        reply: AnswerReply,
        pool_size: usize,
        trace: &mut AnswerTrace,
    ) -> Answered {
        let shown = shown_numbers(&reply.shown, pool_size);
        let mut shown_list: Vec<usize> = shown.iter().copied().collect();
        shown_list.sort_unstable();
        trace.shown = shown_list.len();

        let (valid, rejected) = evidence::check_citations(&reply.citations, &shown_list);
        if !rejected.is_empty() {
            self.flag(FLAG_REJECTED_CITATIONS);
        }
        trace.rejected_citations = rejected;

        let unlisted: Vec<i64> = evidence::parse_markers(&reply.explanation)
            .into_iter()
            .filter(|n| !reply.citations.contains(n))
            .collect();
        if !unlisted.is_empty() {
            self.flag(FLAG_MARKER_UNLISTED);
        }
        trace.unlisted_markers = unlisted;

        if valid.is_empty() && !evidence::is_unknown(&reply.answer) {
            self.flag(FLAG_UNCITED_ANSWER);
        }
        Answered {
            answer: reply.answer,
            explanation: reply.explanation,
            citations: valid,
            shown,
        }
    }
}

/// The passage numbers the sidecar placed in a prompt, keeping only real
/// pool numbers (1..=pool_size).
fn shown_numbers(shown: &[usize], pool_size: usize) -> HashSet<usize> {
    shown
        .iter()
        .copied()
        .filter(|n| (1..=pool_size).contains(n))
        .collect()
}

/// How many passages of the pool a step was shown, and their chunk ids.
fn shown_chunks(shown: &[usize], pool: &[Numbered]) -> (usize, Vec<String>) {
    let shown = shown_numbers(shown, pool.len());
    let ids = pool
        .iter()
        .filter(|p| shown.contains(&p.n))
        .map(|p| p.passage.chunk.chunk_id.clone())
        .collect();
    (shown.len(), ids)
}

fn push_once(list: &mut Vec<String>, item: &str) {
    if !list.iter().any(|existing| existing == item) {
        list.push(item.to_string());
    }
}

/// Who holds a passage: the key its proof was checked against, else the
/// node it claims to come from.
fn holder_of(chunk: &Chunk) -> String {
    chunk
        .endpoint_id
        .clone()
        .or_else(|| chunk.node_id.clone())
        .unwrap_or_default()
}

/// Whether a peer passage is held by one of `refused`.
fn held_by(chunk: &Chunk, refused: &HashSet<String>) -> bool {
    !is_local(chunk)
        && chunk
            .endpoint_id
            .as_ref()
            .is_some_and(|id| refused.contains(id))
}

/// The pool as the sidecar's steps see it.
fn passages(pool: &[Numbered]) -> Vec<AgentPassage> {
    pool.iter()
        .map(|p| AgentPassage {
            n: p.n,
            label: p.label.clone(),
            text: p.passage.chunk.text.clone(),
        })
        .collect()
}

/// A valid citation, with what was checked about its passage.
fn citation(passage: &Numbered) -> Citation {
    let chunk = &passage.passage.chunk;
    Citation {
        n: passage.n,
        chunk_id: chunk.chunk_id.clone(),
        endpoint_id: chunk.endpoint_id.clone(),
        root_version: chunk.root_version,
        leaf_hash: hex::encode(leaf_hash(&chunk.chunk_id, &chunk.text)),
        verification: chunk.verification.clone(),
        node_id: chunk.node_id.clone(),
        source: chunk.source.clone(),
    }
}

/// Run the agent loop for one question.
///
/// Round 1 searches the question itself plus the plan's queries. Then, until
/// a stop rule fires, the evidence is fused into a pool, the reflect step
/// says whether it is enough, and its follow-up queries are searched. The
/// stop rules are checked in this order: the deadline, the language-model
/// budget (one call is kept for the answer), the search budget, the round
/// limit; after the reflection: the deadline again, then "sufficient", a
/// failed reflection, or no new query.
///
/// Only the question's own search must succeed; any other failure is
/// recorded in the trace and the run goes on. With `plan` off and one round,
/// the pool is exactly the question's own passages, as `/rag/query` gets.
pub async fn run_agent<T: AgentTools + Sync>(
    tools: &T,
    settings: &AgentSettings,
    question: &str,
) -> Result<AgentResponse, AgentError> {
    let mut run = Run::new(tools, settings, question);

    let planned = run.plan_step().await;
    let mut jobs = vec![Job::new(
        question.to_string(),
        Origin::Question,
        1,
        settings.scope,
    )];
    jobs.extend(
        planned
            .into_iter()
            .map(|query| Job::new(query, Origin::Plan, 1, settings.scope)),
    );
    run.run_round(jobs).await;
    if let Some(error) = run.question_failure() {
        return Err(AgentError::Failed(error));
    }

    let mut round = 1;
    let no_refusals = HashSet::new();
    let stopped = loop {
        let pool = run.fused(&no_refusals);
        let pool = run.number(pool);
        let Some(timeout) = run.step_timeout_now() else {
            run.flag(FLAG_DEADLINE);
            break StopReason::Deadline;
        };
        if !run.llm_call_allowed() {
            break StopReason::LlmBudget;
        }
        if run.usage.searches >= settings.max_searches {
            break StopReason::SearchBudget;
        }
        if round >= settings.max_rounds {
            break StopReason::MaxRounds;
        }
        let reflection = run.reflect_step(round, &pool, timeout).await;
        // A new round starts only if at least MIN_STEP is left on top of the
        // answer's reserve; its searches must end before that reserve begins.
        if run.step_timeout_now().is_none() {
            run.flag(FLAG_DEADLINE);
            break StopReason::Deadline;
        }
        let next = match reflection {
            Reflection::Sufficient => break StopReason::Sufficient,
            Reflection::Failed => break StopReason::ReflectFailed,
            Reflection::Next(next) if next.is_empty() => break StopReason::NoNewQueries,
            Reflection::Next(next) => next,
        };
        let jobs = run.followup_jobs(next, round + 1);
        let nothing_to_run = jobs.iter().all(|job| job.skip);
        run.run_round(jobs).await; // records the skipped ones too
        if nothing_to_run {
            // The passages are unchanged, so reflecting again is pointless.
            break StopReason::NoNewQueries;
        }
        round += 1;
    };

    // Peers caught equivocating during the run lose their passages; the pool
    // is refilled from what is left.
    let refused = tools.refused_peers();
    let mut pool = run.fused(&no_refusals);
    if pool.iter().any(|p| held_by(&p.chunk, &refused)) {
        run.flag(FLAG_DROPPED_REFUSED_PEER);
        pool = run.fused(&refused);
    }
    let pool = run.number(pool);

    let mut answered = Answered::default();
    let answer_trace = if pool.is_empty() {
        // Never answer from the model's own memory.
        run.flag(FLAG_NO_EVIDENCE);
        settings
            .answer
            .then(|| AnswerTrace::new(AnswerStatus::Skipped))
    } else if settings.answer {
        let (trace, result) = run.answer_step(&pool).await;
        answered = result;
        Some(trace)
    } else {
        None
    };

    let citations = answered
        .citations
        .iter()
        .filter_map(|n| pool.iter().find(|p| p.n == *n))
        .map(citation)
        .collect();
    let contexts = pool
        .into_iter()
        .map(|p| AgentContext {
            n: p.n,
            shown: answered.shown.contains(&p.n),
            label: p.label,
            via: p.passage.via,
            rrf_score: p.passage.rrf_score,
            found_by: p.passage.found_by,
            first_round: p.passage.first_round,
            chunk: p.passage.chunk,
        })
        .collect();
    run.timings.total = run.started.elapsed().as_millis() as u64;
    Ok(AgentResponse {
        run_id: uuid::Uuid::new_v4().to_string(),
        answer: answered.answer,
        explanation: answered.explanation,
        citations,
        contexts,
        stopped,
        rounds: round,
        flags: run.flags,
        usage: run.usage,
        timings_ms: run.timings,
        trace: Trace {
            plan: run.plan,
            searches: run.searches.into_iter().map(|s| s.trace).collect(),
            reflections: run.reflections,
            answer: answer_trace,
        },
    })
}

/// The real tools: searches through `RagService::retrieve` with the peers
/// pinned at the start of the run, and the sidecar's agent steps.
pub struct LiveTools {
    service: Arc<RagService>,
    /// The peers pinned for the run (`ignore_stale` on), or none.
    link: Option<PeerLink>,
    /// Every search shares it, so a peer root first seen anywhere in the
    /// run counts as new in every search (`require_prior_root`).
    run_started: Instant,
    /// Peers not asked at all in this run (down lately, or caught
    /// equivocating), reported in every search that could have reached them.
    skipped_at_start: Vec<PeerResult>,
    retrieval: Option<Retrieval>,
    rerank: Option<bool>,
    top_k: Option<usize>,
    per_query_k: usize,
}

impl LiveTools {
    /// Pin the peers the run will ask: those a query would ask right now.
    /// A peer that times out in one search is still asked in the next;
    /// peers caught equivocating are still refused in every search.
    pub fn new(
        service: Arc<RagService>,
        link: Option<&PeerLink>,
        settings: &AgentSettings,
    ) -> Self {
        let (link, skipped_at_start) = match link {
            Some(link) => {
                let (asked, skipped) = service.split_targets(link);
                let pinned = PeerLink {
                    endpoint: link.endpoint.clone(),
                    targets: asked,
                    ignore_stale: true,
                };
                (Some(pinned), skipped)
            }
            None => (None, Vec::new()),
        };
        LiveTools {
            service,
            link,
            skipped_at_start,
            run_started: Instant::now(),
            retrieval: settings.retrieval,
            rerank: settings.rerank,
            top_k: settings.top_k,
            per_query_k: settings.per_query_k,
        }
    }
}

impl AgentTools for LiveTools {
    fn search(
        &self,
        query: String,
        scope: Scope,
    ) -> impl Future<Output = Result<Retrieved, BoxError>> + Send {
        let request = QueryRequest {
            query,
            top_k: self.top_k,
            final_k: Some(self.per_query_k),
            scope,
            retrieval: self.retrieval,
            rerank: self.rerank,
        };
        async move {
            let mut found = self
                .service
                .retrieve(&request, self.link.as_ref(), self.run_started)
                .await?;
            if scope != Scope::Local {
                found.peers.extend(self.skipped_at_start.iter().cloned());
            }
            Ok(found)
        }
    }

    fn plan(
        &self,
        request: PlanRequest,
    ) -> impl Future<Output = Result<PlanReply, AgentStepError>> + Send {
        async move { self.service.sidecar.agent_plan(&request).await }
    }

    fn reflect(
        &self,
        request: ReflectRequest,
    ) -> impl Future<Output = Result<ReflectReply, AgentStepError>> + Send {
        async move { self.service.sidecar.agent_reflect(&request).await }
    }

    fn answer(
        &self,
        request: AnswerRequest,
    ) -> impl Future<Output = Result<AnswerReply, AgentStepError>> + Send {
        async move { self.service.sidecar.agent_answer(&request).await }
    }

    fn refused_peers(&self) -> HashSet<String> {
        match &self.link {
            Some(link) => self
                .service
                .refused_peers(&link.targets)
                .iter()
                .map(|peer| peer.to_string())
                .collect(),
            None => HashSet::new(),
        }
    }
}

impl RagService {
    /// Answer `POST /rag/agent`: check the request, take a run slot, run the
    /// loop, and log one line about it (never the question, the passages or
    /// anything the model wrote).
    pub async fn agent(
        self: &Arc<Self>,
        request: AgentRequest,
        link: Option<PeerLink>,
    ) -> Result<AgentResponse, AgentError> {
        let config = &self.config.agent;
        if !config.enabled {
            return Err(AgentError::Disabled);
        }
        let question = request.question.trim();
        if question.is_empty() {
            return Err(AgentError::EmptyQuestion);
        }
        // The sidecar refuses longer questions, which would fail every step.
        if question.chars().count() > MAX_QUESTION_CHARS {
            return Err(AgentError::BadRequest(format!(
                "question must be at most {} characters",
                MAX_QUESTION_CHARS
            )));
        }
        if request.retrieval == Some(Retrieval::Directory) && !self.config.directory {
            return Err(AgentError::DirectoryDisabled);
        }
        if request.rerank == Some(true) && self.config.reranker_model.trim().is_empty() {
            return Err(AgentError::RerankerDisabled);
        }
        let settings = AgentSettings::resolve(config, &request)?;
        // One CPU model cannot serve two loops usefully: refuse, do not queue.
        let Ok(_slot) = self.agent_runs.try_acquire() else {
            return Err(AgentError::Busy);
        };

        let tools = LiveTools::new(Arc::clone(self), link.as_ref(), &settings);
        let result = run_agent(&tools, &settings, question).await;
        match &result {
            Ok(response) => info!(
                "🤖 Agent run {}: {} rounds, {} searches, {} LLM calls, stopped {}, {} ms",
                response.run_id,
                response.rounds,
                response.usage.searches,
                response.usage.llm_calls,
                response.stopped.as_str(),
                response.timings_ms.total
            ),
            Err(error) => warn!("⚠️ Agent run failed: {}", error.code()),
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::retrieval::VERIFIED;
    use crate::rag::PeerResult;
    use std::collections::VecDeque;
    use std::sync::Mutex;

    /// Compile-time check: a live run can be awaited inside an axum
    /// handler, which needs a `Send` future. Never called.
    #[allow(dead_code)]
    fn a_live_run_is_send(tools: &LiveTools, settings: &AgentSettings) {
        fn assert_send<F: Send>(_: F) {}
        assert_send(run_agent(tools, settings, "question"));
    }

    const QUESTION: &str = "Which country was the director of Sinister born in?";
    const FILM: &str = "Sinister is a 2012 American horror film directed by Scott Derrickson.";
    const WOOD: &str = "Ed Wood was an American filmmaker and actor.";
    const BORN: &str = "Scott Derrickson (born July 16, 1966) is an American director.";

    /// Scripted replies and canned search results; records every call.
    #[derive(Default)]
    struct FakeTools {
        results: HashMap<String, Vec<Chunk>>,
        peers: HashMap<String, Vec<PeerResult>>,
        flags: HashMap<String, Vec<String>>,
        failing: HashSet<String>,
        refused: HashSet<String>,
        /// Queries whose search never ends.
        hanging: HashSet<String>,
        plans: Mutex<VecDeque<Result<PlanReply, AgentStepError>>>,
        reflections: Mutex<VecDeque<Result<ReflectReply, AgentStepError>>>,
        answers: Mutex<VecDeque<Result<AnswerReply, AgentStepError>>>,
        searched: Mutex<Vec<(String, Scope)>>,
        plan_calls: Mutex<Vec<PlanRequest>>,
        reflect_calls: Mutex<Vec<ReflectRequest>>,
        answer_calls: Mutex<Vec<AnswerRequest>>,
    }

    fn unscripted(route: &'static str) -> AgentStepError {
        AgentStepError {
            route,
            status: None,
            detail: "no scripted reply".to_string(),
        }
    }

    impl FakeTools {
        fn found(mut self, query: &str, chunks: Vec<Chunk>) -> Self {
            self.results.insert(query.to_string(), chunks);
            self
        }
        fn failing(mut self, query: &str) -> Self {
            self.failing.insert(query.to_string());
            self
        }
        fn refusing(mut self, peer: &str) -> Self {
            self.refused.insert(peer.to_string());
            self
        }
        fn plan(self, reply: Result<PlanReply, AgentStepError>) -> Self {
            self.plans.lock().unwrap().push_back(reply);
            self
        }
        fn reflect(self, reply: Result<ReflectReply, AgentStepError>) -> Self {
            self.reflections.lock().unwrap().push_back(reply);
            self
        }
        fn answer(self, reply: Result<AnswerReply, AgentStepError>) -> Self {
            self.answers.lock().unwrap().push_back(reply);
            self
        }
        fn searches(&self) -> Vec<(String, Scope)> {
            self.searched.lock().unwrap().clone()
        }
        fn plan_count(&self) -> usize {
            self.plan_calls.lock().unwrap().len()
        }
        fn reflect_count(&self) -> usize {
            self.reflect_calls.lock().unwrap().len()
        }
        fn answer_count(&self) -> usize {
            self.answer_calls.lock().unwrap().len()
        }
    }

    impl AgentTools for FakeTools {
        fn search(
            &self,
            query: String,
            scope: Scope,
        ) -> impl Future<Output = Result<Retrieved, BoxError>> + Send {
            self.searched.lock().unwrap().push((query.clone(), scope));
            let result: Result<Retrieved, BoxError> = if self.failing.contains(&query) {
                Err("the peer pipeline broke".into())
            } else {
                Ok(Retrieved {
                    contexts: self.results.get(&query).cloned().unwrap_or_default(),
                    peers: self.peers.get(&query).cloned().unwrap_or_default(),
                    flags: self.flags.get(&query).cloned().unwrap_or_default(),
                    ..Default::default()
                })
            };
            let hangs = self.hanging.contains(&query);
            async move {
                if hangs {
                    std::future::pending::<()>().await;
                }
                result
            }
        }

        fn plan(
            &self,
            request: PlanRequest,
        ) -> impl Future<Output = Result<PlanReply, AgentStepError>> + Send {
            self.plan_calls.lock().unwrap().push(request);
            let reply = self.plans.lock().unwrap().pop_front();
            std::future::ready(reply.unwrap_or_else(|| Err(unscripted("/agent/plan"))))
        }

        fn reflect(
            &self,
            request: ReflectRequest,
        ) -> impl Future<Output = Result<ReflectReply, AgentStepError>> + Send {
            self.reflect_calls.lock().unwrap().push(request);
            let reply = self.reflections.lock().unwrap().pop_front();
            std::future::ready(reply.unwrap_or_else(|| Err(unscripted("/agent/reflect"))))
        }

        fn answer(
            &self,
            request: AnswerRequest,
        ) -> impl Future<Output = Result<AnswerReply, AgentStepError>> + Send {
            self.answer_calls.lock().unwrap().push(request);
            let reply = self.answers.lock().unwrap().pop_front();
            std::future::ready(reply.unwrap_or_else(|| Err(unscripted("/agent/answer"))))
        }

        fn refused_peers(&self) -> HashSet<String> {
            self.refused.clone()
        }
    }

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    fn local(id: &str, text: &str) -> Chunk {
        Chunk {
            chunk_id: id.to_string(),
            source: "mine.txt".to_string(),
            text: text.to_string(),
            score: 0.5,
            node_id: Some("slakshna1me".to_string()),
            verification: Some(LOCAL.to_string()),
            endpoint_id: Some("my-key".to_string()),
            root_version: Some(1),
            ..Default::default()
        }
    }

    fn peer(id: &str, holder: &str, text: &str) -> Chunk {
        Chunk {
            chunk_id: id.to_string(),
            source: "theirs.txt".to_string(),
            text: text.to_string(),
            score: 0.5,
            node_id: Some("slakshna1them".to_string()),
            verification: Some(VERIFIED.to_string()),
            endpoint_id: Some(holder.to_string()),
            root_version: Some(4),
            ..Default::default()
        }
    }

    fn ok_common() -> StepCommon {
        StepCommon {
            ok: true,
            prompt_tokens: 100,
            output_tokens: 10,
            ..Default::default()
        }
    }

    /// A reply the model got wrong: per the sidecar's rules its content
    /// fields hold defaults that the node must not read.
    fn bad_common() -> StepCommon {
        StepCommon {
            ok: false,
            error: Some("no JSON object in the reply".to_string()),
            raw: "garbled".to_string(),
            prompt_tokens: 100,
            output_tokens: 10,
            prompt_cut: true,
        }
    }

    fn step_failed(route: &'static str) -> AgentStepError {
        AgentStepError {
            route,
            status: Some(502),
            detail: "ollama: connection refused".to_string(),
        }
    }

    fn plan_ok(queries: &[&str]) -> Result<PlanReply, AgentStepError> {
        Ok(PlanReply {
            common: ok_common(),
            plan_type: Some("bridge".to_string()),
            sub_queries: strings(queries),
        })
    }

    fn reflect_ok(sufficient: bool, next: &[&str]) -> Result<ReflectReply, AgentStepError> {
        Ok(ReflectReply {
            common: ok_common(),
            found: Some("Scott Derrickson directed Sinister".to_string()),
            sufficient,
            next_queries: strings(next),
            missing: "the birthplace".to_string(),
            shown: vec![1, 2],
        })
    }

    fn answer_ok(
        answer: &str,
        citations: &[i64],
        shown: &[usize],
        explanation: &str,
    ) -> Result<AnswerReply, AgentStepError> {
        Ok(AnswerReply {
            common: ok_common(),
            answer: answer.to_string(),
            citations: citations.to_vec(),
            explanation: explanation.to_string(),
            shown: shown.to_vec(),
            mode: "structured".to_string(),
            attempts: 1,
        })
    }

    fn settings() -> AgentSettings {
        let config = AgentConfig {
            enabled: true,
            ..Default::default()
        };
        let request = AgentRequest {
            question: QUESTION.to_string(),
            ..Default::default()
        };
        AgentSettings::resolve(&config, &request).unwrap()
    }

    /// Settings with the plan step off and one round: the question alone.
    fn single_search() -> AgentSettings {
        AgentSettings {
            plan: false,
            max_rounds: 1,
            ..settings()
        }
    }

    async fn run(tools: &FakeTools, settings: &AgentSettings) -> AgentResponse {
        run_agent(tools, settings, QUESTION).await.unwrap()
    }

    fn has(response: &AgentResponse, flag: &str) -> bool {
        response.flags.iter().any(|f| f == flag)
    }

    #[tokio::test]
    async fn a_two_hop_question_is_answered_over_two_rounds() {
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("a", FILM), peer("b", "key-1", WOOD)])
            .found("director of Sinister", vec![local("a", FILM)])
            .found(
                "Scott Derrickson birthplace",
                vec![peer("c", "key-2", BORN)],
            )
            .plan(plan_ok(&["director of Sinister"]))
            .reflect(reflect_ok(false, &["Scott Derrickson birthplace"]))
            .reflect(reflect_ok(true, &[]))
            .answer(answer_ok(
                "United States",
                &[1, 3],
                &[1, 2, 3],
                "Derrickson directed it [1] and is American [3].",
            ));
        let response = run(&tools, &settings()).await;

        assert_eq!(response.stopped, StopReason::Sufficient);
        assert_eq!(response.rounds, 2);
        assert_eq!(response.answer, "United States");
        assert!(response.flags.is_empty(), "{:?}", response.flags);
        assert_eq!(response.usage.searches, 3);
        assert_eq!(response.usage.llm_calls, 4);
        assert_eq!(response.usage.prompt_tokens, 400);

        // The pool: numbered in the order it was filled (the question's own
        // passages, then the follow-up's rank 1), not by fused score (a 2/61,
        // c 1/61, b 1/62), and labelled by first appearance.
        let ids: Vec<&str> = response
            .contexts
            .iter()
            .map(|c| c.chunk.chunk_id.as_str())
            .collect();
        assert_eq!(ids, vec!["a", "b", "c"]);
        let labels: Vec<&str> = response.contexts.iter().map(|c| c.label.as_str()).collect();
        assert_eq!(labels, vec!["local", "peer-1", "peer-2"]);
        let vias: Vec<Via> = response.contexts.iter().map(|c| c.via).collect();
        assert_eq!(vias, vec![Via::Question, Via::Question, Via::Coverage]);
        let found_by: Vec<Vec<usize>> = response
            .contexts
            .iter()
            .map(|c| c.found_by.clone())
            .collect();
        assert_eq!(found_by, vec![vec![0, 1], vec![0], vec![2]]);
        let rounds: Vec<usize> = response.contexts.iter().map(|c| c.first_round).collect();
        assert_eq!(rounds, vec![1, 1, 2]);
        assert!((response.contexts[0].rrf_score - 2.0 / 61.0).abs() < 1e-12);
        assert!(response.contexts.iter().all(|c| c.shown));
        let numbers: Vec<usize> = response.contexts.iter().map(|c| c.n).collect();
        assert_eq!(numbers, vec![1, 2, 3]);

        // Citations carry what was checked.
        let cited: Vec<&str> = response
            .citations
            .iter()
            .map(|c| c.chunk_id.as_str())
            .collect();
        assert_eq!(cited, vec!["a", "c"]);
        let born = &response.citations[1];
        assert_eq!(born.n, 3);
        assert_eq!(born.endpoint_id.as_deref(), Some("key-2"));
        assert_eq!(born.root_version, Some(4));
        assert_eq!(born.verification.as_deref(), Some(VERIFIED));
        assert_eq!(born.leaf_hash, hex::encode(leaf_hash("c", BORN)));

        // The trace.
        let searches = &response.trace.searches;
        let origins: Vec<Origin> = searches.iter().map(|s| s.origin).collect();
        assert_eq!(
            origins,
            vec![Origin::Question, Origin::Plan, Origin::Followup]
        );
        let search_rounds: Vec<usize> = searches.iter().map(|s| s.round).collect();
        assert_eq!(search_rounds, vec![1, 1, 2]);
        assert!(searches
            .iter()
            .all(|s| s.scope == Scope::All && s.scope_reason.is_none()));
        assert_eq!(response.trace.plan.status, StepStatus::Ok);
        assert_eq!(response.trace.plan.plan_type.as_deref(), Some("bridge"));
        assert_eq!(
            response.trace.plan.sub_queries,
            strings(&["director of Sinister"])
        );
        assert_eq!(response.trace.reflections.len(), 2);
        assert_eq!(
            response.trace.reflections[0].next_queries,
            strings(&["Scott Derrickson birthplace"])
        );
        assert_eq!(
            response.trace.reflections[0].found,
            "Scott Derrickson directed Sinister"
        );
        let json = serde_json::to_value(&response.trace).unwrap();
        assert_eq!(json["plan"]["type"], "bridge");
        assert!(json["plan"].get("reasoning").is_none());
        assert_eq!(
            json["reflections"][0]["found"],
            "Scott Derrickson directed Sinister"
        );
        let answer = response.trace.answer.as_ref().unwrap();
        assert_eq!(answer.status, AnswerStatus::Ok);
        assert_eq!(answer.mode.as_deref(), Some("structured"));

        // What the steps were sent.
        let plan = &tools.plan_calls.lock().unwrap()[0];
        assert_eq!(plan.max_queries, 3);
        assert_eq!(plan.timeout_secs, 120.0);
        assert_eq!(plan.model, None);
        let reflect = &tools.reflect_calls.lock().unwrap()[0];
        assert_eq!(
            reflect.searched,
            strings(&[QUESTION, "director of Sinister"])
        );
        assert_eq!(reflect.max_queries, 2);
        let sent: Vec<(usize, &str)> = reflect
            .passages
            .iter()
            .map(|p| (p.n, p.label.as_str()))
            .collect();
        assert_eq!(sent, vec![(1, "local"), (2, "peer-1")]);
        assert_eq!(tools.answer_calls.lock().unwrap()[0].passages.len(), 3);
    }

    #[tokio::test]
    async fn a_failed_or_unusable_plan_leaves_only_the_question() {
        let unusable = Ok(PlanReply {
            common: bad_common(),
            plan_type: Some("bridge".to_string()),
            sub_queries: strings(&["must not be searched"]),
        });
        for (reply, status) in [
            (Err(step_failed("/agent/plan")), StepStatus::Failed),
            (unusable, StepStatus::Invalid),
        ] {
            let tools = FakeTools::default()
                .found(QUESTION, vec![local("a", FILM)])
                .plan(reply)
                .reflect(reflect_ok(true, &[]))
                .answer(answer_ok("United States", &[1], &[1], "[1]"));
            let response = run(&tools, &settings()).await;
            assert_eq!(tools.searches(), vec![(QUESTION.to_string(), Scope::All)]);
            assert!(has(&response, FLAG_PLAN_FAILED));
            assert_eq!(response.trace.plan.status, status);
            assert!(response.trace.plan.sub_queries.is_empty());
            assert_eq!(response.trace.plan.plan_type, None);
            match status {
                StepStatus::Failed => {
                    assert_eq!(
                        response.trace.plan.error.as_deref(),
                        Some("HTTP 502: ollama: connection refused")
                    );
                    assert_eq!(response.trace.plan.raw, None);
                }
                _ => assert_eq!(response.trace.plan.raw.as_deref(), Some("garbled")),
            }
            assert_eq!(response.answer, "United States");
        }
    }

    #[tokio::test]
    async fn a_failed_question_search_fails_the_run() {
        let tools = FakeTools::default()
            .failing(QUESTION)
            .found("director of Sinister", vec![local("a", FILM)])
            .plan(plan_ok(&["director of Sinister"]));
        let error = run_agent(&tools, &settings(), QUESTION).await.unwrap_err();
        assert!(matches!(error, AgentError::Failed(_)), "{:?}", error);
        assert_eq!((error.code(), error.http_status()), ("agent_failed", 502));
        assert_eq!(tools.answer_count(), 0);
    }

    #[tokio::test]
    async fn a_failed_sub_search_is_recorded_and_the_run_goes_on() {
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("a", FILM)])
            .failing("director of Sinister")
            .plan(plan_ok(&["director of Sinister"]))
            .reflect(reflect_ok(true, &[]))
            .answer(answer_ok("United States", &[1], &[1], "[1]"));
        let response = run(&tools, &settings()).await;
        assert!(has(&response, FLAG_SEARCH_FAILED));
        assert_eq!(response.trace.searches[1].status, SearchStatus::Failed);
        assert!(response.trace.searches[1].error.is_some());
        assert_eq!(
            (response.usage.searches, response.usage.search_failures),
            (2, 1)
        );
        assert_eq!(response.answer, "United States");
    }

    #[tokio::test]
    async fn a_failed_or_unusable_reflection_stops_the_loop() {
        // An unusable reply says `sufficient: true`; the node must not read it.
        let unusable = Ok(ReflectReply {
            common: bad_common(),
            found: Some("must not be read".to_string()),
            sufficient: true,
            ..Default::default()
        });
        for (reply, status) in [
            (Err(step_failed("/agent/reflect")), StepStatus::Failed),
            (unusable, StepStatus::Invalid),
        ] {
            let tools = FakeTools::default()
                .found(QUESTION, vec![local("a", FILM)])
                .plan(plan_ok(&[]))
                .reflect(reply)
                .answer(answer_ok("United States", &[1], &[1], "[1]"));
            let response = run(&tools, &settings()).await;
            assert_eq!(response.stopped, StopReason::ReflectFailed);
            assert!(has(&response, FLAG_REFLECT_FAILED));
            let reflection = &response.trace.reflections[0];
            assert_eq!(reflection.status, status);
            assert_eq!(reflection.sufficient, None);
            assert_eq!(reflection.found, "");
            assert_eq!(tools.answer_count(), 1);
        }
    }

    #[tokio::test]
    async fn a_sufficient_reflection_stops_after_round_one() {
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("a", FILM)])
            .plan(plan_ok(&[]))
            .reflect(reflect_ok(true, &["never searched"]))
            .answer(answer_ok("United States", &[1], &[1], "[1]"));
        let response = run(&tools, &settings()).await;
        assert_eq!(response.stopped, StopReason::Sufficient);
        assert_eq!(response.rounds, 1);
        assert_eq!(tools.searches().len(), 1);
    }

    #[tokio::test]
    async fn repeated_follow_ups_end_the_loop() {
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("a", FILM)])
            .plan(plan_ok(&["director of Sinister"]))
            .reflect(reflect_ok(
                false,
                &[
                    "which country was the director of sinister born in",
                    "Sinister director?",
                    "  ",
                ],
            ))
            .answer(answer_ok("United States", &[1], &[1], "[1]"));
        let response = run(&tools, &settings()).await;
        assert_eq!(response.stopped, StopReason::NoNewQueries);
        let reasons: Vec<evidence::DropReason> = response.trace.reflections[0]
            .dropped
            .iter()
            .map(|d| d.reason)
            .collect();
        assert_eq!(
            reasons,
            vec![
                evidence::DropReason::Duplicate,
                evidence::DropReason::Duplicate,
                evidence::DropReason::Empty
            ]
        );
        assert_eq!(tools.searches().len(), 2);
    }

    #[tokio::test]
    async fn a_search_that_hangs_cannot_use_up_the_answers_time() {
        let mut tools = FakeTools::default().found(QUESTION, vec![local("a", FILM)]);
        tools.hanging.insert("Sinister director".to_string());
        // 50 ms are left on top of the time kept for the answer.
        let settings = AgentSettings {
            deadline: Duration::from_millis(120_050),
            ..settings()
        };
        let mut run = Run::new(&tools, &settings, QUESTION);
        let started = Instant::now();
        run.run_round(vec![
            Job::new(QUESTION.to_string(), Origin::Question, 1, Scope::All),
            Job::new("Sinister director".to_string(), Origin::Plan, 1, Scope::All),
        ])
        .await;
        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(run.searches[0].trace.status, SearchStatus::Ok);
        assert_eq!(run.searches[1].trace.status, SearchStatus::Failed);
        assert!(run.searches[1]
            .trace
            .error
            .as_ref()
            .unwrap()
            .contains("deadline"));
        assert_eq!((run.usage.searches, run.usage.search_failures), (2, 1));
        assert!(run.flags.iter().any(|f| f == FLAG_SEARCH_FAILED));
        // It may have reached peers before it was stopped.
        assert!(run.searches[1].trace.peers_unknown);
        assert!(!run.searches[0].trace.peers_unknown);
    }

    #[tokio::test]
    async fn searches_waiting_for_their_turn_share_one_deadline() {
        let mut tools = FakeTools::default();
        let queries = ["one", "two", "three", "four"];
        tools.hanging.extend(queries.iter().map(|q| q.to_string()));
        let settings = AgentSettings {
            deadline: Duration::from_millis(120_100),
            search_concurrency: 1,
            ..settings()
        };
        let mut run = Run::new(&tools, &settings, QUESTION);
        let started = Instant::now();
        let jobs = queries.map(|q| Job::new(q.to_string(), Origin::Followup, 2, Scope::Local));
        run.run_round(jobs.into()).await;
        // One limit for the round, not one per search in the queue.
        assert!(started.elapsed() < Duration::from_millis(300));
        assert_eq!(run.usage.search_failures, 4);
        // Searches whose turn came too late were never sent.
        assert_eq!(tools.searches().len(), 1);
        assert!(!run.searches[0].trace.peers_unknown); // local searches ask nobody
    }

    #[tokio::test]
    async fn private_text_stays_local_after_its_passage_left_the_pool() {
        const PRIVATE: &str = "Acme quietly agreed to buy Globex for two billion dollars in March.";
        // The pool holds two passages, so the follow-up's result replaces the
        // private one; its words are still in the list of searched queries.
        let first = "price when Acme quietly agreed to buy Globex";
        let second = "when Acme quietly agreed to buy Globex shares";
        let tools = FakeTools::default()
            .found(
                QUESTION,
                vec![peer("b", "key-1", WOOD), local("a", PRIVATE)],
            )
            .found(first, vec![peer("c", "key-1", BORN)])
            .reflect(reflect_ok(false, &[first]))
            .reflect(reflect_ok(false, &[second]))
            .answer(answer_ok("unknown", &[], &[1, 2], ""));
        let settings = AgentSettings {
            plan: false,
            answer_k: 2,
            keep_question: 1,
            ..settings()
        };
        let response = run(&tools, &settings).await;
        let shown_later: Vec<String> = tools.reflect_calls.lock().unwrap()[1]
            .passages
            .iter()
            .map(|p| p.text.clone())
            .collect();
        assert!(!shown_later.iter().any(|text| text == PRIVATE));
        for search in &response.trace.searches[1..] {
            assert_eq!(search.scope, Scope::Local, "{}", search.query);
            assert_eq!(search.scope_reason, Some(ScopeReason::LocalText));
        }
        assert_eq!(response.trace.searches.len(), 3);
    }

    #[tokio::test]
    async fn a_round_of_only_skipped_follow_ups_ends_the_loop() {
        let tools = FakeTools::default()
            .found(QUESTION, vec![peer("b", "key-1", WOOD)])
            .reflect(reflect_ok(false, &["Ed Wood birthplace"]))
            .answer(answer_ok("unknown", &[], &[1], ""));
        let settings = AgentSettings {
            plan: false,
            scope: Scope::Peers,
            followups_to_peers: FollowupsToPeers::None,
            ..settings()
        };
        let response = run(&tools, &settings).await;
        assert_eq!(response.stopped, StopReason::NoNewQueries);
        // No search ran in a second round, and no second reflection was paid for.
        assert_eq!((response.rounds, tools.reflect_count()), (1, 1));
        assert_eq!(response.trace.searches[1].status, SearchStatus::Skipped);
        assert!(has(&response, FLAG_FOLLOWUP_SKIPPED));
    }

    #[tokio::test]
    async fn an_unusable_reflection_still_says_what_it_was_shown() {
        let unusable = ReflectReply {
            common: bad_common(),
            shown: vec![1, 2],
            ..Default::default()
        };
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("a", FILM), local("b", WOOD)])
            .plan(plan_ok(&[]))
            .reflect(Ok(unusable))
            .answer(answer_ok("unknown", &[], &[1, 2], ""));
        let response = run(&tools, &settings()).await;
        let reflection = &response.trace.reflections[0];
        assert_eq!(reflection.status, StepStatus::Invalid);
        assert!(has(&response, FLAG_PROMPT_CUT)); // the sidecar's warning is passed on
        assert_eq!(reflection.shown, 2);
        assert_eq!(reflection.pool, strings(&["a", "b"]));
    }

    #[tokio::test]
    async fn one_round_means_no_reflection() {
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("a", FILM)])
            .plan(plan_ok(&["director of Sinister"]))
            .answer(answer_ok("United States", &[1], &[1], "[1]"));
        let settings = AgentSettings {
            max_rounds: 1,
            ..settings()
        };
        let response = run(&tools, &settings).await;
        assert_eq!(response.stopped, StopReason::MaxRounds);
        assert_eq!(tools.reflect_count(), 0);
        assert_eq!(response.usage.llm_calls, 2);
    }

    #[tokio::test]
    async fn the_search_budget_caps_the_plan_and_stops_the_loop() {
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("a", FILM)])
            .plan(plan_ok(&[
                "director of Sinister",
                "Sinister 2012 film",
                "Ed Wood",
            ]))
            .answer(answer_ok("United States", &[1], &[1], "[1]"));
        let settings = AgentSettings {
            max_searches: 2,
            ..settings()
        };
        let response = run(&tools, &settings).await;
        assert_eq!(tools.plan_calls.lock().unwrap()[0].max_queries, 1);
        assert_eq!(
            response.trace.plan.sub_queries,
            strings(&["director of Sinister"])
        );
        let dropped: Vec<evidence::DropReason> = response
            .trace
            .plan
            .dropped
            .iter()
            .map(|d| d.reason)
            .collect();
        assert_eq!(dropped, vec![evidence::DropReason::OverLimit; 2]);
        assert_eq!(response.usage.searches, 2);
        assert_eq!(response.stopped, StopReason::SearchBudget);
        assert_eq!(tools.reflect_count(), 0);
    }

    #[tokio::test]
    async fn the_llm_budget_always_keeps_a_call_for_the_answer() {
        // Two calls: the plan, then the answer; no reflection.
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("a", FILM)])
            .plan(plan_ok(&[]))
            .answer(answer_ok("United States", &[1], &[1], "[1]"));
        let settings_two = AgentSettings {
            max_llm_calls: 2,
            ..settings()
        };
        let response = run(&tools, &settings_two).await;
        assert_eq!(response.stopped, StopReason::LlmBudget);
        assert_eq!((tools.plan_count(), tools.reflect_count()), (1, 0));
        assert_eq!(response.usage.llm_calls, 2);

        // One call: only the answer.
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("a", FILM)])
            .answer(answer_ok("United States", &[1], &[1], "[1]"));
        let settings_one = AgentSettings {
            max_llm_calls: 1,
            ..settings()
        };
        let response = run(&tools, &settings_one).await;
        assert_eq!(response.stopped, StopReason::LlmBudget);
        assert_eq!(response.trace.plan.status, StepStatus::Skipped);
        assert_eq!((tools.plan_count(), tools.answer_count()), (0, 1));
        assert_eq!(response.usage.llm_calls, 1);
    }

    #[tokio::test]
    async fn a_passed_deadline_skips_plan_and_reflection_but_still_answers() {
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("a", FILM)])
            .answer(answer_ok("United States", &[1], &[1], "[1]"));
        let settings = AgentSettings {
            deadline: Duration::ZERO,
            ..settings()
        };
        let response = run(&tools, &settings).await;
        assert_eq!(response.stopped, StopReason::Deadline);
        assert!(has(&response, FLAG_DEADLINE));
        assert_eq!(response.trace.plan.status, StepStatus::Skipped);
        assert_eq!((tools.plan_count(), tools.reflect_count()), (0, 0));
        assert_eq!(tools.searches().len(), 1);
        assert_eq!(response.answer, "United States");
        // Past the deadline the answer gets only the minimum step time,
        // not a whole step timeout, so the run ends close to the deadline.
        let calls = tools.answer_calls.lock().unwrap();
        assert_eq!(calls[0].timeout_secs, MIN_STEP.as_secs_f64());
    }

    #[tokio::test]
    async fn the_answer_may_retry_only_if_the_call_budget_allows() {
        // A budget of 2 with the plan step used: one call left, so the
        // sidecar must not make its schema-free second try.
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("a", FILM)])
            .plan(plan_ok(&[]))
            .answer(answer_ok("United States", &[1], &[1], "[1]"));
        let settings = AgentSettings {
            max_llm_calls: 2,
            max_rounds: 1,
            ..settings()
        };
        run(&tools, &settings).await;
        assert_eq!(tools.answer_calls.lock().unwrap()[0].max_attempts, 1);

        // With room for both tries, both are allowed.
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("a", FILM)])
            .answer(answer_ok("United States", &[1], &[1], "[1]"));
        run(&tools, &single_search()).await;
        let calls = tools.answer_calls.lock().unwrap();
        assert_eq!(calls[0].max_attempts, 2);
        assert_eq!(calls[0].timeout_secs, 120.0);
    }

    #[tokio::test]
    async fn an_unusable_answer_still_says_which_passages_were_shown() {
        // Scoring counts only passages that reached the model, so a failed
        // answer must not make the evidence look unseen.
        let unusable = Ok(AnswerReply {
            common: bad_common(),
            shown: vec![1, 2, 9],
            ..Default::default()
        });
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("a", FILM), local("b", WOOD)])
            .answer(unusable);
        let response = run(&tools, &single_search()).await;
        assert!(response.contexts.iter().all(|c| c.shown));
        assert_eq!(response.trace.answer.as_ref().unwrap().shown, 2);
    }

    #[tokio::test]
    async fn a_reflection_records_the_chunks_it_was_shown() {
        let mut reflection = reflect_ok(true, &[]).unwrap();
        reflection.shown = vec![2];
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("a", FILM), local("b", WOOD)])
            .plan(plan_ok(&[]))
            .reflect(Ok(reflection))
            .answer(answer_ok("United States", &[1], &[1, 2], "[1]"));
        let response = run(&tools, &settings()).await;
        let reflection = &response.trace.reflections[0];
        assert_eq!(reflection.shown, 1);
        assert_eq!(reflection.pool, vec!["b".to_string()]);
    }

    #[tokio::test]
    async fn a_free_text_answer_is_a_fallback() {
        let mut reply = answer_ok("United States", &[1], &[1], "It is [1].").unwrap();
        reply.mode = "free_text".to_string();
        reply.attempts = 2;
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("a", FILM)])
            .answer(Ok(reply));
        let response = run(&tools, &single_search()).await;
        let answer = response.trace.answer.as_ref().unwrap();
        assert_eq!(answer.status, AnswerStatus::Fallback);
        assert_eq!(answer.mode.as_deref(), Some("free_text"));
        assert_eq!(answer.attempts, 2);
        assert!(has(&response, FLAG_ANSWER_FALLBACK));
        // Both tries count.
        assert_eq!(response.usage.llm_calls, 2);
        assert_eq!(response.citations.len(), 1);
    }

    #[tokio::test]
    async fn a_failed_answer_still_returns_the_evidence() {
        let unusable = Ok(AnswerReply {
            common: bad_common(),
            attempts: 2,
            ..Default::default()
        });
        for (reply, status) in [
            (Err(step_failed("/agent/answer")), AnswerStatus::Failed),
            (unusable, AnswerStatus::Invalid),
        ] {
            let tools = FakeTools::default()
                .found(QUESTION, vec![local("a", FILM)])
                .answer(reply);
            let response = run(&tools, &single_search()).await;
            assert_eq!(response.trace.answer.as_ref().unwrap().status, status);
            assert!(has(&response, FLAG_ANSWER_FAILED));
            assert_eq!(response.answer, "");
            assert!(response.citations.is_empty());
            assert_eq!(response.contexts.len(), 1);
            assert!(!has(&response, FLAG_UNCITED_ANSWER));
        }
    }

    #[tokio::test]
    async fn no_evidence_means_no_answer_call() {
        let tools = FakeTools::default();
        let response = run(&tools, &single_search()).await;
        assert!(has(&response, FLAG_NO_EVIDENCE));
        assert_eq!(tools.answer_count(), 0);
        assert_eq!(response.answer, "");
        assert!(response.contexts.is_empty());
        let answer = response.trace.answer.as_ref().unwrap();
        assert_eq!(answer.status, AnswerStatus::Skipped);
    }

    #[tokio::test]
    async fn only_listed_and_shown_citations_are_kept() {
        let three = vec![local("a", FILM), local("b", WOOD), local("c", BORN)];
        // Passage 3 exists but was not shown; 7 does not exist.
        let tools = FakeTools::default()
            .found(QUESTION, three.clone())
            .answer(answer_ok(
                "United States",
                &[1, 3, 7],
                &[1, 2],
                "See [1] and [2].",
            ));
        let response = run(&tools, &single_search()).await;
        let cited: Vec<usize> = response.citations.iter().map(|c| c.n).collect();
        assert_eq!(cited, vec![1]);
        let answer = response.trace.answer.as_ref().unwrap();
        assert_eq!(answer.rejected_citations, vec![3, 7]);
        assert_eq!(answer.unlisted_markers, vec![2]);
        assert_eq!(answer.shown, 2);
        assert!(has(&response, FLAG_REJECTED_CITATIONS));
        assert!(has(&response, FLAG_MARKER_UNLISTED));
        assert!(!has(&response, FLAG_UNCITED_ANSWER));
        let shown: Vec<bool> = response.contexts.iter().map(|c| c.shown).collect();
        assert_eq!(shown, vec![true, true, false]);
    }

    #[tokio::test]
    async fn an_answer_without_a_valid_citation_is_flagged_unless_unknown() {
        for (answer, flagged) in [
            ("American", true),
            ("The passages do not say.", false),
            ("unknown", false),
        ] {
            let tools = FakeTools::default()
                .found(QUESTION, vec![local("a", FILM)])
                .answer(answer_ok(answer, &[9], &[1], "No markers here."));
            let response = run(&tools, &single_search()).await;
            assert_eq!(has(&response, FLAG_UNCITED_ANSWER), flagged, "{:?}", answer);
        }
    }

    const SECRET: &str = "Acme quietly agreed to buy Globex for two billion dollars in March.";

    /// A run whose question search finds one private local passage, then
    /// one reflection proposing `followups`, then a sufficient one.
    async fn followups(settings: AgentSettings, followups: &[&str]) -> (FakeTools, AgentResponse) {
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("s", SECRET), peer("p", "key-1", WOOD)])
            .reflect(reflect_ok(false, followups))
            .reflect(reflect_ok(true, &[]))
            .answer(answer_ok("unknown", &[], &[1], ""));
        let settings = AgentSettings {
            plan: false,
            max_followups: 3,
            ..settings
        };
        let response = run_agent(&tools, &settings, QUESTION).await.unwrap();
        (tools, response)
    }

    fn scopes(response: &AgentResponse) -> Vec<(Scope, Option<ScopeReason>, SearchStatus)> {
        response.trace.searches[1..]
            .iter()
            .map(|s| (s.scope, s.scope_reason, s.status))
            .collect()
    }

    #[tokio::test]
    async fn filtered_follow_ups_that_copy_local_text_or_are_long_stay_local() {
        let copying = "price when Acme quietly agreed to buy Globex";
        let long = format!("Globex history {}", "and more ".repeat(14));
        assert!(long.chars().count() > 120);
        let (tools, response) =
            followups(settings(), &[copying, long.as_str(), "Globex headquarters"]).await;
        assert_eq!(
            scopes(&response),
            vec![
                (Scope::Local, Some(ScopeReason::LocalText), SearchStatus::Ok),
                (Scope::Local, Some(ScopeReason::TooLong), SearchStatus::Ok),
                (Scope::All, None, SearchStatus::Ok),
            ]
        );
        assert!(has(&response, FLAG_FOLLOWUP_KEPT_LOCAL));
        assert_eq!(tools.searches()[1], (copying.to_string(), Scope::Local));
        assert_eq!(tools.searches()[3].1, Scope::All);
    }

    #[tokio::test]
    async fn follow_ups_can_be_kept_local_or_sent_everywhere() {
        let none = AgentSettings {
            followups_to_peers: FollowupsToPeers::None,
            ..settings()
        };
        let (_, response) = followups(none, &["Globex headquarters"]).await;
        assert_eq!(
            scopes(&response),
            vec![(
                Scope::Local,
                Some(ScopeReason::FollowupsNone),
                SearchStatus::Ok
            )]
        );
        assert!(has(&response, FLAG_FOLLOWUP_KEPT_LOCAL));

        let all = AgentSettings {
            followups_to_peers: FollowupsToPeers::All,
            ..settings()
        };
        let copying = "price when Acme quietly agreed to buy Globex";
        let (_, response) = followups(all, &[copying]).await;
        assert_eq!(
            scopes(&response),
            vec![(Scope::All, None, SearchStatus::Ok)]
        );
        assert!(!has(&response, FLAG_FOLLOWUP_KEPT_LOCAL));
    }

    #[tokio::test]
    async fn with_scope_peers_a_follow_up_that_must_stay_local_is_skipped() {
        let tools = FakeTools::default()
            .found(QUESTION, vec![peer("p", "key-1", WOOD)])
            .reflect(reflect_ok(false, &["Globex headquarters"]))
            .reflect(reflect_ok(true, &[]))
            .answer(answer_ok("unknown", &[], &[1], ""));
        let settings = AgentSettings {
            plan: false,
            scope: Scope::Peers,
            followups_to_peers: FollowupsToPeers::None,
            ..settings()
        };
        let response = run_agent(&tools, &settings, QUESTION).await.unwrap();
        assert_eq!(
            scopes(&response),
            vec![(
                Scope::Peers,
                Some(ScopeReason::FollowupsNone),
                SearchStatus::Skipped
            )]
        );
        assert!(has(&response, FLAG_FOLLOWUP_SKIPPED));
        assert_eq!(tools.searches().len(), 1);
        assert_eq!(response.usage.searches, 1);
    }

    #[tokio::test]
    async fn passages_of_a_peer_refused_before_the_answer_are_dropped() {
        let tools = FakeTools::default()
            .found(
                QUESTION,
                vec![peer("x", "liar", FILM), peer("y", "honest", WOOD)],
            )
            .refusing("liar")
            .answer(answer_ok("unknown", &[], &[1], ""));
        let response = run(&tools, &single_search()).await;
        assert!(has(&response, FLAG_DROPPED_REFUSED_PEER));
        let ids: Vec<&str> = response
            .contexts
            .iter()
            .map(|c| c.chunk.chunk_id.as_str())
            .collect();
        assert_eq!(ids, vec!["y"]);
        assert_eq!(tools.answer_calls.lock().unwrap()[0].passages.len(), 1);
    }

    #[tokio::test]
    async fn without_an_answer_no_call_is_kept_back_and_the_trace_has_none() {
        let tools = FakeTools::default()
            .found(QUESTION, vec![local("a", FILM)])
            .plan(plan_ok(&[]))
            .reflect(reflect_ok(false, &["Scott Derrickson birthplace"]));
        let settings = AgentSettings {
            answer: false,
            max_llm_calls: 2,
            ..settings()
        };
        let response = run(&tools, &settings).await;
        assert!(response.trace.answer.is_none());
        assert_eq!(response.answer, "");
        assert_eq!(tools.answer_count(), 0);
        // Plan and one reflection: nothing kept for an answer.
        assert_eq!((tools.plan_count(), tools.reflect_count()), (1, 1));
        assert_eq!(response.stopped, StopReason::LlmBudget);
        assert_eq!(response.contexts.len(), 1);
        assert!(!response.contexts[0].shown);
    }

    #[tokio::test]
    async fn peers_and_flags_of_a_search_reach_the_trace() {
        let peer_id = |seed: u8| iroh::SecretKey::from_bytes(&[seed; 32]).public();
        let mut ok = PeerResult::new(peer_id(1), "ok");
        ok.chunks = 1;
        ok.bytes_sent = 100;
        ok.bytes_received = 900;
        ok.flags.push("score_mismatch".to_string());
        let mut timeout = PeerResult::new(peer_id(2), "timeout");
        timeout.bytes_sent = 50;
        let stale = PeerResult::new(peer_id(3), "skipped_stale");
        let mut tools = FakeTools::default().found(QUESTION, vec![peer("p", "key-1", WOOD)]);
        tools
            .peers
            .insert(QUESTION.to_string(), vec![ok, timeout, stale]);
        tools
            .flags
            .insert(QUESTION.to_string(), vec!["rerank_failed".to_string()]);
        let tools = tools.answer(answer_ok("unknown", &[], &[1], ""));
        let response = run(&tools, &single_search()).await;

        let search = &response.trace.searches[0];
        assert_eq!(
            (search.peers_asked, search.peers_ok, search.peers_skipped),
            (2, 1, 1)
        );
        assert_eq!((search.bytes_sent, search.bytes_received), (150, 900));
        assert_eq!(search.flags, strings(&["rerank_failed", "score_mismatch"]));
        assert_eq!(search.chunks, strings(&["p"]));
        assert_eq!(search.peers[0].chunks, 1);
        assert_eq!(
            (response.usage.bytes_sent, response.usage.bytes_received),
            (150, 900)
        );
        // A whole-query flag is a run flag; a peer's flag stays in its search.
        assert!(has(&response, "rerank_failed"));
        assert!(!has(&response, "score_mismatch"));
    }

    #[test]
    fn request_limits_can_only_be_lowered() {
        let config = AgentConfig {
            enabled: true,
            ..Default::default()
        };
        let request = |json: &str| -> AgentRequest { serde_json::from_str(json).unwrap() };

        let lowered = AgentSettings::resolve(
            &config,
            &request(r#"{"question": "q", "max_rounds": 2, "answer_k": 2, "per_query_k": 5, "plan": false}"#),
        )
        .unwrap();
        assert_eq!(
            (lowered.max_rounds, lowered.answer_k, lowered.per_query_k),
            (2, 2, 5)
        );
        // The question's share shrinks with the pool.
        assert_eq!(lowered.keep_question, 2);
        assert!(!lowered.plan && lowered.answer);

        for json in [
            r#"{"question": "q", "max_rounds": 4}"#,
            r#"{"question": "q", "answer_k": 0}"#,
            r#"{"question": "q", "per_query_k": 9}"#,
            r#"{"question": "q", "top_k": 51}"#,
            r#"{"question": "q", "top_k": 0}"#,
        ] {
            let error = AgentSettings::resolve(&config, &request(json)).unwrap_err();
            assert_eq!(
                (error.code(), error.http_status()),
                ("bad_request", 400),
                "{}",
                json
            );
        }

        let defaults = AgentSettings::resolve(&config, &request(r#"{"question": "q"}"#)).unwrap();
        assert_eq!(
            (defaults.max_rounds, defaults.answer_k, defaults.per_query_k),
            (3, 8, 8)
        );
        assert_eq!(defaults.scope, Scope::All);
        assert_eq!(defaults.model, None);
        let named = AgentConfig {
            model: "qwen2.5:7b".to_string(),
            ..config
        };
        let settings = AgentSettings::resolve(&named, &request(r#"{"question": "q"}"#)).unwrap();
        assert_eq!(settings.model.as_deref(), Some("qwen2.5:7b"));
    }

    #[test]
    fn the_response_serializes_in_the_documented_shape() {
        let context = AgentContext {
            n: 1,
            label: "peer-1".to_string(),
            shown: true,
            via: Via::Question,
            rrf_score: 0.5,
            found_by: vec![0, 2],
            first_round: 1,
            chunk: peer("c", "key-2", BORN),
        };
        let json = serde_json::to_value(&context).unwrap();
        assert_eq!(json["n"], 1);
        assert_eq!(json["via"], "question");
        assert_eq!(json["chunk_id"], "c");
        assert_eq!(json["endpoint_id"], "key-2");
        assert_eq!(json["root_version"], 4);
        assert_eq!(json["verification"], "verified");
        assert_eq!(
            serde_json::to_value(StopReason::NoNewQueries).unwrap(),
            "no_new_queries"
        );
        assert_eq!(
            serde_json::to_value(ScopeReason::LocalText).unwrap(),
            "local_text"
        );
        assert_eq!(
            serde_json::to_value(AnswerStatus::Fallback).unwrap(),
            "fallback"
        );
        assert_eq!(
            serde_json::to_value(evidence::DropReason::OverLimit).unwrap(),
            "over_limit"
        );
    }
}
