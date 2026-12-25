//! Pure helpers for the agent loop (`agent.rs`): cleaning search queries,
//! fusing several searches into one evidence pool, and checking citations.
//!
//! Nothing here touches the network or the clock, so every rule is pinned by
//! a unit test at the bottom of this file.

use super::retrieval::{FAILED_PROOF, LOCAL, VERIFIED, VERIFIED_NEW_ROOT};
use super::Chunk;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::cmp::{Ordering, Reverse};
use std::collections::{HashMap, HashSet};

/// Reciprocal rank fusion constant: a passage at rank `r` (1 = best) of one
/// search earns `1 / (RRF_K + r)`, summed over every search that found it.
/// Scores from different queries cannot be compared, ranks can.
pub const RRF_K: f64 = 60.0;

/// Where a search query came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Origin {
    /// The user's question itself (always the run's first search).
    Question,
    /// A sub-query from the plan step (round 1).
    Plan,
    /// A query from a reflection (rounds 2 and later).
    Followup,
}

/// Why a candidate query was not searched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DropReason {
    /// Nothing left after trimming.
    Empty,
    /// Repeats the question, a query already searched, or an earlier candidate.
    Duplicate,
    /// More candidates than the step may keep.
    OverLimit,
}

/// A candidate query that was dropped, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Dropped {
    pub query: String,
    pub reason: DropReason,
}

/// Collapse every run of whitespace to one space and trim both ends.
fn squeeze(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Cut `query` to at most `max_chars` characters (Unicode characters, not
/// bytes, so non-English text is never cut inside a letter). The cut falls at
/// the last whitespace before the limit, so no word is broken; a query with
/// no whitespace there is cut hard at the limit.
pub fn clip_query(query: &str, max_chars: usize) -> String {
    let chars: Vec<char> = query.chars().collect();
    if chars.len() <= max_chars {
        return query.to_string();
    }
    // `chars[max_chars]` is the first character that does not fit; whitespace
    // there means the limit already falls between two words.
    let cut = chars[..=max_chars]
        .iter()
        .rposition(|c| c.is_whitespace())
        .filter(|&at| at > 0)
        .unwrap_or(max_chars);
    chars[..cut]
        .iter()
        .collect::<String>()
        .trim_end()
        .to_string()
}

/// The form two queries are compared in: lowercase, whitespace squeezed,
/// trailing `?`, `.` and `!` removed.
pub fn normalize_query(query: &str) -> String {
    squeeze(&query.to_lowercase())
        .trim_end_matches(|c: char| matches!(c, '?' | '.' | '!') || c.is_whitespace())
        .to_string()
}

/// Small connecting words left out of `word_set_key`, so "birthplace of X"
/// and "X birthplace" count as the same search. Question words are kept on
/// purpose: "where was X born" and "when was X born" are different searches.
const CONNECTING_WORDS: &[&str] = &[
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "by", "with", "from", "is", "are",
    "was", "were",
];

/// The sorted, unique words of a normalized query, without punctuation at
/// word edges or connecting words. Two queries with the same key ask for the
/// same thing in a different order.
pub fn word_set_key(query: &str) -> String {
    let normalized = normalize_query(query);
    let mut words: Vec<&str> = normalized
        .split_whitespace()
        .map(|word| word.trim_matches(|c: char| !c.is_alphanumeric()))
        .filter(|word| !word.is_empty() && !CONNECTING_WORDS.contains(word))
        .collect();
    words.sort_unstable();
    words.dedup();
    words.join(" ")
}

/// Clean the queries a language-model step proposed: trim and squeeze
/// spaces, drop empty ones, clip to `max_chars`, drop any that repeats a
/// query in `searched` (the question and everything searched so far) or an
/// earlier candidate, and keep the first `max_n`.
///
/// Two queries are the same if their `normalize_query` forms match, or if
/// their `word_set_key`s match. Returns the kept queries and the dropped ones
/// with their reason, in the order they were proposed.
pub fn clean_queries(
    candidates: &[String],
    searched: &[String],
    max_n: usize,
    max_chars: usize,
) -> (Vec<String>, Vec<Dropped>) {
    let mut seen_exact: HashSet<String> = searched.iter().map(|q| normalize_query(q)).collect();
    let mut seen_words: HashSet<String> = searched
        .iter()
        .map(|q| word_set_key(q))
        .filter(|key| !key.is_empty())
        .collect();
    let (mut kept, mut dropped) = (Vec::new(), Vec::new());
    for candidate in candidates {
        let query = clip_query(&squeeze(candidate), max_chars);
        let exact = normalize_query(&query);
        let words = word_set_key(&query);
        let reason = if exact.is_empty() {
            Some(DropReason::Empty)
        } else if seen_exact.contains(&exact) || (!words.is_empty() && seen_words.contains(&words))
        {
            Some(DropReason::Duplicate)
        } else if kept.len() >= max_n {
            Some(DropReason::OverLimit)
        } else {
            None
        };
        match reason {
            Some(reason) => dropped.push(Dropped { query, reason }),
            None => {
                seen_exact.insert(exact);
                if !words.is_empty() {
                    seen_words.insert(words);
                }
                kept.push(query);
            }
        }
    }
    (kept, dropped)
}

/// SHA-256 of a passage's text, as hex: passages with the same key are the
/// same passage, whoever holds them.
pub fn text_key(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))
}

/// One search's kept passages, as `fuse` reads them.
#[derive(Debug, Clone, Copy)]
pub struct SearchHits<'a> {
    /// The search's position in the run (its index in the trace).
    pub index: usize,
    /// The round that ran it (1 = the first).
    pub round: usize,
    pub origin: Origin,
    /// The search's passages, best first.
    pub chunks: &'a [Chunk],
}

/// How large the pool is and how its places are shared out.
#[derive(Debug, Clone, Copy)]
pub struct FuseLimits {
    /// Passages in the pool.
    pub answer_k: usize,
    /// Places kept for the question's own search, its best first.
    pub keep_question: usize,
    /// Places for each other search's top passages.
    pub keep_per_query: usize,
}

/// Which pass of `fuse` put a passage in the pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Via {
    /// Among the question's own top `keep_question`.
    Question,
    /// Among another search's top `keep_per_query`.
    Coverage,
    /// By its fused score.
    Rrf,
}

/// One passage of the fused pool.
#[derive(Debug, Clone)]
pub struct Fused {
    /// The copy kept (the most trusted holder's), with the most cautious
    /// label that holder's copy came back with.
    pub chunk: Chunk,
    pub via: Via,
    /// Sum of `1 / (RRF_K + rank)` over every search that found it.
    pub rrf_score: f64,
    /// Indexes of the searches that found it, ascending.
    pub found_by: Vec<usize>,
    /// The earliest round that found it.
    pub first_round: usize,
    /// Its best rank in any search (1 = top).
    pub best_rank: usize,
}

/// How much a verification label is trusted: lower is more trusted.
fn trust_rank(label: Option<&str>) -> u8 {
    match label {
        Some(LOCAL) => 0,
        Some(VERIFIED) => 1,
        Some(VERIFIED_NEW_ROOT) => 2,
        _ => 3,
    }
}

/// Who holds a chunk: the key its proof was checked against, else the node
/// it claims to come from.
fn holder(chunk: &Chunk) -> &str {
    chunk
        .endpoint_id
        .as_deref()
        .or(chunk.node_id.as_deref())
        .unwrap_or("")
}

/// The copy of one passage to keep, out of every copy any search returned.
///
/// Each holder's chunk counts with the most cautious label it came back with
/// (a peer chunk seen once as `verified` and once as `verified_new_root` is
/// `verified_new_root`), and the most trusted holder wins; on a tie, the
/// copy seen first.
fn pick_copy(copies: &[Chunk]) -> Chunk {
    let mut cautious: HashMap<(&str, &str), u8> = HashMap::new();
    for copy in copies {
        let rank = cautious
            .entry((holder(copy), copy.chunk_id.as_str()))
            .or_insert(0);
        *rank = (*rank).max(trust_rank(copy.verification.as_deref()));
    }
    let effective = |copy: &Chunk| cautious[&(holder(copy), copy.chunk_id.as_str())];
    // `min_by_key` returns the first of several equal minimums.
    let best = copies
        .iter()
        .min_by_key(|copy| effective(copy))
        .expect("a passage always has at least one copy");
    let mut chosen = best.clone();
    if effective(best) == trust_rank(Some(VERIFIED_NEW_ROOT)) {
        chosen.verification = Some(VERIFIED_NEW_ROOT.to_string());
    }
    chosen
}

/// Everything learned about one passage (one text) while reading the searches.
struct Gathered {
    copies: Vec<Chunk>,
    rrf_score: f64,
    found_by: Vec<usize>,
    first_round: usize,
    best_rank: usize,
}

/// The order of the `rrf` pass: fused score, best first; then best rank;
/// then chunk id, so the order is repeatable.
fn rrf_order(a: &Fused, b: &Fused) -> Ordering {
    b.rrf_score
        .partial_cmp(&a.rrf_score)
        .unwrap_or(Ordering::Equal)
        .then_with(|| a.best_rank.cmp(&b.best_rank))
        .then_with(|| a.chunk.chunk_id.cmp(&b.chunk.chunk_id))
}

/// Combine several searches into one pool of at most `answer_k` passages.
///
/// Passages marked `failed_proof` are always dropped (before ranks are
/// counted); passages with the same text are one passage (see `pick_copy`).
/// The pool is filled in three passes, each recorded in `via`:
/// 1. `question`: the question's own search, its best `keep_question`;
/// 2. `coverage`: rank 1 of every other search, then rank 2, and so on up
///    to `keep_per_query` each. The newest follow-ups come first (latest
///    round first, in search order within a round), then the planned
///    searches in search order: a later hop's passage is usually found by
///    one query only, and a pure score ranking would push it out;
/// 3. `rrf`: the rest, by fused score (see `rrf_order`).
///
/// The pool is returned in the order it was filled, so the numbers the
/// language model sees follow the chain of searches instead of the fused
/// score; each passage still carries its `rrf_score`.
pub fn fuse(searches: &[SearchHits], limits: FuseLimits) -> Vec<Fused> {
    let mut gathered: Vec<Gathered> = Vec::new();
    let mut by_text: HashMap<String, usize> = HashMap::new();
    // Each search's passages as indexes into `gathered`, best first.
    let mut ranked: Vec<Vec<usize>> = Vec::with_capacity(searches.len());

    for search in searches {
        let mut list: Vec<usize> = Vec::new();
        let usable = search
            .chunks
            .iter()
            .filter(|chunk| chunk.verification.as_deref() != Some(FAILED_PROOF));
        for chunk in usable {
            let id = *by_text.entry(text_key(&chunk.text)).or_insert_with(|| {
                gathered.push(Gathered {
                    copies: Vec::new(),
                    rrf_score: 0.0,
                    found_by: Vec::new(),
                    first_round: usize::MAX,
                    best_rank: usize::MAX,
                });
                gathered.len() - 1
            });
            gathered[id].copies.push(chunk.clone());
            if list.contains(&id) {
                continue; // the same text twice in one search ranks once
            }
            list.push(id);
            let rank = list.len();
            let passage = &mut gathered[id];
            passage.rrf_score += 1.0 / (RRF_K + rank as f64);
            passage.found_by.push(search.index);
            passage.first_round = passage.first_round.min(search.round);
            passage.best_rank = passage.best_rank.min(rank);
        }
        ranked.push(list);
    }

    let candidates: Vec<Fused> = gathered
        .into_iter()
        .map(|mut passage| {
            passage.found_by.sort_unstable();
            Fused {
                chunk: pick_copy(&passage.copies),
                via: Via::Rrf,
                rrf_score: passage.rrf_score,
                found_by: passage.found_by,
                first_round: passage.first_round,
                best_rank: passage.best_rank,
            }
        })
        .collect();

    let answer_k = limits.answer_k;
    let mut pool: Vec<(usize, Via)> = Vec::new();
    let take = |pool: &mut Vec<(usize, Via)>, id: usize, via: Via| {
        if pool.len() < answer_k && !pool.iter().any(|(taken, _)| *taken == id) {
            pool.push((id, via));
        }
    };

    // 1. The question's own search.
    for (search, list) in searches.iter().zip(&ranked) {
        if search.origin == Origin::Question {
            for &id in list.iter().take(limits.keep_question) {
                take(&mut pool, id, Via::Question);
            }
        }
    }

    // 2. Coverage: follow-ups before planned searches, the latest round
    //    first, and in search order within a round. (Planned searches all
    //    run in round 1, so among them only the search order counts.)
    let mut others: Vec<(&SearchHits, &Vec<usize>)> = searches
        .iter()
        .zip(&ranked)
        .filter(|(search, _)| search.origin != Origin::Question)
        .collect();
    others.sort_by_key(|(search, _)| {
        (
            search.origin == Origin::Plan,
            Reverse(search.round),
            search.index,
        )
    });
    for depth in 0..limits.keep_per_query {
        for (_, list) in &others {
            if let Some(&id) = list.get(depth) {
                take(&mut pool, id, Via::Coverage);
            }
        }
    }

    // 3. The rest by fused score.
    let mut by_score: Vec<usize> = (0..candidates.len()).collect();
    by_score.sort_by(|&a, &b| rrf_order(&candidates[a], &candidates[b]));
    for id in by_score {
        take(&mut pool, id, Via::Rrf);
    }

    // The pool in the order it was filled (`take` never adds a passage twice).
    let mut candidates: Vec<Option<Fused>> = candidates.into_iter().map(Some).collect();
    pool.into_iter()
        .map(|(id, via)| {
            let mut passage = candidates[id].take().expect("each passage is taken once");
            passage.via = via;
            passage
        })
        .collect()
}

/// Parse a run of digits (nothing else) as a number.
fn parse_number(text: &str) -> Option<i64> {
    let text = text.trim();
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// The passage numbers in `[n]` and `[n, m, …]` markers of `text`, in the
/// order they first appear, each once. Brackets holding anything other than
/// comma-separated numbers are ignored.
pub fn parse_markers(text: &str) -> Vec<i64> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        let after = &rest[open + 1..];
        let Some(close) = after.find(']') else {
            break;
        };
        let numbers: Option<Vec<i64>> = after[..close].split(',').map(parse_number).collect();
        match numbers {
            Some(numbers) => {
                for n in numbers {
                    if !found.contains(&n) {
                        found.push(n);
                    }
                }
                rest = &after[close + 1..];
            }
            // Not a marker; look again just after this `[` (it may open
            // something like "[[2]").
            None => rest = after,
        }
    }
    found
}

/// Split the answer's cited numbers into valid ones (placed in the prompt,
/// i.e. in `shown`) and rejected ones. Each number appears once, in the
/// order cited.
pub fn check_citations(listed: &[i64], shown: &[usize]) -> (Vec<usize>, Vec<i64>) {
    let (mut valid, mut rejected) = (Vec::new(), Vec::new());
    for &n in listed {
        match usize::try_from(n).ok().filter(|n| shown.contains(n)) {
            Some(n) if !valid.contains(&n) => valid.push(n),
            Some(_) => {}
            None if !rejected.contains(&n) => rejected.push(n),
            None => {}
        }
    }
    (valid, rejected)
}

/// Lowercase words only: apostrophes removed ("don't" becomes "dont"),
/// every other non-alphanumeric character a space, spaces squeezed.
fn plain_words(text: &str) -> String {
    let mapped: String = text
        .to_lowercase()
        .chars()
        .filter(|c| *c != '\'' && *c != '\u{2019}')
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect();
    squeeze(&mapped)
}

/// Whole answers that mean "unknown", after `plain_words`.
const UNKNOWN_ANSWERS: &[&str] = &[
    "",
    "unknown",
    "not known",
    "answer unknown",
    "the answer is unknown",
    "no answer",
    "n a",
    "cannot be determined",
    "can not be determined",
    "cannot determine",
    "not enough information",
    "insufficient information",
    "not mentioned",
    "not stated",
    "not specified",
    "not provided",
    "not given",
    "not available",
    "i dont know",
    "i do not know",
];

/// Openings of a sentence that means "unknown", after `plain_words`.
const UNKNOWN_OPENINGS: &[&str] = &[
    "the passages do not",
    "the passages dont",
    "the passages does not",
    "the passage does not",
    "the passage doesnt",
    "the provided passages do not",
    "the given passages do not",
    "none of the passages",
    "the context does not",
    "the context doesnt",
    "the provided context does not",
    "the text does not",
    "the documents do not",
    "the evidence does not",
    "there is no information",
    "there is not enough information",
    "there is insufficient information",
    "no information",
    "not enough information",
    "insufficient information",
    "it cannot be determined",
    "cannot be determined",
    "the answer cannot be determined",
    "it is not possible to determine",
    "i dont know",
    "i do not know",
    "unknown based on",
];

/// Whether an answer says the passages do not give the answer ("unknown",
/// "The passages do not say", "Cannot be determined.", an empty answer, …),
/// ignoring case and punctuation. Such an answer needs no citation.
pub fn is_unknown(answer: &str) -> bool {
    let words = plain_words(answer);
    if UNKNOWN_ANSWERS.contains(&words.as_str()) {
        return true;
    }
    if UNKNOWN_OPENINGS
        .iter()
        .any(|opening| words == *opening || words.starts_with(&format!("{} ", opening)))
    {
        return true;
    }
    // "Unknown." or "Unknown (the passages ...)", but not a title such as
    // "Unknown Pleasures".
    let lower = answer.trim().to_lowercase();
    lower
        .strip_prefix("unknown")
        .and_then(|rest| rest.trim_start().chars().next())
        .is_some_and(|next| ".,;:(-\u{2013}\u{2014}".contains(next))
}

/// Lowercase alphanumeric words of `text`, split at everything else.
fn word_list(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_string)
        .collect()
}

/// Every run of `n` consecutive words in any of `texts`, joined by spaces.
fn word_runs(texts: &[&str], n: usize) -> HashSet<String> {
    let mut runs = HashSet::new();
    for text in texts {
        for run in word_list(text).windows(n) {
            runs.insert(run.join(" "));
        }
    }
    runs
}

/// Whether a follow-up `query` repeats `run_words` consecutive words of one
/// of this node's own passages (`local_texts`) that appear neither in the
/// question nor in any peer's passage (`public_texts`). Such a query could
/// carry private text to peers, so it must stay local.
///
/// Words are compared lowercase, with punctuation ignored.
pub fn copies_local_text(
    query: &str,
    local_texts: &[&str],
    public_texts: &[&str],
    run_words: usize,
) -> bool {
    let words = word_list(query);
    if run_words == 0 || words.len() < run_words {
        return false;
    }
    let local = word_runs(local_texts, run_words);
    let public = word_runs(public_texts, run_words);
    words.windows(run_words).any(|run| {
        let run = run.join(" ");
        local.contains(&run) && !public.contains(&run)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn clipping_cuts_at_the_last_space_before_the_limit() {
        assert_eq!(clip_query("hello world foo", 20), "hello world foo");
        assert_eq!(clip_query("hello world foo", 11), "hello world");
        assert_eq!(clip_query("hello world foo", 10), "hello");
        // No space before the limit: a hard cut.
        assert_eq!(clip_query("abcdefghij", 4), "abcd");
    }

    #[test]
    fn clipping_counts_characters_not_bytes() {
        // Each of these letters takes 2 or 3 bytes in UTF-8.
        assert_eq!(clip_query("éééé ééé", 6), "éééé");
        assert_eq!(clip_query("नमस्ते दुनिया", 7), "नमस्ते");
        assert_eq!(clip_query("東京都の人口", 3), "東京都");
        assert_eq!(clip_query("東京都の人口", 3).chars().count(), 3);
    }

    #[test]
    fn normalizing_ignores_case_spaces_and_trailing_marks() {
        assert_eq!(
            normalize_query("  Who   directed Sinister?! "),
            "who directed sinister"
        );
        assert_eq!(normalize_query("Sinister ."), "sinister");
        assert_eq!(normalize_query("???"), "");
    }

    #[test]
    fn word_sets_ignore_order_and_connecting_words() {
        assert_eq!(
            word_set_key("birthplace of Scott Derrickson"),
            word_set_key("Scott Derrickson birthplace?")
        );
        assert_ne!(
            word_set_key("where was Ed Wood born"),
            word_set_key("when was Ed Wood born")
        );
        assert_eq!(word_set_key("the of"), "");
    }

    #[test]
    fn cleaning_drops_empty_duplicate_and_extra_queries() {
        let searched = strings(&["Which country was the director of Sinister born in?"]);
        let candidates = strings(&[
            "   ",
            "which country was the director of sinister born in",
            "director of Sinister",
            "Sinister   director",
            "Scott Derrickson birthplace",
            "birthplace of Scott Derrickson",
            "Ed Wood nationality",
        ]);
        let (kept, dropped) = clean_queries(&candidates, &searched, 2, 300);
        assert_eq!(
            kept,
            strings(&["director of Sinister", "Scott Derrickson birthplace"])
        );
        let reasons: Vec<DropReason> = dropped.iter().map(|d| d.reason).collect();
        assert_eq!(
            reasons,
            vec![
                DropReason::Empty,
                DropReason::Duplicate,
                DropReason::Duplicate,
                DropReason::Duplicate,
                DropReason::OverLimit
            ]
        );
        assert_eq!(dropped[3].query, "birthplace of Scott Derrickson");
    }

    #[test]
    fn cleaning_squeezes_and_clips() {
        let long = "word ".repeat(100);
        let (kept, _) = clean_queries(&strings(&["  a   b  ", long.as_str()]), &[], 5, 22);
        assert_eq!(kept[0], "a b");
        assert!(kept[1].chars().count() <= 22);
        assert!(!kept[1].ends_with(' '));
    }

    #[test]
    fn text_keys_are_sha256_hex() {
        assert_eq!(text_key("same"), text_key("same"));
        assert_ne!(text_key("same"), text_key("other"));
        assert_eq!(
            text_key(""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    fn passage(id: &str, holder: &str, label: &str) -> Chunk {
        Chunk {
            chunk_id: id.to_string(),
            source: "doc".to_string(),
            text: format!("text of {}", id),
            endpoint_id: Some(holder.to_string()),
            verification: Some(label.to_string()),
            ..Default::default()
        }
    }

    fn hits<'a>(index: usize, round: usize, origin: Origin, chunks: &'a [Chunk]) -> SearchHits<'a> {
        SearchHits {
            index,
            round,
            origin,
            chunks,
        }
    }

    fn ids(pool: &[Fused]) -> Vec<&str> {
        pool.iter().map(|p| p.chunk.chunk_id.as_str()).collect()
    }

    #[test]
    fn coverage_keeps_a_second_hop_passage_that_plain_fusion_drops() {
        let local = |id: &str| passage(id, "me", LOCAL);
        let question = vec![local("a"), local("b"), local("c"), local("d")];
        let plan = question.clone();
        let followup = vec![local("e")];
        let searches = [
            hits(0, 1, Origin::Question, &question),
            hits(1, 1, Origin::Plan, &plan),
            hits(2, 2, Origin::Followup, &followup),
        ];
        let limits = FuseLimits {
            answer_k: 3,
            keep_question: 1,
            keep_per_query: 1,
        };
        let pool = fuse(&searches, limits);
        // Pure fusion would keep a, b, c: e scores 1/61, c scores 2/63.
        // The pool comes in the order it was filled.
        assert_eq!(ids(&pool), vec!["a", "e", "b"]);
        let vias: Vec<Via> = pool.iter().map(|p| p.via).collect();
        assert_eq!(vias, vec![Via::Question, Via::Coverage, Via::Rrf]);
        assert_eq!(pool[0].found_by, vec![0, 1]);
        assert_eq!(pool[1].found_by, vec![2]);
        assert_eq!(pool[1].first_round, 2);
        assert_eq!(pool[1].best_rank, 1);
        assert!((pool[0].rrf_score - 2.0 / 61.0).abs() < 1e-12);
        assert!((pool[2].rrf_score - 2.0 / 62.0).abs() < 1e-12);
    }

    #[test]
    fn coverage_takes_the_newest_follow_ups_first_and_numbers_follow_the_fill() {
        let local = |id: &str| passage(id, "me", LOCAL);
        let question = vec![local("q1"), local("g1"), local("q3")];
        let plan_a = vec![local("p1")];
        let plan_b = vec![local("p2")];
        let round_two = vec![local("f2")];
        let round_three_a = vec![local("g1"), local("x")];
        let round_three_b = vec![local("g2")];
        let searches = [
            hits(0, 1, Origin::Question, &question),
            hits(1, 1, Origin::Plan, &plan_a),
            hits(2, 1, Origin::Plan, &plan_b),
            hits(3, 2, Origin::Followup, &round_two),
            hits(4, 3, Origin::Followup, &round_three_a),
            hits(5, 3, Origin::Followup, &round_three_b),
        ];
        let limits = FuseLimits {
            answer_k: 5,
            keep_question: 1,
            keep_per_query: 1,
        };
        let pool = fuse(&searches, limits);
        // Round 3's follow-ups (in search order), then round 2's, then the
        // planned searches: the newest follow-up's rank 1 (g2) gets a place,
        // and the second planned search's rank 1 (p2) finds none left.
        assert_eq!(ids(&pool), vec!["q1", "g1", "g2", "f2", "p1"]);
        let vias: Vec<Via> = pool.iter().map(|p| p.via).collect();
        assert_eq!(
            vias,
            vec![
                Via::Question,
                Via::Coverage,
                Via::Coverage,
                Via::Coverage,
                Via::Coverage
            ]
        );
        // Numbered in fill order, not by fused score: g1, found by the
        // question and by a follow-up, outscores q1 but comes second.
        assert_eq!(pool[1].found_by, vec![0, 4]);
        assert!(pool[1].rrf_score > pool[0].rrf_score);
        assert!((pool[1].rrf_score - (1.0 / 62.0 + 1.0 / 61.0)).abs() < 1e-12);

        // With room for every coverage place, the rest follow by fused score
        // (x: rank 2 of one search, 1/62; q3: rank 3, 1/63).
        let roomy = FuseLimits {
            answer_k: 8,
            ..limits
        };
        let pool = fuse(&searches, roomy);
        assert_eq!(
            ids(&pool),
            vec!["q1", "g1", "g2", "f2", "p1", "p2", "x", "q3"]
        );
        assert_eq!(pool[5].via, Via::Coverage);
        assert!(pool[6..].iter().all(|p| p.via == Via::Rrf));
    }

    #[test]
    fn one_search_gives_plain_rags_passages_in_their_order() {
        let chunks: Vec<Chunk> = (0..8)
            .map(|i| passage(&format!("c{}", i), "peer", VERIFIED))
            .collect();
        let searches = [hits(0, 1, Origin::Question, &chunks)];
        let limits = FuseLimits {
            answer_k: 8,
            keep_question: 4,
            keep_per_query: 1,
        };
        let pool = fuse(&searches, limits);
        let expected: Vec<&str> = chunks.iter().map(|c| c.chunk_id.as_str()).collect();
        assert_eq!(ids(&pool), expected);
        assert!(pool[..4].iter().all(|p| p.via == Via::Question));
        assert!(pool[4..].iter().all(|p| p.via == Via::Rrf));
    }

    #[test]
    fn same_text_keeps_the_most_trusted_holder() {
        let mut from_new = passage("x", "peer-b", VERIFIED_NEW_ROOT);
        let mut from_peer = passage("x", "peer-a", VERIFIED);
        let mut from_me = passage("x-local", "me", LOCAL);
        from_new.text = "shared".to_string();
        from_peer.text = "shared".to_string();
        from_me.text = "shared".to_string();
        let first = vec![from_new.clone(), passage("y", "peer-a", VERIFIED)];
        let second = vec![from_peer.clone()];
        let third = vec![from_me];
        let limits = FuseLimits {
            answer_k: 5,
            keep_question: 2,
            keep_per_query: 1,
        };

        let two = [
            hits(0, 1, Origin::Question, &first),
            hits(1, 1, Origin::Plan, &second),
        ];
        let pool = fuse(&two, limits);
        assert_eq!(pool.len(), 2);
        let shared = pool.iter().find(|p| p.chunk.text == "shared").unwrap();
        assert_eq!(shared.chunk.endpoint_id.as_deref(), Some("peer-a"));
        assert_eq!(shared.chunk.verification.as_deref(), Some(VERIFIED));
        assert_eq!(shared.found_by, vec![0, 1]);

        let three = [
            hits(0, 1, Origin::Question, &first),
            hits(1, 1, Origin::Plan, &second),
            hits(2, 2, Origin::Followup, &third),
        ];
        let pool = fuse(&three, limits);
        let shared = pool.iter().find(|p| p.chunk.text == "shared").unwrap();
        assert_eq!(shared.chunk.chunk_id, "x-local");
        assert_eq!(shared.chunk.verification.as_deref(), Some(LOCAL));
        assert_eq!(shared.found_by, vec![0, 1, 2]);
    }

    #[test]
    fn a_peer_passage_seen_with_two_labels_keeps_the_cautious_one() {
        let first = vec![passage("x", "peer-a", VERIFIED)];
        let second = vec![passage("x", "peer-a", VERIFIED_NEW_ROOT)];
        let searches = [
            hits(0, 1, Origin::Question, &first),
            hits(1, 2, Origin::Followup, &second),
        ];
        let limits = FuseLimits {
            answer_k: 5,
            keep_question: 4,
            keep_per_query: 1,
        };
        let pool = fuse(&searches, limits);
        assert_eq!(pool.len(), 1);
        assert_eq!(
            pool[0].chunk.verification.as_deref(),
            Some(VERIFIED_NEW_ROOT)
        );
    }

    #[test]
    fn failed_proofs_are_always_dropped_and_do_not_take_a_rank() {
        let chunks = vec![
            passage("bad", "peer-a", FAILED_PROOF),
            passage("good", "peer-a", VERIFIED),
        ];
        let searches = [hits(0, 1, Origin::Question, &chunks)];
        let limits = FuseLimits {
            answer_k: 5,
            keep_question: 4,
            keep_per_query: 1,
        };
        let pool = fuse(&searches, limits);
        assert_eq!(ids(&pool), vec!["good"]);
        assert_eq!(pool[0].best_rank, 1);
    }

    #[test]
    fn markers_are_parsed_in_order_once_each() {
        assert_eq!(parse_markers("Both [1][2], see [2, 3]."), vec![1, 2, 3]);
        assert_eq!(parse_markers("[[4]] and [ 5 ,6 ]"), vec![4, 5, 6]);
        assert!(parse_markers("[a] [1-2] [] [-1] [+2] no markers").is_empty());
        assert_eq!(parse_markers("unclosed [7"), Vec::<i64>::new());
    }

    #[test]
    fn citations_must_have_been_shown() {
        let (valid, rejected) = check_citations(&[1, 9, 2, 1, -3, 0, 9], &[1, 2, 3]);
        assert_eq!(valid, vec![1, 2]);
        assert_eq!(rejected, vec![9, -3, 0]);
    }

    #[test]
    fn unknown_answers_are_recognised_in_many_phrasings() {
        for answer in [
            "",
            "Unknown",
            "unknown.",
            "UNKNOWN (the passages do not say)",
            "Not known",
            "Cannot be determined.",
            "The passages do not say.",
            "The passages don't contain this information.",
            "The context does not mention it",
            "There is no information about this.",
            "I don't know",
        ] {
            assert!(is_unknown(answer), "{:?} should count as unknown", answer);
        }
        for answer in ["American", "Unknown Pleasures", "Scott Derrickson", "no"] {
            assert!(!is_unknown(answer), "{:?} is an answer", answer);
        }
    }

    #[test]
    fn a_follow_up_copying_private_words_is_caught() {
        let local = ["The secret merger of Acme and Globex closes on 3 March."];
        let public = [
            "Which companies merge?",
            "Acme is a company founded in 1950.",
        ];
        assert!(copies_local_text(
            "when does the secret merger of Acme and Globex close",
            &local,
            &public,
            6
        ));
        // Five words only: under the run length.
        assert!(!copies_local_text(
            "secret merger of Acme and",
            &local,
            &public,
            6
        ));
        // The same run in a peer passage is not secret.
        let shared = ["Peers report: the secret merger of Acme and Globex."];
        assert!(!copies_local_text(
            "the secret merger of Acme and Globex",
            &local,
            &shared,
            6
        ));
        // Punctuation and case do not hide a copy.
        assert!(copies_local_text(
            "SECRET, merger. of Acme and Globex?",
            &local,
            &public,
            6
        ));
    }
}
