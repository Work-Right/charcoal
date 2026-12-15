//! A client for the System One decision-model API, for the eval only
//! (CHAR-407, CHAR-404 Part B).
//!
//! System One is the request format decision models speak: a shared `state`
//! (here, one post) plus up to 26 named `questions`, answered together. It is
//! NOT a chat API: no messages, no streaming, no generated text. Parasail
//! serves Zentropi's CoPE-B-S1 this way, and Jev and Clef use the same format,
//! so this one client is meant to serve all of them. Only `noul` questions are
//! supported: a yes/no statement whose answer is the probability (0–1) that
//! it is true. That is all Charcoal needs today; `choice` and `score` would
//! be added here when a model needs them.
//!
//! Three rules shape it (decided for CHAR-404 Part B, 2026-10-19):
//! - **One post per request.** `state` is never a batch.
//! - **Every request is billed**, including ones that fail or time out. The
//!   [`RequestMeter`] reserves money and a request slot BEFORE each attempt,
//!   retries included, and refuses once a cap is reached.
//! - **The response is untrusted input.** It is parsed strictly; anything
//!   unexpected is an error, never a quiet "no" (fuzzed: `fuzz/fuzz_targets/
//!   systemone_response.rs`).

use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use crate::toxicity::rate_limiter::RateLimiter;

pub const PARASAIL_SYSTEMONE_URL: &str = "https://api.parasail.io/v1/systemone";
/// System One's documented limit on questions per request.
pub const MAX_QUESTIONS: usize = 26;
/// A whole bundle of questions takes longer than one; Parasail's own
/// examples use 30 s as a client timeout.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_RETRIES: u32 = 3;
const INITIAL_BACKOFF: Duration = Duration::from_millis(500);
/// The longest a server's `Retry-After` may make us wait before one retry.
const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);
/// Requests per second. Parasail publishes no rate limit for System One; a
/// probe answered in ~0.2 s. Four a second finishes a 600-post pool in under
/// three minutes per model without hammering a free tier.
const DEFAULT_REQUESTS_PER_SECOND: f64 = 4.0;

/// One yes/no question. `name` keys the answer in the response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoulQuestion {
    pub name: String,
    pub instructions: String,
}

/// Check a question set against the System One rules before any request is
/// made, so a bad set fails once at start-up instead of once per post.
pub fn validate_questions(questions: &[NoulQuestion]) -> Result<()> {
    if questions.is_empty() {
        bail!("a System One request needs at least one question");
    }
    if questions.len() > MAX_QUESTIONS {
        bail!(
            "{} questions is more than System One's limit of {MAX_QUESTIONS}",
            questions.len()
        );
    }
    let mut seen = std::collections::HashSet::new();
    for q in questions {
        if q.name.trim().is_empty() {
            bail!("a System One question has an empty name");
        }
        if q.instructions.trim().is_empty() {
            bail!("System One question {:?} has empty instructions", q.name);
        }
        if !seen.insert(q.name.as_str()) {
            bail!("System One question {:?} is listed twice", q.name);
        }
    }
    Ok(())
}

/// The request body for one post. `noul` questions take `instructions` only:
/// Parasail's docs say `criteria` is for `choice`/`score`, and chat fields
/// (`messages`, `stream`, `temperature`) must not be sent.
pub fn build_request(model: &str, questions: &[NoulQuestion], content: &str) -> serde_json::Value {
    let qs: serde_json::Map<String, serde_json::Value> = questions
        .iter()
        .map(|q| {
            (
                q.name.clone(),
                serde_json::json!({"type": "noul", "instructions": q.instructions}),
            )
        })
        .collect();
    serde_json::json!({
        "model": model,
        "questions": qs,
        // An object, as in the verified 2026-12-15 probe. The docs also allow
        // a bare string; the object names what the text is.
        "state": {"content": content},
    })
}

/// The decoded answers to one request.
#[derive(Debug, Clone, PartialEq)]
pub struct SystemOneResponse {
    /// One entry per question asked. `None` means that question's answer was
    /// missing or malformed: the caller decides whether that sinks the post
    /// (a deciding question) or only marks it incomplete (an explaining one).
    pub answers: BTreeMap<String, Option<f64>>,
    /// Reported input tokens. `None` means unknown, NOT zero (Parasail docs).
    pub input_tokens: Option<u64>,
}

/// Read one `noul` answer. Anything but `{"type":"noul","noul":<0..=1>}` is
/// `None`.
fn decode_noul(answer: &serde_json::Value) -> Option<f64> {
    if answer.get("type").and_then(|t| t.as_str()) != Some("noul") {
        return None;
    }
    let p = answer.get("noul")?.as_f64()?;
    (p.is_finite() && (0.0..=1.0).contains(&p)).then_some(p)
}

/// Parse a response body strictly.
///
/// Whole-response errors (the shape changed, or it is not our answer): not a
/// JSON object; `model` missing or not the model we asked; `answers` missing
/// or not an object; an answer for a question we did not ask. A single
/// malformed answer is NOT a whole-response error: it comes back as `None`.
pub fn parse_response(
    body: &str,
    expected_model: &str,
    asked: &[NoulQuestion],
) -> Result<SystemOneResponse> {
    let v: serde_json::Value =
        serde_json::from_str(body).context("System One response is not JSON")?;
    let obj = v
        .as_object()
        .context("System One response is not a JSON object")?;
    match obj.get("model").and_then(|m| m.as_str()) {
        Some(m) if m == expected_model => {}
        other => bail!("System One response is for model {other:?}, not {expected_model:?}"),
    }
    let raw = obj
        .get("answers")
        .and_then(|a| a.as_object())
        .context("System One response has no answers object")?;
    if let Some(extra) = raw.keys().find(|k| !asked.iter().any(|q| &q.name == *k)) {
        bail!("System One response answers a question we did not ask: {extra:?}");
    }
    let answers = asked
        .iter()
        .map(|q| (q.name.clone(), raw.get(&q.name).and_then(decode_noul)))
        .collect();
    let input_tokens = obj
        .get("usage")
        .and_then(|u| u.get("input_tokens"))
        .and_then(|t| t.as_u64());
    Ok(SystemOneResponse {
        answers,
        input_tokens,
    })
}

/// Returned (and never retried) once a [`RequestMeter`] cap is reached. The
/// eval runner treats it like the RunPod cost ceiling: stop this model,
/// record nothing for the refused post.
#[derive(Debug, thiserror::Error)]
#[error("System One cap reached: {what} (non-retryable)")]
pub struct SystemOneCapReached {
    pub what: String,
}

/// An upper bound on a request's input tokens, reserved before the response
/// says how many it really was: one token per UTF-8 byte (a byte-level
/// tokenizer never makes more tokens than bytes) plus room for the model's
/// own special tokens. Reserving the bound, not a typical ~4 chars a token,
/// means settling only ever lowers spend, so a request admitted under the cap
/// cannot push spend past it afterwards (Codex review). At S1's price the
/// over-reservation is fractions of a cent.
pub fn estimate_tokens(request_bytes: usize) -> u64 {
    request_bytes as u64 + 64
}

fn usd_for(tokens: u64, usd_per_million_tokens: f64) -> f64 {
    tokens as f64 * usd_per_million_tokens / 1_000_000.0
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct MeterState {
    requests: u64,
    spent_usd: f64,
}

/// The client-side spend and request cap. Every attempt reserves a request
/// slot and its estimated cost BEFORE it is sent, so a request that fails or
/// times out is still counted, as Part B decided. When the response reports
/// its real token count, [`RequestMeter::settle`] swaps the estimate for it.
#[derive(Debug)]
pub struct RequestMeter {
    max_requests: u64,
    cap_usd: f64,
    usd_per_million_tokens: f64,
    state: Mutex<MeterState>,
}

impl RequestMeter {
    /// A non-finite or negative cap or price fails closed: cap 0, and an
    /// unknown price counts as very expensive.
    pub fn new(max_requests: u64, cap_usd: f64, usd_per_million_tokens: f64) -> Self {
        let cap_usd = if cap_usd.is_finite() && cap_usd >= 0.0 {
            cap_usd
        } else {
            0.0
        };
        let usd_per_million_tokens =
            if usd_per_million_tokens.is_finite() && usd_per_million_tokens >= 0.0 {
                usd_per_million_tokens
            } else {
                f64::MAX
            };
        Self {
            max_requests,
            cap_usd,
            usd_per_million_tokens,
            state: Mutex::new(MeterState::default()),
        }
    }

    /// Reserve one request estimated at `est_tokens`. Refuses, reserving
    /// nothing, when it would pass either cap.
    pub fn admit(&self, est_tokens: u64) -> std::result::Result<(), SystemOneCapReached> {
        let mut s = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if s.requests >= self.max_requests {
            return Err(SystemOneCapReached {
                what: format!("{} of {} requests used", s.requests, self.max_requests),
            });
        }
        let cost = usd_for(est_tokens, self.usd_per_million_tokens);
        // Never NaN: `new` cleans the cap and price, so spend and cost are
        // finite or +inf, and +inf correctly refuses.
        if s.spent_usd + cost > self.cap_usd {
            return Err(SystemOneCapReached {
                what: format!(
                    "${:.6} spent, next request ~${cost:.6}, cap ${:.4}",
                    s.spent_usd, self.cap_usd
                ),
            });
        }
        s.requests += 1;
        s.spent_usd += cost;
        Ok(())
    }

    /// Replace a request's estimate with its reported token count. Unknown
    /// usage keeps the (high) estimate.
    pub fn settle(&self, est_tokens: u64, actual_tokens: Option<u64>) {
        let Some(actual) = actual_tokens else { return };
        let mut s = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let delta = usd_for(actual, self.usd_per_million_tokens)
            - usd_for(est_tokens, self.usd_per_million_tokens);
        s.spent_usd = (s.spent_usd + delta).max(0.0);
    }

    pub fn requests(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .requests
    }

    pub fn spent_usd(&self) -> f64 {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .spent_usd
    }
}

/// `Retry-After` in its whole-seconds form. The HTTP-date form is rare for
/// APIs and not worth a date parser; it falls back to our own backoff.
fn parse_retry_after(value: &str) -> Option<Duration> {
    value.trim().parse::<u64>().ok().map(Duration::from_secs)
}

/// How long to wait before a retry. The server's `Retry-After` wins (capped);
/// otherwise our backoff plus up to half again as jitter.
fn retry_delay(backoff: Duration, retry_after: Option<Duration>, jitter: f64) -> Duration {
    match retry_after {
        Some(wait) => wait.min(MAX_RETRY_AFTER),
        None => backoff.mul_f64(1.0 + 0.5 * jitter.clamp(0.0, 1.0)),
    }
}

/// A fraction in [0, 1) for jitter, from the clock: it only has to differ
/// between clients, not be unpredictable.
fn jitter_fraction() -> f64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    f64::from(nanos) / 1_000_000_000.0
}

/// Which HTTP failures are worth another (billed) attempt: rate limiting and
/// server errors. Everything else (bad key, bad request, unknown route) gets
/// the same answer every time.
fn is_retryable(status: u16) -> bool {
    status == 429 || (500..600).contains(&status)
}

enum Attempt {
    Retry(anyhow::Error, Option<Duration>),
    Fatal(anyhow::Error),
}

pub struct SystemOneClient {
    http: reqwest::Client,
    url: String,
    api_key: String,
    model: String,
    meter: std::sync::Arc<RequestMeter>,
    limiter: RateLimiter,
    initial_backoff: Duration,
}

impl SystemOneClient {
    pub fn new(
        url: String,
        api_key: String,
        model: String,
        meter: std::sync::Arc<RequestMeter>,
    ) -> Result<Self> {
        if api_key.trim().is_empty() {
            bail!("the System One API key is empty");
        }
        if model.trim().is_empty() {
            bail!("the System One model id is empty");
        }
        let parsed = reqwest::Url::parse(&url).context("System One url is not a valid URL")?;
        let mut builder = reqwest::Client::builder().timeout(REQUEST_TIMEOUT);
        // On macOS reqwest's system-proxy lookup stalls ~58 s per request to a
        // loopback mock server. Skip the proxy for loopback hosts only.
        if matches!(
            parsed.host_str(),
            Some("127.0.0.1" | "localhost" | "[::1]" | "::1")
        ) {
            builder = builder.no_proxy();
        }
        Ok(Self {
            http: builder
                .build()
                .context("building the System One HTTP client")?,
            url,
            api_key,
            model,
            meter,
            limiter: RateLimiter::new(DEFAULT_REQUESTS_PER_SECOND),
            initial_backoff: INITIAL_BACKOFF,
        })
    }

    /// Shorter waits for tests; production keeps 500 ms doubling.
    pub fn with_backoff(mut self, initial: Duration) -> Self {
        self.initial_backoff = initial;
        self
    }

    /// A different pace, for tests.
    pub fn with_rate(mut self, requests_per_second: f64) -> Self {
        self.limiter = RateLimiter::new(requests_per_second);
        self
    }

    pub fn meter(&self) -> &RequestMeter {
        &self.meter
    }

    async fn send_once(&self, body: &str, est_tokens: u64) -> std::result::Result<String, Attempt> {
        // Reserve before sending: a request that then fails is still billed.
        self.meter
            .admit(est_tokens)
            .map_err(|e| Attempt::Fatal(e.into()))?;
        self.limiter.acquire().await;
        let resp = self
            .http
            .post(&self.url)
            .bearer_auth(&self.api_key)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body.to_string())
            .send()
            .await
            .map_err(|e| {
                Attempt::Retry(
                    anyhow::Error::new(e).context("reaching the System One API"),
                    None,
                )
            })?;
        let status = resp.status();
        let retry_after = resp
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(parse_retry_after);
        let text = resp.text().await.unwrap_or_default();
        if status.is_success() {
            return Ok(text);
        }
        // An HTML/CDN error page can be huge; keep error rows readable.
        let err = anyhow::anyhow!(
            "System One API error {status}: {}",
            crate::output::truncate_chars(&text, 300)
        );
        if is_retryable(status.as_u16()) {
            Err(Attempt::Retry(err, retry_after))
        } else {
            Err(Attempt::Fatal(err))
        }
    }

    /// Ask `questions` about one post. Retries rate limits and server errors
    /// (each retry is metered); a malformed body is not retried, since the
    /// same request gets the same shape.
    pub async fn ask(
        &self,
        questions: &[NoulQuestion],
        content: &str,
    ) -> Result<SystemOneResponse> {
        validate_questions(questions)?;
        let body = build_request(&self.model, questions, content).to_string();
        let est = estimate_tokens(body.len());
        let mut backoff = self.initial_backoff;
        let mut attempt = 0;
        let text = loop {
            match self.send_once(&body, est).await {
                Ok(text) => break text,
                Err(Attempt::Retry(e, retry_after)) if attempt < MAX_RETRIES => {
                    attempt += 1;
                    let wait = retry_delay(backoff, retry_after, jitter_fraction());
                    tracing::debug!(attempt, wait_ms = wait.as_millis() as u64, error = %e, "System One retry");
                    tokio::time::sleep(wait).await;
                    backoff *= 2;
                }
                Err(Attempt::Retry(e, _)) | Err(Attempt::Fatal(e)) => return Err(e),
            }
        };
        let parsed = parse_response(&text, &self.model, questions)?;
        self.meter.settle(est, parsed.input_tokens);
        Ok(parsed)
    }
}

#[cfg(test)]
mod props {
    use super::*;
    use proptest::prelude::*;

    fn question_set() -> impl Strategy<Value = Vec<NoulQuestion>> {
        prop::collection::btree_set("[a-z_]{1,12}", 1..=MAX_QUESTIONS).prop_flat_map(|names| {
            let names: Vec<String> = names.into_iter().collect();
            let n = names.len();
            prop::collection::vec(".{1,40}", n).prop_map(move |ins| {
                names
                    .iter()
                    .zip(ins)
                    .map(|(name, i)| NoulQuestion {
                        name: name.clone(),
                        instructions: format!("Q {i}"),
                    })
                    .collect()
            })
        })
    }

    proptest! {
        // Invariant: the request asks exactly the given questions, each as a
        // `noul` with its own instructions and NO criteria, carries the post
        // verbatim in state.content, and contains no chat-only fields.
        #[test]
        fn request_carries_exactly_the_questions_and_the_post(
            qs in question_set(), content in ".{0,200}", model in "[a-z/-]{1,30}"
        ) {
            let r = build_request(&model, &qs, &content);
            prop_assert_eq!(r["model"].as_str(), Some(model.as_str()));
            prop_assert_eq!(r["state"]["content"].as_str(), Some(content.as_str()));
            let got = r["questions"].as_object().unwrap();
            prop_assert_eq!(got.len(), qs.len());
            for q in &qs {
                let g = &got[&q.name];
                prop_assert_eq!(g["type"].as_str(), Some("noul"));
                prop_assert_eq!(g["instructions"].as_str(), Some(q.instructions.as_str()));
                prop_assert!(g.get("criteria").is_none());
            }
            let top: Vec<&String> = r.as_object().unwrap().keys().collect();
            prop_assert_eq!(top.len(), 3, "only model, questions, state: {:?}", top);
        }

        // Invariant: a well-formed answer to every asked question round-trips
        // to its probability, and reported usage is read as given.
        #[test]
        fn well_formed_answers_round_trip(
            qs in question_set(),
            probs in prop::collection::vec(0.0f64..=1.0, MAX_QUESTIONS),
            tokens in prop::option::of(0u64..10_000_000),
        ) {
            let mut answers = serde_json::Map::new();
            for (q, p) in qs.iter().zip(&probs) {
                answers.insert(q.name.clone(), serde_json::json!({"type": "noul", "noul": p}));
            }
            let mut body = serde_json::json!({"model": "m", "answers": answers});
            if let Some(t) = tokens {
                body["usage"] = serde_json::json!({"input_tokens": t, "output_tokens": 0});
            }
            let parsed = parse_response(&body.to_string(), "m", &qs).unwrap();
            prop_assert_eq!(parsed.input_tokens, tokens);
            prop_assert_eq!(parsed.answers.len(), qs.len());
            // serde_json's default float parsing can be off in the last
            // bit; real answers carry four decimals, so 1e-12 is exact enough.
            for (q, p) in qs.iter().zip(&probs) {
                let got = parsed.answers[&q.name];
                prop_assert!(got.is_some_and(|g| (g - p).abs() < 1e-12), "{:?} vs {}", got, p);
            }
        }

        // Invariant: one malformed or missing answer never borrows another
        // question's value and never sinks the others: it alone is None.
        #[test]
        fn a_bad_answer_is_none_and_the_rest_survive(
            qs in question_set(),
            pick in any::<prop::sample::Index>(),
            bad in prop_oneof![
                Just(serde_json::json!({"type": "noul", "noul": 1.5})),
                Just(serde_json::json!({"type": "noul", "noul": -0.01})),
                Just(serde_json::json!({"type": "noul", "noul": "0.9"})),
                Just(serde_json::json!({"type": "noul"})),
                Just(serde_json::json!({"type": "choice", "noul": 0.9})),
                Just(serde_json::json!({"noul": 0.9})),
                Just(serde_json::json!(0.9)),
                Just(serde_json::Value::Null),
            ],
            missing in any::<bool>(),
        ) {
            let i = pick.index(qs.len());
            let mut answers = serde_json::Map::new();
            for (j, q) in qs.iter().enumerate() {
                if j != i {
                    answers.insert(q.name.clone(), serde_json::json!({"type": "noul", "noul": 0.25}));
                } else if !missing {
                    answers.insert(q.name.clone(), bad.clone());
                }
            }
            let body = serde_json::json!({"model": "m", "answers": answers}).to_string();
            let parsed = parse_response(&body, "m", &qs).unwrap();
            for (j, q) in qs.iter().enumerate() {
                let want = if j == i { None } else { Some(0.25) };
                prop_assert_eq!(parsed.answers[&q.name], want);
            }
        }

        // Invariant: an answer for the wrong model, or for a question we did
        // not ask, means it is not our answer: the whole response is an error.
        #[test]
        fn wrong_model_or_unasked_question_is_an_error(
            qs in question_set(), other in "[A-Z]{1,8}",
        ) {
            let ok = serde_json::json!({"type": "noul", "noul": 0.5});
            let mut answers = serde_json::Map::new();
            for q in &qs { answers.insert(q.name.clone(), ok.clone()); }
            let wrong_model = serde_json::json!({"model": "x", "answers": answers.clone()});
            prop_assert!(parse_response(&wrong_model.to_string(), "m", &qs).is_err());
            // Question names are lowercase, so an uppercase name is never asked.
            answers.insert(other, ok);
            let extra = serde_json::json!({"model": "m", "answers": answers});
            prop_assert!(parse_response(&extra.to_string(), "m", &qs).is_err());
        }

        // Invariant: the parser never panics, whatever the body.
        #[test]
        fn parser_never_panics(body in ".{0,400}", qs in question_set()) {
            let _ = parse_response(&body, "m", &qs);
        }

        // Invariant: the meter never admits more than max_requests attempts,
        // never reserves past the dollar cap, and a refusal reserves nothing.
        #[test]
        fn meter_never_passes_either_cap(
            max in 0u64..50, cap in 0.0f64..0.01, price in 0.0f64..100.0,
            ests in prop::collection::vec(0u64..20_000, 0..80),
        ) {
            let m = RequestMeter::new(max, cap, price);
            let mut admitted = 0u64;
            for e in ests {
                let before = (m.requests(), m.spent_usd());
                if m.admit(e).is_ok() {
                    admitted += 1;
                } else {
                    prop_assert_eq!((m.requests(), m.spent_usd()), before);
                }
                prop_assert!(m.requests() <= max);
                prop_assert!(m.spent_usd() <= cap + 1e-12);
            }
            prop_assert_eq!(admitted, m.requests());
        }

        // Invariant: spending exactly up to the cap is allowed (as in the
        // run budget), so free requests pass even under a $0 cap, until the
        // request cap stops them.
        #[test]
        fn free_requests_pass_a_zero_cap(max in 0u64..20, est in 0u64..1_000_000) {
            let m = RequestMeter::new(max, 0.0, 0.0);
            for _ in 0..max {
                prop_assert!(m.admit(est).is_ok());
            }
            prop_assert!(m.admit(est).is_err());
        }

        // Invariant: settling with the real token count leaves spend equal to
        // what the real counts cost; unknown usage keeps the estimate.
        #[test]
        fn settle_swaps_the_estimate_for_the_real_count(
            est in 0u64..50_000, actual in prop::option::of(0u64..50_000), price in 0.0f64..100.0,
        ) {
            let m = RequestMeter::new(10, f64::MAX, price);
            m.admit(est).unwrap();
            m.settle(est, actual);
            let want = usd_for(actual.unwrap_or(est), price);
            prop_assert!((m.spent_usd() - want).abs() <= 1e-9 * want.max(1.0));
        }

        // Invariant: the token estimate is exactly the byte count (the most
        // tokens a byte-level tokenizer can make) plus 64 for special tokens:
        // never below the bound, and not inflated past it.
        #[test]
        fn token_estimate_is_an_upper_bound(bytes in 0usize..10_000_000) {
            prop_assert_eq!(estimate_tokens(bytes), bytes as u64 + 64);
        }

        // Invariant: when every reported count is within the estimate, the
        // meter's spend never exceeds the cap, even after settling.
        #[test]
        fn settled_spend_stays_under_the_cap(
            cap in 0.0f64..0.001, price in 0.0f64..100.0,
            reqs in prop::collection::vec((0usize..20_000, 0.0f64..=1.0), 0..60),
        ) {
            let m = RequestMeter::new(u64::MAX, cap, price);
            for (bytes, frac) in reqs {
                let est = estimate_tokens(bytes);
                if m.admit(est).is_ok() {
                    m.settle(est, Some((est as f64 * frac) as u64));
                }
                prop_assert!(m.spent_usd() <= cap + 1e-12);
            }
        }

        // Invariant: a server's Retry-After wins but is capped; without one,
        // the wait is the backoff plus at most half again.
        #[test]
        fn retry_delay_bounds(
            backoff_ms in 0u64..100_000, ra in prop::option::of(0u64..10_000), j in -1.0f64..2.0,
        ) {
            let b = Duration::from_millis(backoff_ms);
            let d = retry_delay(b, ra.map(Duration::from_secs), j);
            match ra {
                Some(s) => prop_assert_eq!(d, Duration::from_secs(s).min(MAX_RETRY_AFTER)),
                None => prop_assert!(d >= b && d <= b.mul_f64(1.5)),
            }
        }

        // Invariant: Retry-After reads whole seconds only.
        // (jitter_fraction is checked below; a constant 0.0 would be a legal
        // value, so that one mutant is equivalent.)
        #[test]
        fn retry_after_reads_whole_seconds(n in any::<u64>(), junk in "[a-zA-Z ,:]{1,30}") {
            prop_assert_eq!(parse_retry_after(&format!(" {n} ")), Some(Duration::from_secs(n)));
            prop_assume!(junk.trim().parse::<u64>().is_err());
            prop_assert_eq!(parse_retry_after(&junk), None);
        }

        // Invariant: only 429 and 5xx are retried.
        #[test]
        fn only_rate_limits_and_server_errors_retry(status in 100u16..600) {
            prop_assert_eq!(is_retryable(status), status == 429 || status >= 500);
        }

        // Invariant: with distinct, well-formed questions, a set is valid
        // exactly when it has 1..=26 of them (System One's limit).
        #[test]
        fn the_question_limit_is_26(n in 0usize..40) {
            let qs: Vec<NoulQuestion> = (0..n).map(|i| NoulQuestion {
                name: format!("q{i}"),
                instructions: "q".into(),
            }).collect();
            prop_assert_eq!(validate_questions(&qs).is_ok(), (1..=MAX_QUESTIONS).contains(&n));
        }

        // Invariant: a question set is valid exactly when it has 1..=26
        // questions with distinct, non-blank names and non-blank instructions.
        #[test]
        fn validation_matches_the_rules(
            names in prop::collection::vec("[a-c ]{0,2}", 0..30),
            blank_ins in any::<bool>(),
        ) {
            let qs: Vec<NoulQuestion> = names.iter().map(|n| NoulQuestion {
                name: n.clone(),
                instructions: if blank_ins { " ".into() } else { "q".into() },
            }).collect();
            let distinct = names.iter().collect::<std::collections::HashSet<_>>().len() == names.len();
            let want = !names.is_empty() && names.len() <= MAX_QUESTIONS && distinct
                && names.iter().all(|n| !n.trim().is_empty()) && !blank_ins;
            prop_assert_eq!(validate_questions(&qs).is_ok(), want);
        }
    }
}

/// HTTP behaviour against a local mock server. Not pure, so these are
/// integration tests; each states the requirement it checks.
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn qs() -> Vec<NoulQuestion> {
        vec![NoulQuestion {
            name: "harassment".into(),
            instructions: "Does the content insult a person?".into(),
        }]
    }

    fn ok_body() -> serde_json::Value {
        serde_json::json!({
            "model": "zentropi-ai/cope-b-s1",
            "answers": {"harassment": {"type": "noul", "noul": 0.9936}},
            "usage": {"input_tokens": 109, "output_tokens": 0}
        })
    }

    fn client(server: &MockServer, meter: Arc<RequestMeter>) -> SystemOneClient {
        SystemOneClient::new(
            format!("{}/v1/systemone", server.uri()),
            "k".into(),
            "zentropi-ai/cope-b-s1".into(),
            meter,
        )
        .unwrap()
        .with_backoff(Duration::from_millis(1))
        .with_rate(1000.0)
    }

    /// Requirement: the client authenticates with a bearer key, sends the
    /// documented body, and returns the parsed probability and usage.
    #[tokio::test]
    async fn a_good_request_returns_the_probability() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .and(header("authorization", "Bearer k"))
            .and(body_partial_json(serde_json::json!({
                "model": "zentropi-ai/cope-b-s1",
                "state": {"content": "you idiot"},
                "questions": {"harassment": {"type": "noul"}}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
            .expect(1)
            .mount(&server)
            .await;
        let meter = Arc::new(RequestMeter::new(10, 1.0, 0.01));
        let r = client(&server, meter.clone())
            .ask(&qs(), "you idiot")
            .await
            .unwrap();
        assert_eq!(r.answers["harassment"], Some(0.9936));
        assert_eq!(r.input_tokens, Some(109));
        // Requirement: settled spend is the REPORTED tokens' cost.
        assert!((meter.spent_usd() - 109.0 * 0.01 / 1e6).abs() < 1e-15);
    }

    /// Requirement: a 429 is retried, and every attempt (the failed one too)
    /// uses a metered request slot.
    #[tokio::test]
    async fn retries_are_metered_as_billed() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(429))
            .up_to_n_times(2)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
            .mount(&server)
            .await;
        let meter = Arc::new(RequestMeter::new(10, 1.0, 0.01));
        client(&server, meter.clone())
            .ask(&qs(), "x")
            .await
            .unwrap();
        assert_eq!(meter.requests(), 3);
    }

    /// Requirement: once the request cap is used, the client refuses with
    /// the typed cap error WITHOUT sending, so the runner stops the model.
    #[tokio::test]
    async fn the_request_cap_stops_before_sending() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
            .expect(1)
            .mount(&server)
            .await;
        let c = client(&server, Arc::new(RequestMeter::new(1, 1.0, 0.01)));
        c.ask(&qs(), "a").await.unwrap();
        let err = c.ask(&qs(), "b").await.unwrap_err();
        assert!(
            err.downcast_ref::<SystemOneCapReached>().is_some(),
            "{err:#}"
        );
    }

    /// Requirement: a retry that would pass the cap is refused too: retries
    /// cannot overshoot it.
    #[tokio::test]
    async fn retries_stop_at_the_cap() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(503))
            .expect(2)
            .mount(&server)
            .await;
        let c = client(&server, Arc::new(RequestMeter::new(2, 1.0, 0.01)));
        let err = c.ask(&qs(), "a").await.unwrap_err();
        assert!(
            err.downcast_ref::<SystemOneCapReached>().is_some(),
            "{err:#}"
        );
    }

    /// Requirement: a client error (bad key, unknown route) is not retried
    /// and is an error, never a verdict.
    #[tokio::test]
    async fn a_client_error_is_not_retried() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(403).set_body_string("inference not allowed"))
            .expect(1)
            .mount(&server)
            .await;
        let meter = Arc::new(RequestMeter::new(10, 1.0, 0.01));
        let err = client(&server, meter.clone())
            .ask(&qs(), "a")
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("403"));
        assert_eq!(meter.requests(), 1);
    }

    /// Requirement: retries end; exhausted retries are an error.
    #[tokio::test]
    async fn exhausted_retries_are_an_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500))
            .expect(u64::from(MAX_RETRIES) + 1)
            .mount(&server)
            .await;
        let err = client(&server, Arc::new(RequestMeter::new(100, 1.0, 0.01)))
            .ask(&qs(), "a")
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("500"));
    }

    /// Requirement: jitter is a fraction in [0, 1), so it can at most add
    /// half the backoff again.
    #[test]
    fn jitter_is_a_fraction() {
        for _ in 0..100 {
            assert!((0.0..1.0).contains(&jitter_fraction()));
        }
    }

    /// Requirement: without Retry-After, the backoff DOUBLES between retries
    /// (500 ms, 1 s, 2 s in production), so a struggling server gets room.
    #[tokio::test]
    async fn backoff_doubles_between_retries() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(503))
            .up_to_n_times(2)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
            .mount(&server)
            .await;
        let start = std::time::Instant::now();
        client(&server, Arc::new(RequestMeter::new(10, 1.0, 0.01)))
            .with_backoff(Duration::from_millis(200))
            .ask(&qs(), "a")
            .await
            .unwrap();
        // 200 ms + 400 ms at least; halving would give 200 + 100.
        assert!(
            start.elapsed() >= Duration::from_millis(600),
            "{:?}",
            start.elapsed()
        );
    }

    /// Requirement: a Retry-After header sets the wait.
    #[tokio::test]
    async fn retry_after_is_honoured() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(429).insert_header("retry-after", "1"))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
            .mount(&server)
            .await;
        let start = std::time::Instant::now();
        client(&server, Arc::new(RequestMeter::new(10, 1.0, 0.01)))
            .ask(&qs(), "a")
            .await
            .unwrap();
        assert!(start.elapsed() >= Duration::from_millis(950));
    }

    /// Requirement: a huge error page is cut down in the error message.
    #[tokio::test]
    async fn a_huge_error_body_is_truncated() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_string("x".repeat(10_000)))
            .mount(&server)
            .await;
        let err = client(&server, Arc::new(RequestMeter::new(10, 1.0, 0.01)))
            .ask(&qs(), "a")
            .await
            .unwrap_err();
        assert!(format!("{err:#}").len() < 1_000);
    }

    /// Requirement: an empty key, empty model, or bad URL is refused at
    /// construction, before any request.
    #[test]
    fn bad_configuration_is_refused() {
        let m = || Arc::new(RequestMeter::new(1, 1.0, 0.01));
        let u = PARASAIL_SYSTEMONE_URL.to_string();
        assert!(SystemOneClient::new(u.clone(), " ".into(), "m".into(), m()).is_err());
        assert!(SystemOneClient::new(u, "k".into(), " ".into(), m()).is_err());
        assert!(SystemOneClient::new("not a url".into(), "k".into(), "m".into(), m()).is_err());
    }
}
