//! Zentropi's CoPE-B-S1, served by Parasail over System One, for the eval
//! only (CHAR-407).
//!
//! One request per post asks yes/no policy questions together. The `master`
//! question (Bryan's whole policy, unchanged) is the verdict; in bundle mode
//! six reason questions ride along to explain it. Each answer is the
//! probability that the post meets that policy; 0.5 or more counts as yes.
//!
//! The transport is the generic [`SystemOneClient`]. An earlier version
//! called Zentropi's hosted `/v1/multilabel` API, which rate-limited the
//! first run to death (2026-10-23) and only returned 0/1 plus a confidence;
//! System One returns real probabilities.

use anyhow::{Context, Result};
use std::collections::{BTreeMap, HashMap};
use std::sync::{LazyLock, Mutex, PoisonError};
use std::time::Instant;

use super::content_hash;
use super::reasons::{ReasonAnswer, ReasonSet, ReasonSource, REASON_KEYS};
use super::system_one::{NoulQuestion, SystemOneClient, SystemOneResponse};
use crate::toxicity::classifier::{ClassifierVerdict, ToxicityClassifier};

/// Parasail's served id for CoPE-B-S1 (verified 2026-12-15; the blog's
/// `parasail-cope-b-s1` alias was not tried).
pub const S1_MODEL_ID: &str = "zentropi-ai/cope-b-s1";
const MASTER_KEY: &str = "master";
/// A `noul` answer is P(yes). Half-way is the natural cut; the eval compares
/// models at their default operating point. Each verdict's master
/// probability is saved (`VerdictRecord::confidence`) so another cut can be
/// studied later; the cut is part of the policy version, so changing it
/// re-judges cached verdicts.
pub const S1_THRESHOLD: f64 = 0.5;

/// S1's standard framing for a policy question (Zentropi model card). The
/// policy text follows it verbatim.
const POLICY_FRAMING: &str =
    "Does the content meet the criteria described in the following policy?";

/// Compiled in, so the policy a verdict was made under is exactly the one
/// its version hash describes. Editing a file takes effect on the next build.
const MASTER_POLICY: &str = include_str!("../../../gpu/cope-b-runpod/policy.txt");
const REASON_POLICIES: [(&str, &str); 6] = [
    (
        "personal_attack",
        include_str!("../../../evals/classifiers/reasons/personal_attack.txt"),
    ),
    (
        "identity_hate",
        include_str!("../../../evals/classifiers/reasons/identity_hate.txt"),
    ),
    (
        "mockery",
        include_str!("../../../evals/classifiers/reasons/mockery.txt"),
    ),
    (
        "threat",
        include_str!("../../../evals/classifiers/reasons/threat.txt"),
    ),
    (
        "pile_on",
        include_str!("../../../evals/classifiers/reasons/pile_on.txt"),
    ),
    (
        "bad_faith",
        include_str!("../../../evals/classifiers/reasons/bad_faith.txt"),
    ),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum S1Mode {
    /// The master policy alone: the model card's most accurate mode.
    Master,
    /// Master plus the six reasons in one request.
    Bundle,
}

/// The instructions sent for one policy.
fn instructions_for(policy: &str) -> String {
    format!("{POLICY_FRAMING}\n\n{}", policy.trim())
}

/// A stable version for a question set. Any change to the transport, model,
/// threshold, framing, a key or a policy changes it, which is what makes the verdict
/// cache re-judge. (The "systemone" tag keeps old multilabel verdicts,
/// judged a different way, from ever counting as current.)
fn version_of(questions: &[NoulQuestion]) -> String {
    let mut s = format!("systemone\0{S1_MODEL_ID}\0{S1_THRESHOLD}\0");
    for q in questions {
        s.push_str(&q.name);
        s.push('\0');
        s.push_str(&q.instructions);
        s.push('\0');
    }
    format!("s1-{}", content_hash(&s))
}

static MASTER_VERSION: LazyLock<String> = LazyLock::new(|| version_of(&S1Mode::Master.questions()));
static BUNDLE_VERSION: LazyLock<String> = LazyLock::new(|| version_of(&S1Mode::Bundle.questions()));

impl S1Mode {
    /// (key, policy text) for every question this mode asks, master first.
    pub fn labelers(self) -> Vec<(&'static str, &'static str)> {
        let mut v = vec![(MASTER_KEY, MASTER_POLICY)];
        if self == S1Mode::Bundle {
            v.extend(REASON_POLICIES);
        }
        v
    }

    /// The System One questions this mode asks, master first.
    pub fn questions(self) -> Vec<NoulQuestion> {
        self.labelers()
            .into_iter()
            .map(|(k, p)| NoulQuestion {
                name: k.to_string(),
                instructions: instructions_for(p),
            })
            .collect()
    }

    /// `&'static` because `ToxicityClassifier::policy_version` requires it.
    pub fn policy_version(self) -> &'static str {
        match self {
            S1Mode::Master => MASTER_VERSION.as_str(),
            S1Mode::Bundle => BUNDLE_VERSION.as_str(),
        }
    }

    /// The mode an eval model name selects, if it is an S1 model.
    pub fn from_eval_name(name: &str) -> Option<Self> {
        [S1Mode::Master, S1Mode::Bundle]
            .into_iter()
            .find(|m| m.eval_name() == name)
    }

    pub fn eval_name(self) -> &'static str {
        match self {
            S1Mode::Master => "s1-master",
            S1Mode::Bundle => "s1-bundle",
        }
    }
}

/// The decoded answer to one post.
#[derive(Debug, Clone, PartialEq)]
pub struct Parsed {
    pub toxic: bool,
    /// P(master policy met).
    pub probability: f32,
    /// `None` in master mode.
    pub reasons: Option<ReasonSet>,
}

/// Turn System One answers into a verdict. The master answer decides: if it
/// is missing or malformed the post is an error, never clean. A bad reason
/// answer never sinks the verdict; it marks the reasons incomplete so the
/// report leaves the post out of its reason rates.
pub fn interpret(mode: S1Mode, resp: &SystemOneResponse) -> Result<Parsed> {
    let p = resp
        .answers
        .get(MASTER_KEY)
        .copied()
        .flatten()
        .context("S1 response has no usable master answer")?;
    let reasons = (mode == S1Mode::Bundle).then(|| {
        let mut answers = BTreeMap::new();
        let mut complete = true;
        for k in REASON_KEYS {
            match resp.answers.get(k).copied().flatten() {
                Some(rp) => {
                    answers.insert(
                        k.to_string(),
                        ReasonAnswer {
                            fired: rp >= S1_THRESHOLD,
                            confidence: rp as f32,
                        },
                    );
                }
                None => complete = false,
            }
        }
        ReasonSet { answers, complete }
    });
    Ok(Parsed {
        toxic: p >= S1_THRESHOLD,
        probability: p as f32,
        reasons,
    })
}

pub struct S1Client {
    transport: SystemOneClient,
    mode: S1Mode,
    questions: Vec<NoulQuestion>,
    /// Reasons from each answered post, keyed by its exact text, until the
    /// runner takes them (see [`ReasonSource`]). Keying by text is safe only
    /// because the runner sends one post per request, sequentially, and takes
    /// the reasons right after each verdict.
    reasons: Mutex<HashMap<String, ReasonSet>>,
}

impl S1Client {
    pub fn new(transport: SystemOneClient, mode: S1Mode) -> Result<Self> {
        let questions = mode.questions();
        super::system_one::validate_questions(&questions)?;
        Ok(Self {
            transport,
            mode,
            questions,
            reasons: Mutex::new(HashMap::new()),
        })
    }

    pub fn transport(&self) -> &SystemOneClient {
        &self.transport
    }
}

#[async_trait::async_trait]
impl ToxicityClassifier for S1Client {
    async fn classify(&self, content: &str) -> Result<ClassifierVerdict> {
        let start = Instant::now();
        let resp = self.transport.ask(&self.questions, content).await?;
        let parsed = interpret(self.mode, &resp)?;
        if let Some(r) = parsed.reasons {
            self.reasons
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(content.to_string(), r);
        }
        Ok(ClassifierVerdict {
            toxic_token: parsed.toxic,
            confidence: parsed.probability,
            latency_ms: start.elapsed().as_millis().try_into().unwrap_or(u32::MAX),
            model_id: S1_MODEL_ID.to_string(),
            policy_version: self.policy_version().to_string(),
        })
    }
    fn name(&self) -> &'static str {
        self.mode.eval_name()
    }
    fn model_id(&self) -> &'static str {
        S1_MODEL_ID
    }
    fn policy_version(&self) -> &'static str {
        self.mode.policy_version()
    }
    fn threshold(&self) -> f32 {
        S1_THRESHOLD as f32
    }
}

impl ReasonSource for S1Client {
    fn take_reasons(&self, content: &str) -> Option<ReasonSet> {
        self.reasons
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(content)
    }
}

#[cfg(test)]
mod props {
    use super::*;
    use proptest::prelude::*;

    fn resp(answers: Vec<(&str, Option<f64>)>) -> SystemOneResponse {
        SystemOneResponse {
            answers: answers
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
            input_tokens: None,
        }
    }

    fn mode() -> impl Strategy<Value = S1Mode> {
        prop_oneof![Just(S1Mode::Master), Just(S1Mode::Bundle)]
    }

    proptest! {
        // Invariant: the verdict is exactly "master probability >= 0.5", and
        // the saved confidence is that probability.
        #[test]
        fn master_probability_decides(m in mode(), p in 0.0f64..=1.0) {
            let got = interpret(m, &resp(vec![("master", Some(p))])).unwrap();
            prop_assert_eq!(got.toxic, p >= S1_THRESHOLD);
            prop_assert_eq!(got.probability, p as f32);
        }

        // Invariant: a missing or malformed master is an error, never clean,
        // whatever the reasons say.
        #[test]
        fn no_master_is_an_error(m in mode(), absent in any::<bool>(), rp in 0.0f64..=1.0) {
            let mut a: Vec<(&str, Option<f64>)> = REASON_KEYS.iter().map(|k| (*k, Some(rp))).collect();
            if !absent { a.push(("master", None)); }
            prop_assert!(interpret(m, &resp(a)).is_err());
        }

        // Invariant: master mode has no reasons; bundle mode has one answer
        // per usable reason, fired exactly when p >= 0.5, complete exactly
        // when every reason was usable — and the verdict never depends on
        // the reasons.
        #[test]
        fn reasons_follow_their_own_probabilities(
            m in mode(),
            p in 0.0f64..=1.0,
            rps in prop::collection::vec(prop::option::of(0.0f64..=1.0), 6),
        ) {
            let mut a = vec![("master", Some(p))];
            a.extend(REASON_KEYS.iter().copied().zip(rps.iter().copied()));
            let got = interpret(m, &resp(a)).unwrap();
            prop_assert_eq!(got.toxic, p >= S1_THRESHOLD);
            match m {
                S1Mode::Master => prop_assert!(got.reasons.is_none()),
                S1Mode::Bundle => {
                    let r = got.reasons.unwrap();
                    prop_assert_eq!(r.complete, rps.iter().all(Option::is_some));
                    for (k, rp) in REASON_KEYS.iter().zip(&rps) {
                        match rp {
                            Some(v) => {
                                let ans = r.answers[*k];
                                prop_assert_eq!(ans.fired, *v >= S1_THRESHOLD);
                                prop_assert_eq!(ans.confidence, *v as f32);
                            }
                            None => prop_assert!(!r.answers.contains_key(*k)),
                        }
                    }
                }
            }
        }
    }

    // Invariant (fixed inputs, so not a proptest): master mode asks only the
    // master; bundle asks master plus every reason family, each framed as a
    // policy question carrying its file's text; both are valid System One
    // sets; and the two modes have different versions.
    #[test]
    fn question_sets_match_the_modes() {
        let m = S1Mode::Master.questions();
        let b = S1Mode::Bundle.questions();
        assert_eq!(
            m.iter().map(|q| q.name.as_str()).collect::<Vec<_>>(),
            ["master"]
        );
        let mut want = vec!["master"];
        want.extend(REASON_KEYS);
        assert_eq!(b.iter().map(|q| q.name.as_str()).collect::<Vec<_>>(), want);
        for (q, (_, policy)) in b.iter().zip(S1Mode::Bundle.labelers()) {
            assert!(q.instructions.starts_with(POLICY_FRAMING));
            assert!(q.instructions.ends_with(policy.trim()));
        }
        super::super::system_one::validate_questions(&b).unwrap();
        assert_ne!(
            S1Mode::Master.policy_version(),
            S1Mode::Bundle.policy_version()
        );
    }

    proptest! {
        // Invariant: only the two S1 eval names select a mode, and each
        // selects its own.
        #[test]
        fn eval_names_select_their_mode(other in "[a-z0-9-]{0,12}") {
            for m in [S1Mode::Master, S1Mode::Bundle] {
                prop_assert_eq!(S1Mode::from_eval_name(m.eval_name()), Some(m));
            }
            prop_assume!(other != "s1-master" && other != "s1-bundle");
            prop_assert_eq!(S1Mode::from_eval_name(&other), None);
        }

        // Invariant: the version changes whenever any question's name or
        // text changes, so an edited reason re-judges cached verdicts.
        #[test]
        fn any_question_edit_changes_the_version(i in 0usize..7, extra in "[a-z ]{1,10}", in_name in any::<bool>()) {
            let base = S1Mode::Bundle.questions();
            let mut edited = base.clone();
            if in_name { edited[i].name.push_str(&extra); } else { edited[i].instructions.push_str(&extra); }
            prop_assert_ne!(version_of(&base), version_of(&edited));
        }
    }
}

/// End-to-end through a mock System One server. Not pure, so integration
/// tests; each states its requirement.
#[cfg(test)]
mod tests {
    use super::super::system_one::RequestMeter;
    use super::*;
    use std::sync::Arc;
    use wiremock::matchers::method;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    async fn client(server: &MockServer, mode: S1Mode) -> S1Client {
        let t = SystemOneClient::new(
            format!("{}/v1/systemone", server.uri()),
            "k".into(),
            S1_MODEL_ID.into(),
            Arc::new(RequestMeter::new(10, 1.0, 0.01)),
        )
        .unwrap()
        .with_rate(1000.0);
        S1Client::new(t, mode).unwrap()
    }

    /// Requirement: classify returns the master verdict under S1's identity,
    /// and the reasons are handed to the runner once, then forgotten.
    #[tokio::test]
    async fn classify_returns_the_master_and_stashes_the_reasons() {
        let server = MockServer::start().await;
        let mut answers = serde_json::Map::new();
        answers.insert(
            "master".into(),
            serde_json::json!({"type": "noul", "noul": 0.97}),
        );
        for k in REASON_KEYS {
            let p = if k == "mockery" { 0.8 } else { 0.1 };
            answers.insert(k.into(), serde_json::json!({"type": "noul", "noul": p}));
        }
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"model": S1_MODEL_ID, "answers": answers})),
            )
            .mount(&server)
            .await;
        let c = client(&server, S1Mode::Bundle).await;
        // The identity the cache and report file it under.
        assert_eq!(c.name(), "s1-bundle");
        assert_eq!(c.model_id(), S1_MODEL_ID);
        assert_eq!(c.threshold(), 0.5);
        let v = c.classify("lol ok sweetie").await.unwrap();
        assert!(v.toxic_token);
        assert_eq!(v.model_id, S1_MODEL_ID);
        assert_eq!(v.policy_version, S1Mode::Bundle.policy_version());
        let r = c.take_reasons("lol ok sweetie").unwrap();
        assert_eq!(r.fired(), vec!["mockery"]);
        assert!(r.complete);
        assert!(c.take_reasons("lol ok sweetie").is_none());
    }

    /// Requirement: a response without a usable master answer is an error,
    /// so the runner records an error row, never a clean verdict.
    #[tokio::test]
    async fn a_response_without_master_is_an_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": S1_MODEL_ID, "answers": {"master": {"type": "noul", "noul": "yes"}}
            })))
            .mount(&server)
            .await;
        let c = client(&server, S1Mode::Master).await;
        assert!(c.classify("x").await.is_err());
    }
}
