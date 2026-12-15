//! Report sections about WHERE the scored labels came from (CHAR-407).
//!
//! Bryan's first large label set was pre-filtered: an assistant (Claude)
//! suggested toxic/clean with high or low confidence, and only its
//! high-confidence posts were shown to Bryan, who confirmed or overruled
//! each. Such a set is easy cases, anchored on the assistant's suggestion.
//! The headline still uses it (Claude is not one of the compared models), but
//! the report must say what it can and cannot show, and break out the posts
//! where Bryan overruled the assistant: the hard ones.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

use super::cache::VerdictRecord;
use super::data::{Answer, LabelMeta, Source, Truth};
use super::metrics::Rate;

/// The provenance Bryan's Claude-filtered labels are imported with.
pub const CLAUDE_FILTERED: &str = "claude-filtered-high-confidence";

/// One model's answers on the overruled posts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OverruledScore {
    /// Overruled posts the model answered correctly, out of those it answered.
    pub correct: Rate,
    /// Overruled posts with no usable verdict (error, or never judged).
    pub unanswered: u32,
}

/// The numbers behind the section, computed from holdout labels only.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ProvenanceStats {
    /// Scored (holdout) labels per provenance tag.
    pub by_provenance: BTreeMap<String, u32>,
    /// Scored labels that record an assistant suggestion.
    pub with_suggestion: u32,
    /// Of those, how many the human overruled, per true class.
    pub overruled_toxic: u32,
    pub overruled_clean: u32,
    /// Per model, in the order given.
    pub per_model: Vec<(String, OverruledScore)>,
}

/// Count the scored labels' provenance and score every model on the posts
/// where the human overruled the assistant. Pure.
pub fn provenance_stats(
    models: &[(String, HashMap<String, VerdictRecord>)],
    answers: &HashMap<String, Answer>,
    meta: &HashMap<String, LabelMeta>,
) -> ProvenanceStats {
    let mut s = ProvenanceStats::default();
    let mut overruled: Vec<(&str, Truth)> = Vec::new();
    for (id, a) in answers {
        if a.source != Source::Holdout {
            continue;
        }
        let Some(m) = meta.get(id) else { continue };
        if let Some(p) = &m.provenance {
            *s.by_provenance.entry(p.clone()).or_default() += 1;
        }
        if let Some(said) = m.claude_said {
            s.with_suggestion += 1;
            if said != a.truth {
                match a.truth {
                    Truth::Toxic => s.overruled_toxic += 1,
                    Truth::Clean => s.overruled_clean += 1,
                }
                overruled.push((id.as_str(), a.truth));
            }
        }
    }
    for (name, recs) in models {
        let mut sc = OverruledScore::default();
        for (id, truth) in &overruled {
            match recs.get(*id).and_then(|r| r.called_toxic) {
                Some(toxic) => {
                    sc.correct.n += 1;
                    if toxic == (*truth == Truth::Toxic) {
                        sc.correct.hits += 1;
                    }
                }
                None => sc.unanswered += 1,
            }
        }
        s.per_model.push((name.clone(), sc));
    }
    s
}

fn caveat_for(provenance: &str) -> &'static str {
    if provenance == CLAUDE_FILTERED {
        "  These posts were pre-filtered: an assistant (Claude) suggested an answer,\n\
         \x20 and only the posts it was highly confident about were labelled. So:\n\
         \x20 - they are EASY cases: every model's accuracy will look high, and the\n\
         \x20   gaps between models are compressed;\n\
         \x20 - borderline posts are absent: this cannot show how models handle hard cases;\n\
         \x20 - answers are anchored on the assistant's suggestion (overruled where wrong).\n\
         \x20 The OVERRULED section below is the closest this set gets to hard cases.\n"
    } else {
        "  These labels came from an outside process; check how its posts were chosen\n\
         \x20 before reading the headline as a population rate.\n"
    }
}

/// The section, or "" when no scored label has a provenance or suggestion.
pub fn render_provenance(s: &ProvenanceStats) -> String {
    if s.by_provenance.is_empty() && s.with_suggestion == 0 {
        return String::new();
    }
    let mut out = String::new();
    for (p, n) in &s.by_provenance {
        let _ = writeln!(out, "\nCAVEAT — {n} scored labels are {p}");
        out.push_str(caveat_for(p));
    }
    if s.with_suggestion > 0 {
        let n = s.overruled_toxic + s.overruled_clean;
        let _ = writeln!(
            out,
            "\nOVERRULED — holdout posts where the human corrected the assistant: {n} of {} \
             ({} truly toxic, {} truly clean)",
            s.with_suggestion, s.overruled_toxic, s.overruled_clean
        );
        if n == 0 {
            let _ = writeln!(out, "  none — no hard cases to score");
            return out;
        }
        let _ = writeln!(
            out,
            "  a small subset: read as indicative, not as a verdict"
        );
        for (name, sc) in &s.per_model {
            let rate = match (sc.correct.value(), sc.correct.wilson95()) {
                (Some(v), Some((lo, hi))) => format!(
                    "{}/{} right ({:.0}%, 95% CI {:.0}–{:.0}%)",
                    sc.correct.hits,
                    sc.correct.n,
                    v * 100.0,
                    lo * 100.0,
                    hi * 100.0
                ),
                _ => "no verdicts".to_string(),
            };
            let _ = writeln!(
                out,
                "  {name:<14} {rate}{}",
                if sc.unanswered > 0 {
                    format!(", {} unanswered", sc.unanswered)
                } else {
                    String::new()
                }
            );
        }
    }
    out
}

#[cfg(test)]
mod props {
    use super::*;
    use proptest::prelude::*;

    fn rec(called: Option<bool>) -> VerdictRecord {
        VerdictRecord {
            id: String::new(),
            model: "m".into(),
            content_hash: String::new(),
            model_id: "m".into(),
            policy_version: "p".into(),
            called_toxic: called,
            error: called.is_none().then(|| "x".into()),
            latency_ms: 1,
            input_chars: 1,
            est_usd: 0.0,
            confidence: None,
            reasons: None,
        }
    }

    #[derive(Debug, Clone)]
    struct Post {
        toxic: bool,
        holdout: bool,
        provenance: bool,
        said: Option<bool>,
        verdict: Option<Option<bool>>,
    }

    fn post() -> impl Strategy<Value = Post> {
        (
            any::<bool>(),
            any::<bool>(),
            any::<bool>(),
            prop::option::of(any::<bool>()),
            prop::option::of(prop::option::of(any::<bool>())),
        )
            .prop_map(|(toxic, holdout, provenance, said, verdict)| Post {
                toxic,
                holdout,
                provenance,
                said,
                verdict,
            })
    }

    fn truth(t: bool) -> Truth {
        if t {
            Truth::Toxic
        } else {
            Truth::Clean
        }
    }

    proptest! {
        // Invariant: only holdout labels count; overruled = holdout posts
        // whose suggestion differs from the truth; for each model, right +
        // wrong + unanswered = overruled, and "right" means the model's call
        // equals the truth.
        #[test]
        fn overruled_scoring_is_exact(posts in prop::collection::vec(post(), 0..60)) {
            let mut answers = HashMap::new();
            let mut meta = HashMap::new();
            let mut recs = HashMap::new();
            for (i, p) in posts.iter().enumerate() {
                let id = format!("p{i}");
                answers.insert(id.clone(), Answer {
                    truth: truth(p.toxic),
                    source: if p.holdout { Source::Holdout } else { Source::Diagnostic },
                });
                if p.provenance || p.said.is_some() {
                    meta.insert(id.clone(), LabelMeta {
                        provenance: p.provenance.then(|| CLAUDE_FILTERED.to_string()),
                        claude_said: p.said.map(truth),
                    });
                }
                if let Some(v) = p.verdict {
                    recs.insert(id, rec(v));
                }
            }
            let s = provenance_stats(&[("m".into(), recs)], &answers, &meta);
            let over: Vec<&Post> = posts.iter()
                .filter(|p| p.holdout && p.said.is_some_and(|s| s != p.toxic)).collect();
            prop_assert_eq!((s.overruled_toxic + s.overruled_clean) as usize, over.len());
            prop_assert_eq!(s.overruled_toxic as usize, over.iter().filter(|p| p.toxic).count());
            prop_assert_eq!(s.with_suggestion as usize, posts.iter().filter(|p| p.holdout && p.said.is_some()).count());
            prop_assert_eq!(
                s.by_provenance.get(CLAUDE_FILTERED).copied().unwrap_or(0) as usize,
                posts.iter().filter(|p| p.holdout && p.provenance).count()
            );
            let sc = s.per_model[0].1;
            let right = over.iter().filter(|p| p.verdict.flatten() == Some(p.toxic)).count();
            let answered = over.iter().filter(|p| p.verdict.flatten().is_some()).count();
            prop_assert_eq!((sc.correct.hits as usize, sc.correct.n as usize), (right, answered));
            prop_assert_eq!(sc.unanswered as usize, over.len() - answered);

            // The section appears exactly when a scored label has a
            // provenance or a suggestion, and then carries the caveat.
            let text = render_provenance(&s);
            let shown = !s.by_provenance.is_empty() || s.with_suggestion > 0;
            prop_assert_eq!(!text.is_empty(), shown);
            if !s.by_provenance.is_empty() {
                prop_assert!(text.contains("EASY cases"));
            }
            if s.with_suggestion > 0 {
                prop_assert!(text.contains("OVERRULED"));
            }
        }
    }

    /// Requirement: the OVERRULED block shows only when suggestions exist,
    /// counts both classes, says "none" when nothing was overruled, and
    /// prints each model's right/answered with its interval.
    #[test]
    fn the_overruled_block_reports_counts_and_rates() {
        let tagged_only = ProvenanceStats {
            by_provenance: [(CLAUDE_FILTERED.to_string(), 5)].into(),
            ..Default::default()
        };
        // The caveat names the section; the section header itself must be absent.
        assert!(!render_provenance(&tagged_only).contains("OVERRULED —"));

        let none = ProvenanceStats {
            with_suggestion: 4,
            ..Default::default()
        };
        let text = render_provenance(&none);
        assert!(text.contains("0 of 4"), "{text}");
        assert!(text.contains("none — no hard cases"), "{text}");

        let some = ProvenanceStats {
            with_suggestion: 10,
            overruled_toxic: 2,
            overruled_clean: 3,
            per_model: vec![
                (
                    "s1-master".into(),
                    OverruledScore {
                        correct: Rate { hits: 3, n: 4 },
                        unanswered: 1,
                    },
                ),
                ("cope-b".into(), OverruledScore::default()),
            ],
            ..Default::default()
        };
        let text = render_provenance(&some);
        assert!(
            text.contains("5 of 10 (2 truly toxic, 3 truly clean)"),
            "{text}"
        );
        assert!(!text.contains("none — no hard cases"), "{text}");
        assert!(
            text.contains("s1-master      3/4 right (75%, 95% CI"),
            "{text}"
        );
        assert!(text.contains(", 1 unanswered"), "{text}");
        assert!(text.contains("cope-b         no verdicts"), "{text}");
    }

    /// Requirement: an unknown provenance still gets a caveat, not silence.
    #[test]
    fn an_unknown_provenance_gets_a_generic_caveat() {
        let s = ProvenanceStats {
            by_provenance: [("other-tool".to_string(), 3)].into(),
            ..Default::default()
        };
        let text = render_provenance(&s);
        assert!(text.contains("3 scored labels are other-tool"), "{text}");
        assert!(text.contains("outside process"), "{text}");
    }
}
