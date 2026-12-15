//! Report sections about WHERE the scored labels came from (CHAR-407).
//!
//! Bryan's first large label set came through an assistant (Claude): it
//! flagged posts as toxic, each with a free-text category and a confidence,
//! and only its flags were shown to Bryan, who confirmed each, overruled it
//! (clean), or marked it borderline. Such a set has a known shape: the
//! clean class is entirely Claude's false positives, the toxic class is
//! Claude-confirmed, and borderline posts are kept out of the binary
//! scoring. The headline still uses it (Claude is not one of the compared
//! models), but the report must say what it can and cannot show, break out
//! the overruled posts, report the borderline posts separately, and split
//! the results by Claude's confidence, category and the post's kind.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;

use super::cache::VerdictRecord;
use super::data::{Answer, LabelMeta, Source, Truth};
use super::metrics::Rate;

/// The provenance Bryan's Claude-filtered labels are imported with.
pub const CLAUDE_FILTERED: &str = "claude-filtered-high-confidence";

/// One model's answers on a subset of posts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SubsetScore {
    /// Hits out of the posts the model answered. What a hit is depends on
    /// the section: a correct call, or (borderline) a toxic flag.
    pub rate: Rate,
    /// Posts with no usable verdict (error, or never judged).
    pub unanswered: u32,
}

/// Score each model on `posts`, a hit being `hit(called_toxic, post)`.
fn score<T>(
    models: &[(String, HashMap<String, VerdictRecord>)],
    posts: &[(&str, T)],
    hit: impl Fn(bool, &T) -> bool,
) -> Vec<(String, SubsetScore)> {
    models
        .iter()
        .map(|(name, recs)| {
            let mut sc = SubsetScore::default();
            for (id, p) in posts {
                match recs.get(*id).and_then(|r| r.called_toxic) {
                    Some(toxic) => {
                        sc.rate.n += 1;
                        if hit(toxic, p) {
                            sc.rate.hits += 1;
                        }
                    }
                    None => sc.unanswered += 1,
                }
            }
            (name.clone(), sc)
        })
        .collect()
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
    /// Per model, in the order given: correct calls on the overruled posts.
    pub per_model: Vec<(String, SubsetScore)>,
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
    s.per_model = score(models, &overruled, |toxic, truth| {
        toxic == (*truth == Truth::Toxic)
    });
    s
}

fn caveat_for(provenance: &str) -> &'static str {
    if provenance == CLAUDE_FILTERED {
        "  An assistant (Claude) flagged every one of these posts as toxic, and only\n\
         \x20 its flags were labelled: Bryan confirmed each (toxic), overruled it (clean),\n\
         \x20 or marked it borderline (kept out of scoring; see BORDERLINE). So:\n\
         \x20 - every clean post is a Claude false positive: a HARD clean that looked\n\
         \x20   toxic, not a random clean post. Clean accuracy here is on hard cases;\n\
         \x20 - every toxic post is Claude-confirmed: likely the clearer cases, so\n\
         \x20   toxic accuracy will run high and the gaps between models compress;\n\
         \x20 - posts Claude did not flag are absent: nothing here shows what every\n\
         \x20   model misses together, and the toxic share is not a population rate;\n\
         \x20 - answers are anchored on Claude's flag.\n\
         \x20 The OVERRULED section below is the clean class: each post Claude got wrong.\n"
    } else {
        "  These labels came from an outside process; check how its posts were chosen\n\
         \x20 before reading the headline as a population rate.\n"
    }
}

fn fmt_score(sc: &SubsetScore, verb: &str) -> String {
    let rate = match (sc.rate.value(), sc.rate.wilson95()) {
        (Some(v), Some((lo, hi))) => format!(
            "{}/{} {verb} ({:.0}%, 95% CI {:.0}–{:.0}%)",
            sc.rate.hits,
            sc.rate.n,
            v * 100.0,
            lo * 100.0,
            hi * 100.0
        ),
        _ => "no verdicts".to_string(),
    };
    if sc.unanswered > 0 {
        format!("{rate}, {} unanswered", sc.unanswered)
    } else {
        rate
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
            let _ = writeln!(out, "  {name:<14} {}", fmt_score(sc, "right"));
        }
    }
    out
}

/// How often each model flags the borderline posts as toxic. All borderline
/// posts count, whatever their source: none of them feeds the headline.
pub fn borderline_stats(
    models: &[(String, HashMap<String, VerdictRecord>)],
    borderline: &HashSet<String>,
) -> Vec<(String, SubsetScore)> {
    let posts: Vec<(&str, ())> = borderline.iter().map(|id| (id.as_str(), ())).collect();
    score(models, &posts, |toxic, _| toxic)
}

/// The BORDERLINE section, or "" when there are no borderline posts.
pub fn render_borderline(n_posts: usize, per_model: &[(String, SubsetScore)]) -> String {
    if n_posts == 0 {
        return String::new();
    }
    let mut out = String::new();
    let _ = writeln!(
        out,
        "\nBORDERLINE — {n_posts} posts the human would call neither toxic nor clean.\n\
         \x20 Not in any accuracy figure or McNemar test. Neither answer is wrong here:\n\
         \x20 the flag rate shows where each model draws its line."
    );
    for (name, sc) in per_model {
        let _ = writeln!(out, "  {name:<14} {}", fmt_score(sc, "flagged toxic"));
    }
    out
}

/// What the breakdown splits the scored posts by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dimension {
    Confidence,
    Category,
    Kind,
}

impl Dimension {
    fn title(self) -> &'static str {
        match self {
            Dimension::Confidence => "BY CLAUDE'S CONFIDENCE",
            Dimension::Category => "BY CLAUDE'S CATEGORY",
            Dimension::Kind => "BY KIND OF POST",
        }
    }

    /// The post's group, or `None` when its label does not record it.
    fn key(self, m: &LabelMeta) -> Option<String> {
        let word = |v: serde_json::Value| v.as_str().map(str::to_string);
        match self {
            Dimension::Confidence => m
                .claude_confidence
                .and_then(|c| word(serde_json::to_value(c).ok()?)),
            // Free text: grouped case- and spacing-insensitively, so
            // "Mockery" and " mockery " are one category.
            Dimension::Category => m.claude_category.as_deref().map(|c| {
                c.split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .to_lowercase()
            }),
            Dimension::Kind => m.kind.and_then(|k| word(serde_json::to_value(k).ok()?)),
        }
    }
}

/// One group of the breakdown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Group {
    pub key: String,
    pub toxic: u32,
    pub clean: u32,
    /// Correct calls per model, in the order given.
    pub per_model: Vec<(String, SubsetScore)>,
}

/// Name for scored posts whose label does not record the dimension.
pub const NOT_RECORDED: &str = "(not recorded)";

/// Split the scored (holdout) posts by `dim` and score each model in every
/// group. Biggest group first. Empty when no scored post records `dim`.
pub fn breakdown(
    models: &[(String, HashMap<String, VerdictRecord>)],
    answers: &HashMap<String, Answer>,
    meta: &HashMap<String, LabelMeta>,
    dim: Dimension,
) -> Vec<Group> {
    let mut groups: BTreeMap<String, Vec<(&str, Truth)>> = BTreeMap::new();
    let mut any = false;
    for (id, a) in answers {
        if a.source != Source::Holdout {
            continue;
        }
        let key = meta.get(id).and_then(|m| dim.key(m));
        any |= key.is_some();
        let key = key.unwrap_or_else(|| NOT_RECORDED.to_string());
        groups.entry(key).or_default().push((id.as_str(), a.truth));
    }
    if !any {
        return Vec::new();
    }
    let mut out: Vec<Group> = groups
        .into_iter()
        .map(|(key, posts)| Group {
            toxic: posts.iter().filter(|(_, t)| *t == Truth::Toxic).count() as u32,
            clean: posts.iter().filter(|(_, t)| *t == Truth::Clean).count() as u32,
            per_model: score(models, &posts, |toxic, truth| {
                toxic == (*truth == Truth::Toxic)
            }),
            key,
        })
        .collect();
    // Biggest first; the BTreeMap already ordered equal sizes by name.
    out.sort_by_key(|g| std::cmp::Reverse(g.toxic + g.clean));
    out
}

/// Groups shown per dimension; the rest are summed into one line, so a
/// free-text category column cannot flood the report.
pub const MAX_GROUPS: usize = 12;

/// One breakdown, or "" when it is empty.
pub fn render_breakdown(dim: Dimension, groups: &[Group]) -> String {
    if groups.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let _ = writeln!(
        out,
        "\n{} — holdout posts; correct calls per model",
        dim.title()
    );
    for g in groups.iter().take(MAX_GROUPS) {
        let n = g.toxic + g.clean;
        let _ = writeln!(
            out,
            "  {} — {n} post{} ({} toxic, {} clean)",
            g.key,
            if n == 1 { "" } else { "s" },
            g.toxic,
            g.clean
        );
        for (name, sc) in &g.per_model {
            let _ = writeln!(out, "    {name:<14} {}", fmt_score(sc, "right"));
        }
    }
    let rest = &groups[groups.len().min(MAX_GROUPS)..];
    if !rest.is_empty() {
        let posts: u32 = rest.iter().map(|g| g.toxic + g.clean).sum();
        let _ = writeln!(
            out,
            "  … {} more groups, {posts} posts, not shown",
            rest.len()
        );
    }
    out
}

/// Every breakdown, in a fixed order.
pub fn render_breakdowns(
    models: &[(String, HashMap<String, VerdictRecord>)],
    answers: &HashMap<String, Answer>,
    meta: &HashMap<String, LabelMeta>,
) -> String {
    [Dimension::Confidence, Dimension::Category, Dimension::Kind]
        .into_iter()
        .map(|d| render_breakdown(d, &breakdown(models, answers, meta, d)))
        .collect()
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
                        ..Default::default()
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
            prop_assert_eq!((sc.rate.hits as usize, sc.rate.n as usize), (right, answered));
            prop_assert_eq!(sc.unanswered as usize, over.len() - answered);

            // The section appears exactly when a scored label has a
            // provenance or a suggestion, and then carries the caveat.
            let text = render_provenance(&s);
            let shown = !s.by_provenance.is_empty() || s.with_suggestion > 0;
            prop_assert_eq!(!text.is_empty(), shown);
            if !s.by_provenance.is_empty() {
                prop_assert!(text.contains("HARD clean"));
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
                    SubsetScore {
                        rate: Rate { hits: 3, n: 4 },
                        unanswered: 1,
                    },
                ),
                ("cope-b".into(), SubsetScore::default()),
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

#[cfg(test)]
mod breakdown_props {
    use super::*;
    use crate::cli::eval_classifiers::data::{Confidence, PostKind};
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
        confidence: Option<Confidence>,
        category: Option<String>,
        kind: Option<PostKind>,
        verdict: Option<Option<bool>>,
    }

    fn post() -> impl Strategy<Value = Post> {
        (
            any::<bool>(),
            any::<bool>(),
            prop::option::of(prop::sample::select(vec![
                Confidence::Low,
                Confidence::Medium,
                Confidence::High,
            ])),
            prop::option::of(prop::sample::select(vec![
                "Mockery".to_string(),
                " mockery ".to_string(),
                "identity  hate".to_string(),
                "Identity hate".to_string(),
                "threat".to_string(),
            ])),
            prop::option::of(prop::sample::select(vec![
                PostKind::Post,
                PostKind::Reply,
                PostKind::Quote,
            ])),
            prop::option::of(prop::option::of(any::<bool>())),
        )
            .prop_map(
                |(toxic, holdout, confidence, category, kind, verdict)| Post {
                    toxic,
                    holdout,
                    confidence,
                    category,
                    kind,
                    verdict,
                },
            )
    }

    type Fixture = (
        Vec<(String, HashMap<String, VerdictRecord>)>,
        HashMap<String, Answer>,
        HashMap<String, LabelMeta>,
    );

    fn build(posts: &[Post]) -> Fixture {
        let (mut answers, mut meta, mut recs) = (HashMap::new(), HashMap::new(), HashMap::new());
        for (i, p) in posts.iter().enumerate() {
            let id = format!("p{i}");
            let truth = if p.toxic { Truth::Toxic } else { Truth::Clean };
            let source = if p.holdout {
                Source::Holdout
            } else {
                Source::Diagnostic
            };
            answers.insert(id.clone(), Answer { truth, source });
            meta.insert(
                id.clone(),
                LabelMeta {
                    claude_confidence: p.confidence,
                    claude_category: p.category.clone(),
                    kind: p.kind,
                    ..Default::default()
                },
            );
            if let Some(v) = p.verdict {
                recs.insert(id, rec(v));
            }
        }
        (vec![("m".into(), recs)], answers, meta)
    }

    proptest! {
        // Invariant: for every dimension, the groups partition the holdout
        // posts exactly (each counted once, in the group its label records,
        // or "(not recorded)"); per group, toxic/clean are the true-class
        // counts and right + wrong + unanswered = the group's size; groups
        // come biggest first; and the breakdown is empty exactly when no
        // holdout post records the dimension.
        #[test]
        fn breakdowns_partition_the_holdout(posts in prop::collection::vec(post(), 0..60)) {
            let (models, answers, meta) = build(&posts);
            let held: Vec<&Post> = posts.iter().filter(|p| p.holdout).collect();
            for dim in [Dimension::Confidence, Dimension::Category, Dimension::Kind] {
                let groups = breakdown(&models, &answers, &meta, dim);
                let recorded = |p: &Post| match dim {
                    Dimension::Confidence => p.confidence.is_some(),
                    Dimension::Category => p.category.is_some(),
                    Dimension::Kind => p.kind.is_some(),
                };
                prop_assert_eq!(groups.is_empty(), !held.iter().any(|p| recorded(p)));
                if groups.is_empty() { continue; }
                let total: u32 = groups.iter().map(|g| g.toxic + g.clean).sum();
                prop_assert_eq!(total as usize, held.len());
                let not_rec = held.iter().filter(|p| !recorded(p)).count();
                let shown = groups.iter().find(|g| g.key == NOT_RECORDED).map(|g| g.toxic + g.clean).unwrap_or(0);
                prop_assert_eq!(shown as usize, not_rec);
                for w in groups.windows(2) {
                    prop_assert!(w[0].toxic + w[0].clean >= w[1].toxic + w[1].clean);
                }
                let mut keys = HashSet::new();
                for g in &groups {
                    prop_assert!(keys.insert(g.key.clone()), "group {} twice", g.key);
                    let sc = g.per_model[0].1;
                    prop_assert_eq!(sc.rate.n + sc.unanswered, g.toxic + g.clean);
                }
            }
            // Free-text categories group case- and spacing-insensitively.
            let cats: HashSet<String> = breakdown(&models, &answers, &meta, Dimension::Category)
                .into_iter().map(|g| g.key).collect();
            prop_assert!(!cats.contains("Mockery") && !cats.contains("identity  hate"));
        }

        // Invariant: a group's correct count is exactly its posts whose
        // verdict equals the truth (checked on the kind dimension, where
        // the groups are known).
        #[test]
        fn group_scores_are_exact(posts in prop::collection::vec(post(), 0..60)) {
            let (models, answers, meta) = build(&posts);
            for g in breakdown(&models, &answers, &meta, Dimension::Kind) {
                let mine: Vec<&Post> = posts.iter().filter(|p| p.holdout && match p.kind {
                    Some(k) => serde_json::to_value(k).unwrap().as_str() == Some(g.key.as_str()),
                    None => g.key == NOT_RECORDED,
                }).collect();
                let right = mine.iter().filter(|p| p.verdict.flatten() == Some(p.toxic)).count();
                prop_assert_eq!(g.per_model[0].1.rate.hits as usize, right);
                prop_assert_eq!(g.toxic as usize, mine.iter().filter(|p| p.toxic).count());
            }
        }

        // Invariant: the borderline flag rate counts, per model, toxic calls
        // over answered posts, every borderline post landing in exactly one
        // of flagged / not flagged / unanswered; the section shows exactly
        // when there are borderline posts.
        #[test]
        fn borderline_flag_rate_is_exact(verdicts in prop::collection::vec(prop::option::of(prop::option::of(any::<bool>())), 0..40)) {
            let mut recs = HashMap::new();
            let mut ids = HashSet::new();
            for (i, v) in verdicts.iter().enumerate() {
                let id = format!("b{i}");
                ids.insert(id.clone());
                if let Some(v) = v { recs.insert(id, rec(*v)); }
            }
            // A verdict for a post that is not borderline must not count.
            recs.insert("other".into(), rec(Some(true)));
            let per = borderline_stats(&[("m".into(), recs)], &ids);
            let sc = per[0].1;
            let flagged = verdicts.iter().filter(|v| **v == Some(Some(true))).count();
            let answered = verdicts.iter().filter(|v| v.flatten().is_some()).count();
            prop_assert_eq!((sc.rate.hits as usize, sc.rate.n as usize), (flagged, answered));
            prop_assert_eq!(sc.unanswered as usize, verdicts.len() - answered);
            let text = render_borderline(ids.len(), &per);
            prop_assert_eq!(text.is_empty(), ids.is_empty());
        }
    }

    /// Requirement: a breakdown shows at most MAX_GROUPS groups, sums the
    /// rest into one line, and prints each group's size and model rates.
    #[test]
    fn a_long_breakdown_is_capped() {
        let groups: Vec<Group> = (0..MAX_GROUPS + 3)
            .map(|i| Group {
                key: format!("cat{i:02}"),
                toxic: 2,
                clean: 1,
                per_model: vec![(
                    "s1-master".into(),
                    SubsetScore {
                        rate: Rate { hits: 2, n: 3 },
                        unanswered: 0,
                    },
                )],
            })
            .collect();
        let text = render_breakdown(Dimension::Category, &groups);
        assert!(text.contains("BY CLAUDE'S CATEGORY"), "{text}");
        assert!(
            text.contains("cat00 — 3 posts (2 toxic, 1 clean)"),
            "{text}"
        );
        assert!(text.contains("s1-master      2/3 right"), "{text}");
        assert!(
            text.contains(&format!("cat{:02}", MAX_GROUPS - 1)),
            "{text}"
        );
        assert!(!text.contains(&format!("cat{:02}", MAX_GROUPS)), "{text}");
        assert!(
            text.contains("… 3 more groups, 9 posts, not shown"),
            "{text}"
        );
        let short = render_breakdown(Dimension::Kind, &groups[..2]);
        assert!(!short.contains("more groups"), "{short}");
        let one = Group {
            toxic: 0,
            clean: 1,
            ..groups[0].clone()
        };
        let text = render_breakdown(Dimension::Kind, &[one]);
        assert!(text.contains("cat00 — 1 post (0 toxic, 1 clean)"), "{text}");
        assert_eq!(render_breakdown(Dimension::Kind, &[]), "");
    }

    /// Requirement: the BORDERLINE section says the posts are outside
    /// every accuracy figure and prints each model's flag rate.
    #[test]
    fn the_borderline_section_reads_plainly() {
        let text = render_borderline(
            7,
            &[(
                "cope-b".into(),
                SubsetScore {
                    rate: Rate { hits: 3, n: 6 },
                    unanswered: 1,
                },
            )],
        );
        assert!(text.contains("BORDERLINE — 7 posts"), "{text}");
        assert!(text.contains("Not in any accuracy figure"), "{text}");
        assert!(
            text.contains("cope-b         3/6 flagged toxic (50%"),
            "{text}"
        );
        assert!(text.contains(", 1 unanswered"), "{text}");
        // A model that answered everything shows no "unanswered" note.
        let full = render_borderline(
            2,
            &[(
                "detoxify".into(),
                SubsetScore {
                    rate: Rate { hits: 1, n: 2 },
                    unanswered: 0,
                },
            )],
        );
        assert!(!full.contains("unanswered"), "{full}");
    }
}
