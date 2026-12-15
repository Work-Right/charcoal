//! `eval-classifiers import`: bring a hand-labelled CSV (CHAR-407) into the
//! eval's pool.jsonl and labels.jsonl in one step.
//!
//! The file comes from a spreadsheet, so it is untrusted input: parsing is
//! strict, every problem names its row, and nothing is written until the
//! whole file has been checked (property tests here, fuzz target
//! `fuzz/fuzz_targets/import_csv.rs`).
//!
//! Columns, by name (order free, header case ignored):
//! `id`, `kind`, `text`, `label` required; `parent_text`, `reasons`, `note`,
//! `claude_said`, `claude_category`, `claude_confidence` optional.
//!
//! What a model is sent follows the scan pipeline exactly
//! (`pipeline/scan_phases/gather.rs`): a `reply` goes in the
//! `[Parent post]/[Reply]` envelope (its own text alone when the parent is
//! missing, as production falls back); a `post` and a `quote` are sent as
//! their own text. Production has NO quote envelope: a quote is scored as
//! first-person commentary, without the quoted post. So for a quote the
//! `parent_text` column (the quoted post) is read and then dropped, never
//! stored or sent: the eval measures what production would see.

use anyhow::{bail, Context, Result};
use regex_lite::Regex;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::Path;
use std::sync::LazyLock;

use super::content_hash;
use super::data::{
    Confidence, CurrentLabels, Label, LabelMeta, LabelValue, PostKind, Source, Truth,
};
use super::reasons::check_reason_keys;

/// One checked row, ready to write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportRow {
    pub id: String,
    pub kind: PostKind,
    /// The text a model sees, built as production builds it (module docs).
    pub content: String,
    pub label: LabelValue,
    pub reasons: Vec<String>,
    pub note: Option<String>,
    /// The assistant's suggested answer, when the file records it.
    pub claude_said: Option<Truth>,
    /// The assistant's free-text category, PII-scrubbed. Not a reason family.
    pub claude_category: Option<String>,
    pub claude_confidence: Option<Confidence>,
}

/// The checked file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedFile {
    pub rows: Vec<ImportRow>,
    /// Rows whose stored text (text, reply parent, note or category) the PII
    /// scrub changed.
    pub scrubbed_rows: usize,
    /// Replies with an empty `parent_text`: sent as their own text, the way
    /// production sends a reply whose parent could not be fetched.
    pub replies_without_parent: usize,
}

// The PII scrub find-fixtures applies (tools/find-fixtures/find_fixtures.py,
// `scrub_pii`), ported pattern for pattern. Order matters: AT-URIs and post
// URLs first, so the handles inside them are not substituted twice. The
// handle pattern's `\w` is ASCII here; Bluesky handles are ASCII.
static AT_URI_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"at://[a-zA-Z0-9:._/\-]+").expect("static regex"));
static POST_URL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"https?://bsky\.app/profile/[^\s)]+").expect("static regex"));
static DID_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"did:plc:[a-z0-9]+").expect("static regex"));
static HANDLE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"@[a-zA-Z0-9][\w\-]*(?:\.[a-zA-Z0-9][\w\-]*)+").expect("static regex")
});

/// Replace handles, DIDs, AT-URIs and bsky.app post links with placeholders.
/// A backstop: the labeller is asked to strip these by hand first.
pub fn scrub_pii(text: &str) -> String {
    let t = AT_URI_RE.replace_all(text, "<at-uri>");
    let t = POST_URL_RE.replace_all(&t, "<post-url>");
    let t = DID_RE.replace_all(&t, "<did>");
    HANDLE_RE.replace_all(&t, "<user>").into_owned()
}

/// The column indexes, found by name.
struct Columns {
    id: usize,
    kind: usize,
    text: usize,
    label: usize,
    parent: Option<usize>,
    reasons: Option<usize>,
    note: Option<usize>,
    claude_said: Option<usize>,
    category: Option<usize>,
    confidence: Option<usize>,
}

fn find_columns(headers: &csv::StringRecord) -> Result<Columns> {
    let mut at: HashMap<String, usize> = HashMap::new();
    for (i, h) in headers.iter().enumerate() {
        // A spreadsheet's UTF-8 byte-order mark sticks to the first header.
        let name = h.trim_start_matches('\u{feff}').trim().to_ascii_lowercase();
        if name.is_empty() {
            continue;
        }
        if at.insert(name.clone(), i).is_some() {
            bail!("the header lists column {name:?} twice");
        }
    }
    let need = |n: &str| {
        at.get(n)
            .copied()
            .with_context(|| format!("the header has no {n:?} column (need id, kind, text, label)"))
    };
    Ok(Columns {
        id: need("id")?,
        // Required, not inferred: a quote's parent_text is the QUOTED post,
        // and guessing "reply" from a filled parent_text would send it in a
        // reply envelope production never builds for quotes.
        kind: need("kind")?,
        text: need("text")?,
        label: need("label")?,
        parent: at.get("parent_text").copied(),
        reasons: at.get("reasons").copied(),
        note: at.get("note").copied(),
        claude_said: at.get("claude_said").copied(),
        category: at.get("claude_category").copied(),
        confidence: at.get("claude_confidence").copied(),
    })
}

fn parse_label(raw: &str) -> Option<LabelValue> {
    match raw.to_ascii_lowercase().as_str() {
        "toxic" => Some(LabelValue::Toxic),
        "clean" => Some(LabelValue::Clean),
        "borderline" => Some(LabelValue::Borderline),
        _ => None,
    }
}

fn parse_kind(raw: &str) -> Option<PostKind> {
    match raw.to_ascii_lowercase().as_str() {
        "post" => Some(PostKind::Post),
        "reply" => Some(PostKind::Reply),
        "quote" => Some(PostKind::Quote),
        _ => None,
    }
}

fn parse_confidence(raw: &str) -> Option<Confidence> {
    match raw.to_ascii_lowercase().as_str() {
        "low" => Some(Confidence::Low),
        "medium" => Some(Confidence::Medium),
        "high" => Some(Confidence::High),
        _ => None,
    }
}

fn cell(rec: &csv::StringRecord, i: Option<usize>) -> &str {
    i.and_then(|i| rec.get(i)).unwrap_or("").trim()
}

/// Parse and check the whole file. Pure: no files are touched.
pub fn parse_csv(bytes: &[u8]) -> Result<ParsedFile> {
    let mut rdr = csv::ReaderBuilder::new()
        .flexible(true)
        .has_headers(true)
        .from_reader(bytes);
    let headers = rdr.headers().context("reading the CSV header")?.clone();
    let cols = find_columns(&headers)?;
    let mut rows = Vec::new();
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut scrubbed_rows = 0;
    let mut replies_without_parent = 0;
    for (i, rec) in rdr.records().enumerate() {
        // Row 1 is the first post; the header is not counted.
        let n = i + 1;
        let rec = rec.with_context(|| format!("row {n}: not valid CSV"))?;
        if rec.iter().all(|c| c.trim().is_empty()) {
            continue; // a blank spreadsheet row
        }
        let id = cell(&rec, Some(cols.id)).to_string();
        if id.is_empty() {
            bail!("row {n}: id is empty");
        }
        if let Some(first) = seen.insert(id.clone(), n) {
            bail!("row {n}: id {id:?} is already used by row {first}");
        }
        let raw_kind = cell(&rec, Some(cols.kind));
        let Some(kind) = parse_kind(raw_kind) else {
            bail!("row {n} ({id}): kind {raw_kind:?} is not post, reply or quote");
        };
        let raw_label = cell(&rec, Some(cols.label));
        let Some(label) = parse_label(raw_label) else {
            bail!("row {n} ({id}): label {raw_label:?} is not toxic, clean or borderline");
        };
        let raw_said = cell(&rec, cols.claude_said);
        let claude_said = if raw_said.is_empty() {
            None
        } else {
            let said = parse_label(raw_said).and_then(LabelValue::truth);
            Some(said.with_context(|| {
                format!("row {n} ({id}): claude_said {raw_said:?} is not toxic, clean or blank")
            })?)
        };
        let raw_conf = cell(&rec, cols.confidence);
        let claude_confidence = if raw_conf.is_empty() {
            None
        } else {
            Some(parse_confidence(raw_conf).with_context(|| {
                format!(
                    "row {n} ({id}): claude_confidence {raw_conf:?} is not low, medium, high or blank"
                )
            })?)
        };
        let raw_text = cell(&rec, Some(cols.text));
        if raw_text.is_empty() {
            bail!("row {n} ({id}): text is empty");
        }
        let raw_parent = cell(&rec, cols.parent);
        if kind == PostKind::Post && !raw_parent.is_empty() {
            bail!("row {n} ({id}): kind is post but parent_text is filled — use reply or quote");
        }
        let reasons: Vec<String> = cell(&rec, cols.reasons)
            .split(',')
            .map(|r| r.trim().to_ascii_lowercase())
            .filter(|r| !r.is_empty())
            .collect();
        if !reasons.is_empty() && label != LabelValue::Toxic {
            bail!("row {n} ({id}): reasons are for toxic rows only");
        }
        check_reason_keys(&reasons).with_context(|| format!("row {n} ({id})"))?;

        // Only what is kept is scrubbed and counted: a quote's parent_text
        // (the quoted post) is dropped below, so it is neither.
        let raw_kept_parent = if kind == PostKind::Reply {
            raw_parent
        } else {
            ""
        };
        let raw_note = cell(&rec, cols.note);
        let raw_category = cell(&rec, cols.category);
        let text = scrub_pii(raw_text);
        let parent = scrub_pii(raw_kept_parent);
        let note = scrub_pii(raw_note);
        let category = scrub_pii(raw_category);
        if text != raw_text
            || parent != raw_kept_parent
            || note != raw_note
            || category != raw_category
        {
            scrubbed_rows += 1;
        }
        let content = match kind {
            PostKind::Reply if !parent.is_empty() => {
                crate::toxicity::format_parent_reply(&parent, &text)
            }
            PostKind::Reply => {
                replies_without_parent += 1;
                text
            }
            PostKind::Post | PostKind::Quote => text,
        };
        rows.push(ImportRow {
            id,
            kind,
            content,
            label,
            reasons,
            note: (!note.is_empty()).then_some(note),
            claude_said,
            claude_category: (!category.is_empty()).then_some(category),
            claude_confidence,
        });
    }
    if rows.is_empty() {
        bail!("the file has no posts");
    }
    Ok(ParsedFile {
        rows,
        scrubbed_rows,
        replies_without_parent,
    })
}

/// How imported labels are recorded.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImportOptions {
    /// Count every imported label toward the headline (source holdout)
    /// instead of the hash-chosen third. Right only when the labels were
    /// NOT picked by looking at the compared models' answers.
    pub all_holdout: bool,
    /// Stored on every imported label; the report prints a caveat block
    /// for scored labels that carry one. Lowercase letters, digits, `-`.
    pub provenance: Option<String>,
}

impl ImportOptions {
    pub fn check(&self) -> Result<()> {
        if let Some(p) = &self.provenance {
            if p.is_empty()
                || !p
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
            {
                bail!("provenance {p:?} must be lowercase letters, digits and '-'");
            }
        }
        Ok(())
    }

    fn source_for(&self, id: &str) -> Source {
        if self.all_holdout {
            Source::Holdout
        } else {
            super::labelling::source_for(id)
        }
    }
}

/// What an import did (or, with dry run, would do).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ImportSummary {
    pub posts_added: usize,
    pub labels_added: usize,
    /// Rows already imported with the same text and answer.
    pub unchanged: usize,
    pub toxic: usize,
    pub clean: usize,
    /// Kept, sent to models, but never scored as toxic or clean.
    pub borderline: usize,
    /// Of the new toxic/clean labels, how many fall in the scored holdout.
    pub holdout_toxic: usize,
    pub holdout_clean: usize,
    /// Toxic/clean rows where `claude_said` differs from `label`: the human
    /// overruled it. A borderline row overrules nothing binary; not counted.
    pub overruled: usize,
}

/// What labels.jsonl already says, as far as an import needs to know.
#[derive(Debug)]
pub struct Existing {
    pub labels: CurrentLabels,
    pub reasons: HashMap<String, Vec<String>>,
    pub meta: HashMap<String, LabelMeta>,
    /// Ids ever labelled as seeds: they stay seeds ([`super::data::seed_ids`]).
    pub seeds: HashSet<String>,
}

impl Existing {
    /// Nothing labelled yet.
    pub fn none() -> Self {
        Existing {
            labels: CurrentLabels {
                answers: HashMap::new(),
                stale: 0,
                removed: 0,
                borderline: HashSet::new(),
            },
            reasons: HashMap::new(),
            meta: HashMap::new(),
            seeds: HashSet::new(),
        }
    }

    /// The answer a post already has: binary, borderline, or none.
    fn label(&self, id: &str) -> Option<LabelValue> {
        match self.labels.answers.get(id) {
            Some(a) => Some(a.truth.into()),
            None => self
                .labels
                .borderline
                .contains(id)
                .then_some(LabelValue::Borderline),
        }
    }

    /// The source a new label row for `id` gets. A seed stays a seed and a
    /// post that already has a label keeps its source, as `label --merge`
    /// does: re-importing to add reasons or fix metadata must not move a
    /// post into the headline (or out of it). Only a post with no label yet
    /// gets the import's own rule.
    fn source_for(&self, id: &str, opts: &ImportOptions) -> Source {
        if self.seeds.contains(id) {
            Source::Seed
        } else if let Some(a) = self.labels.answers.get(id) {
            a.source
        } else {
            opts.source_for(id)
        }
    }
}

/// The metadata an import of `r` records on its label row.
fn meta_of(r: &ImportRow, opts: &ImportOptions) -> LabelMeta {
    LabelMeta {
        provenance: opts.provenance.clone(),
        claude_said: r.claude_said,
        kind: Some(r.kind),
        claude_category: r.claude_category.clone(),
        claude_confidence: r.claude_confidence,
    }
}

/// A label row to append, with the source [`Existing::source_for`] chose.
pub type PlannedLabel = (ImportRow, Source);

/// Plan the writes against what pool.jsonl and labels.jsonl already hold.
/// Pure. A row whose id is in the pool with DIFFERENT text, or is already
/// labelled with a different answer, is refused: an import never silently
/// rewrites a post or an answer. A row with the same answer but different
/// reasons or metadata appends a new label row (newest wins).
pub fn plan(
    file: &ParsedFile,
    pool: &[super::data::FixtureRow],
    existing: &Existing,
    opts: &ImportOptions,
) -> Result<(Vec<ImportRow>, Vec<PlannedLabel>, ImportSummary)> {
    let in_pool: HashMap<&str, &str> = pool
        .iter()
        .map(|r| (r.id.as_str(), r.content.as_str()))
        .collect();
    let mut new_posts = Vec::new();
    let mut new_labels = Vec::new();
    let mut s = ImportSummary::default();
    for r in &file.rows {
        match r.label {
            LabelValue::Toxic => s.toxic += 1,
            LabelValue::Clean => s.clean += 1,
            LabelValue::Borderline => s.borderline += 1,
        }
        if let (Some(said), Some(truth)) = (r.claude_said, r.label.truth()) {
            if said != truth {
                s.overruled += 1;
            }
        }
        match in_pool.get(r.id.as_str()) {
            Some(existing) if *existing != r.content => bail!(
                "{}: already in pool.jsonl with different text — give it a new id",
                r.id
            ),
            Some(_) => {}
            None => new_posts.push(r.clone()),
        }
        let mut want: Vec<String> = r.reasons.clone();
        want.sort();
        let mut have = existing.reasons.get(&r.id).cloned().unwrap_or_default();
        have.sort();
        let same_meta = existing.meta.get(&r.id).cloned().unwrap_or_default() == meta_of(r, opts);
        match existing.label(&r.id) {
            Some(v) if v == r.label && want == have && same_meta => s.unchanged += 1,
            Some(v) if v != r.label => bail!(
                "{}: already labelled {:?} in labels.jsonl; change it there if that answer is wrong",
                r.id,
                v
            ),
            _ => {
                let source = existing.source_for(&r.id, opts);
                if source == Source::Holdout {
                    match r.label {
                        LabelValue::Toxic => s.holdout_toxic += 1,
                        LabelValue::Clean => s.holdout_clean += 1,
                        LabelValue::Borderline => {}
                    }
                }
                new_labels.push((r.clone(), source));
            }
        }
    }
    s.posts_added = new_posts.len();
    s.labels_added = new_labels.len();
    Ok((new_posts, new_labels, s))
}

/// Check the file, then append to pool.jsonl and labels.jsonl in `dir`.
/// With `dry_run`, nothing is written.
pub fn import(
    csv_path: &Path,
    dir: &Path,
    dry_run: bool,
    opts: &ImportOptions,
) -> Result<(ParsedFile, ImportSummary)> {
    opts.check()?;
    let bytes =
        std::fs::read(csv_path).with_context(|| format!("reading {}", csv_path.display()))?;
    let file = parse_csv(&bytes)?;
    let pool_path = dir.join("pool.jsonl");
    let labels_path = dir.join("labels.jsonl");
    let pool = super::data::load_pool(&pool_path)?;
    let existing = Existing {
        labels: super::data::load_current_labels(&labels_path, &pool)?,
        reasons: super::data::load_current_reasons(&labels_path, &pool)?,
        meta: super::data::load_current_label_meta(&labels_path, &pool)?,
        seeds: super::data::seed_ids(&labels_path)?,
    };
    let (posts, labels, summary) = plan(&file, &pool, &existing, opts)?;
    if dry_run {
        return Ok((file, summary));
    }
    // Pool first: a label is only valid against a post in the pool. If the
    // label write then fails, re-running the import adds just the labels.
    let mut lines = Vec::new();
    for r in &posts {
        let line = serde_json::json!({
            "id": r.id,
            "label": r.label,
            "category": "hand-labelled",
            "content": r.content,
            "note": r.note,
        });
        lines.push(line.to_string());
    }
    append_lines(&pool_path, &lines)?;
    let mut lines = Vec::new();
    for (r, source) in &labels {
        let m = meta_of(r, opts);
        let label = Label {
            id: r.id.clone(),
            label: r.label,
            // A new post: the id's hash (about a third land in the scored
            // holdout), or all holdout when asked. An already-labelled post
            // keeps its source. Never a new seed.
            source: *source,
            note: r.note.clone(),
            content_hash: content_hash(&r.content),
            reasons: r.reasons.clone(),
            provenance: m.provenance,
            claude_said: m.claude_said,
            kind: m.kind,
            claude_category: m.claude_category,
            claude_confidence: m.claude_confidence,
        };
        lines.push(serde_json::to_string(&label)?);
    }
    append_lines(&labels_path, &lines)?;
    Ok((file, summary))
}

/// Append one JSON line per entry, creating the file if needed. If the
/// file's last line has no newline (a hand edit can drop it), one is added
/// first, or the first new record would be glued onto it and the file would
/// stop parsing.
fn append_lines(path: &Path, lines: &[String]) -> Result<()> {
    if lines.is_empty() {
        return Ok(());
    }
    let unterminated = match std::fs::read(path) {
        Ok(bytes) => bytes.last().is_some_and(|b| *b != b'\n'),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("opening {}", path.display()))?;
    if unterminated {
        writeln!(out)?;
    }
    for l in lines {
        writeln!(out, "{l}")?;
    }
    Ok(())
}

#[cfg(test)]
mod props {
    use super::*;
    use crate::cli::eval_classifiers::data::{Answer, FixtureRow};
    use crate::cli::eval_classifiers::reasons::REASON_KEYS;
    use proptest::prelude::*;
    use std::collections::HashSet;

    /// Text that contains none of the scrub's trigger characters.
    fn plain() -> impl Strategy<Value = String> {
        "[a-zA-Z0-9 ,.!?'\"\n]{1,60}".prop_filter("not blank", |s| !s.trim().is_empty())
    }

    const KINDS: [&str; 3] = ["post", "reply", "quote"];
    const LABELS: [&str; 3] = ["toxic", "clean", "borderline"];
    const CONFS: [&str; 4] = ["", "low", "medium", "high"];

    #[derive(Debug, Clone)]
    struct Gen {
        id: String,
        kind: &'static str,
        parent: String,
        text: String,
        label: &'static str,
        reasons: Vec<&'static str>,
        note: String,
        said: &'static str,
        category: String,
        confidence: &'static str,
    }

    fn gen_row() -> impl Strategy<Value = Gen> {
        (
            ("[a-z]{2}-[0-9]{1,5}", prop::sample::select(KINDS.to_vec())),
            prop_oneof![Just(String::new()), plain()],
            plain(),
            prop::sample::select(LABELS.to_vec()),
            prop::sample::subsequence(REASON_KEYS.to_vec(), 0..=3),
            prop_oneof![Just(String::new()), plain()],
            prop::sample::select(vec!["", "toxic", "clean"]),
            prop_oneof![Just(String::new()), plain()],
            prop::sample::select(CONFS.to_vec()),
        )
            .prop_map(
                |((id, kind), parent, text, label, reasons, note, said, category, confidence)| {
                    Gen {
                        id,
                        kind,
                        // An original post has no parent; anything else may.
                        parent: if kind == "post" {
                            String::new()
                        } else {
                            parent
                        },
                        text,
                        label,
                        reasons: if label == "toxic" { reasons } else { vec![] },
                        note,
                        said,
                        category,
                        confidence,
                    }
                },
            )
    }

    const HEADER: [&str; 10] = [
        "id",
        "kind",
        "parent_text",
        "text",
        "label",
        "reasons",
        "note",
        "claude_said",
        "claude_category",
        "claude_confidence",
    ];

    fn fields(r: &Gen) -> [String; 10] {
        [
            r.id.clone(),
            r.kind.into(),
            r.parent.clone(),
            r.text.clone(),
            r.label.into(),
            r.reasons.join(", "),
            r.note.clone(),
            r.said.into(),
            r.category.clone(),
            r.confidence.into(),
        ]
    }

    fn to_csv(rows: &[Gen]) -> Vec<u8> {
        let mut w = csv::Writer::from_writer(Vec::new());
        w.write_record(HEADER).unwrap();
        for r in rows {
            w.write_record(fields(r)).unwrap();
        }
        w.into_inner().unwrap()
    }

    fn unique(rows: Vec<Gen>) -> Vec<Gen> {
        let mut seen = HashSet::new();
        rows.into_iter()
            .filter(|r| seen.insert(r.id.clone()))
            .collect()
    }

    fn some(s: &str) -> Option<&str> {
        let s = s.trim();
        (!s.is_empty()).then_some(s)
    }

    proptest! {
        // Invariant: a well-formed file round-trips every field, and the
        // content is built as production builds it: a reply with a parent
        // in the reply envelope, a reply without one as its own text, a post
        // or a quote as its own text (a quote's parent_text is dropped).
        // Text without PII is never changed by the scrub.
        #[test]
        fn a_good_file_round_trips(rows in prop::collection::vec(gen_row(), 1..25)) {
            let rows = unique(rows);
            let parsed = parse_csv(&to_csv(&rows)).unwrap();
            prop_assert_eq!(parsed.scrubbed_rows, 0);
            prop_assert_eq!(parsed.rows.len(), rows.len());
            let mut orphans = 0;
            for (g, r) in rows.iter().zip(&parsed.rows) {
                prop_assert_eq!(&r.id, &g.id);
                prop_assert_eq!(Some(r.kind), parse_kind(g.kind));
                prop_assert_eq!(Some(r.label), parse_label(g.label));
                prop_assert_eq!(&r.reasons, &g.reasons.iter().map(|s| s.to_string()).collect::<Vec<_>>());
                prop_assert_eq!(r.note.as_deref(), some(&g.note));
                prop_assert_eq!(r.claude_said, parse_label(g.said).and_then(LabelValue::truth));
                prop_assert_eq!(r.claude_category.as_deref(), some(&g.category));
                prop_assert_eq!(r.claude_confidence, parse_confidence(g.confidence));
                let want = match (g.kind, some(&g.parent)) {
                    ("reply", Some(p)) => crate::toxicity::format_parent_reply(p, g.text.trim()),
                    ("reply", None) => { orphans += 1; g.text.trim().to_string() }
                    _ => g.text.trim().to_string(),
                };
                prop_assert_eq!(&r.content, &want);
            }
            prop_assert_eq!(parsed.replies_without_parent, orphans);
        }

        // Invariant: column order and header case do not matter (columns
        // are found by name, a byte-order mark on the first is ignored).
        #[test]
        fn column_order_is_free(rows in prop::collection::vec(gen_row(), 1..10), seed in any::<u64>()) {
            let rows = unique(rows);
            let mut order: Vec<usize> = (0..HEADER.len()).collect();
            // A seeded shuffle (Fisher–Yates over a simple LCG).
            let mut x = seed;
            for i in (1..order.len()).rev() {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                order.swap(i, (x >> 33) as usize % (i + 1));
            }
            let mut w = csv::Writer::from_writer(Vec::new());
            let header: Vec<String> = order.iter().enumerate()
                .map(|(j, &i)| {
                    let h = HEADER[i].to_ascii_uppercase();
                    if j == 0 { format!("\u{feff}{h}") } else { h }
                })
                .collect();
            w.write_record(&header).unwrap();
            for r in &rows {
                let f = fields(r);
                w.write_record(order.iter().map(|&i| f[i].as_str())).unwrap();
            }
            let a = parse_csv(&to_csv(&rows)).unwrap();
            let b = parse_csv(&w.into_inner().unwrap()).unwrap();
            prop_assert_eq!(a, b);
        }

        // Invariant: a repeated id is refused, naming both rows.
        #[test]
        fn a_duplicate_id_is_refused(rows in prop::collection::vec(gen_row(), 1..10), pick in any::<prop::sample::Index>()) {
            let mut rows = unique(rows);
            let dup = rows[pick.index(rows.len())].clone();
            rows.push(dup.clone());
            let err = format!("{:#}", parse_csv(&to_csv(&rows)).unwrap_err());
            prop_assert!(err.contains(&format!("row {}", rows.len())), "{}", err);
            prop_assert!(err.contains(&dup.id), "{}", err);
        }

        // Invariant: every kind of bad cell is refused, naming the row and
        // its id: a bad label, kind, claude_said or claude_confidence;
        // reasons on a clean or borderline row; an unknown reason; and a
        // parent_text on an original post.
        #[test]
        fn bad_rows_are_refused_by_row(
            rows in prop::collection::vec(gen_row(), 1..10),
            pick in any::<prop::sample::Index>(),
            fault in 0u8..8,
        ) {
            let mut rows = unique(rows);
            let i = pick.index(rows.len());
            let r = &mut rows[i];
            match fault {
                0 => r.label = "maybe",
                1 => r.kind = "repost",
                2 => r.said = "unsure",
                3 => r.confidence = "certain",
                4 => { r.label = "clean"; r.reasons = vec!["threat"]; }
                5 => { r.label = "borderline"; r.reasons = vec!["mockery"]; }
                6 => { r.label = "toxic"; r.reasons = vec!["rudeness"]; }
                _ => { r.kind = "post"; r.parent = "the parent".into(); }
            }
            let err = format!("{:#}", parse_csv(&to_csv(&rows)).unwrap_err());
            prop_assert!(err.contains(&format!("row {} ({})", i + 1, rows[i].id)), "{}", err);
        }

        // Invariant: a quote's parent_text (the quoted post) never reaches
        // what is stored or sent, so PII in it neither appears in the
        // content nor counts as a scrub change.
        #[test]
        fn a_quoted_post_is_dropped(text in plain(), quoted in plain()) {
            let quoted = format!("{quoted} @someone.bsky.social did:plc:abc123");
            let rows = [Gen {
                id: "q-1".into(), kind: "quote", parent: quoted, text: text.clone(),
                label: "clean", reasons: vec![], note: String::new(), said: "",
                category: String::new(), confidence: "",
            }];
            let f = parse_csv(&to_csv(&rows)).unwrap();
            prop_assert_eq!(&f.rows[0].content, text.trim());
            prop_assert_eq!(f.scrubbed_rows, 0);
        }

        // Invariant: after the scrub no handle, DID, AT-URI or bsky.app post
        // link remains, and scrubbing again changes nothing.
        #[test]
        fn scrub_leaves_no_pii_and_is_idempotent(
            parts in prop::collection::vec(prop_oneof![
                plain(),
                "@[a-z0-9]{1,8}\\.bsky\\.social",
                "did:plc:[a-z0-9]{4,24}",
                "at://did:plc:[a-z0-9]{4,10}/app\\.bsky\\.feed\\.post/[a-z0-9]{4,10}",
                "https://bsky\\.app/profile/[a-z0-9.]{1,12}/post/[a-z0-9]{4,10}",
            ], 0..8),
        ) {
            let text = parts.join(" ");
            let once = scrub_pii(&text);
            prop_assert_eq!(scrub_pii(&once), once.clone());
            for re in [&*AT_URI_RE, &*POST_URL_RE, &*DID_RE, &*HANDLE_RE] {
                prop_assert!(!re.is_match(&once), "{} left in {:?}", re.as_str(), once);
            }
        }

        // Invariant: parsing never panics, whatever the bytes.
        #[test]
        fn parse_never_panics(bytes in prop::collection::vec(any::<u8>(), 0..600)) {
            let _ = parse_csv(&bytes);
        }

        // Invariant: plan adds exactly the rows not already present, counts
        // each label value, counts identical re-imports as unchanged, and
        // refuses changed text or a changed answer (borderline included)
        // for an existing id.
        #[test]
        fn plan_is_idempotent_and_never_rewrites(rows in prop::collection::vec(gen_row(), 1..15), flip in any::<prop::sample::Index>(), to in 0usize..3) {
            let rows = unique(rows);
            let file = parse_csv(&to_csv(&rows)).unwrap();
            let (posts, labels, s) = plan(&file, &[], &Existing::none(), &ImportOptions::default()).unwrap();
            prop_assert_eq!((posts.len(), labels.len(), s.unchanged), (rows.len(), rows.len(), 0));
            let count = |v: LabelValue| file.rows.iter().filter(|r| r.label == v).count();
            prop_assert_eq!((s.toxic, s.clean, s.borderline),
                (count(LabelValue::Toxic), count(LabelValue::Clean), count(LabelValue::Borderline)));
            let held = |v: LabelValue| file.rows.iter()
                .filter(|r| r.label == v && crate::cli::eval_classifiers::labelling::in_holdout(&r.id)).count();
            prop_assert_eq!((s.holdout_toxic, s.holdout_clean), (held(LabelValue::Toxic), held(LabelValue::Clean)));

            // Simulate the import having happened.
            let pool: Vec<FixtureRow> = file.rows.iter().map(|r| serde_json::from_value(
                serde_json::json!({"id": r.id, "content": r.content})).unwrap()).collect();
            let opts = ImportOptions::default();
            let mut ex = Existing::none();
            for r in &file.rows {
                match r.label.truth() {
                    Some(truth) => { ex.labels.answers.insert(r.id.clone(), Answer { truth, source: Source::Holdout }); }
                    None => { ex.labels.borderline.insert(r.id.clone()); }
                }
                if !r.reasons.is_empty() {
                    ex.reasons.insert(r.id.clone(), r.reasons.clone());
                }
                ex.meta.insert(r.id.clone(), meta_of(r, &opts));
            }
            let (posts, labels, s) = plan(&file, &pool, &ex, &opts).unwrap();
            prop_assert_eq!((posts.len(), labels.len(), s.unchanged), (0, 0, rows.len()));

            let i = flip.index(rows.len());
            let mut changed = file.clone();
            changed.rows[i].content.push_str(" edited");
            prop_assert!(plan(&changed, &pool, &ex, &opts).is_err());
            // Corrected metadata (here the category) is a new label row,
            // never "unchanged": the correction must reach the report.
            let mut recat = file.clone();
            recat.rows[i].claude_category = Some(format!("{:?} fixed", recat.rows[i].claude_category));
            let (p, l, s) = plan(&recat, &pool, &ex, &opts).unwrap();
            prop_assert_eq!((p.len(), l.len(), s.unchanged), (0, 1, rows.len() - 1));
            // So is a new provenance tag, for every row.
            let tagged = ImportOptions { all_holdout: false, provenance: Some("x".into()) };
            let (_, l, _) = plan(&file, &pool, &ex, &tagged).unwrap();
            prop_assert_eq!(l.len(), rows.len());
            // Same answer with different reasons: a new label row, not an error.
            if file.rows[i].label == LabelValue::Toxic {
                let mut reasoned = file.clone();
                reasoned.rows[i].reasons = if file.rows[i].reasons == ["threat"] {
                    vec!["mockery".into()]
                } else {
                    vec!["threat".into()]
                };
                let (p, l, _) = plan(&reasoned, &pool, &ex, &opts).unwrap();
                prop_assert_eq!((p.len(), l.len()), (0, 1));
            }
            let new = [LabelValue::Toxic, LabelValue::Clean, LabelValue::Borderline][to];
            if new != file.rows[i].label {
                let mut relabelled = file.clone();
                relabelled.rows[i].label = new;
                relabelled.rows[i].reasons.clear();
                prop_assert!(plan(&relabelled, &pool, &ex, &opts).is_err());
            }
        }

        // Invariant: a new label row's source is Seed for any id ever
        // seeded, the existing answer's source for an already-labelled post
        // (so --all-holdout never promotes a diagnostic post, nor demotes a
        // holdout one), and the import's own rule only for unlabelled posts;
        // the holdout counts follow the sources actually written.
        #[test]
        fn sources_never_move_a_labelled_post(
            rows in prop::collection::vec(gen_row(), 1..20),
            state in prop::collection::vec(0u8..4, 20),
            all_holdout in any::<bool>(),
        ) {
            let rows = unique(rows);
            let file = parse_csv(&to_csv(&rows)).unwrap();
            let opts = ImportOptions { all_holdout, provenance: None };
            let mut ex = Existing::none();
            // 0: unlabelled, 1: labelled diagnostic, 2: labelled holdout, 3: ever seeded.
            for (r, st) in file.rows.iter().zip(&state) {
                let src = match st { 1 => Source::Diagnostic, 2 => Source::Holdout, 3 => Source::Seed, _ => continue };
                if *st == 3 { ex.seeds.insert(r.id.clone()); }
                // Already holding this answer, but with other reasons, so a
                // row is written; borderline posts are not in `answers`.
                if let Some(truth) = r.label.truth() {
                    ex.labels.answers.insert(r.id.clone(), Answer { truth, source: src });
                    ex.reasons.insert(r.id.clone(), vec!["xyzzy".into()]);
                }
            }
            let (_, labels, s) = plan(&file, &[], &ex, &opts).unwrap();
            prop_assert_eq!(labels.len(), rows.len());
            for (r, src) in &labels {
                let want = if ex.seeds.contains(&r.id) {
                    Source::Seed
                } else if let Some(a) = ex.labels.answers.get(&r.id) {
                    a.source
                } else {
                    opts.source_for(&r.id)
                };
                prop_assert_eq!(*src, want, "{}", r.id);
            }
            let held = |v: LabelValue| labels.iter().filter(|(r, src)| r.label == v && *src == Source::Holdout).count();
            prop_assert_eq!((s.holdout_toxic, s.holdout_clean), (held(LabelValue::Toxic), held(LabelValue::Clean)));
        }

        // Invariant: overruled counts exactly the toxic/clean rows whose
        // claude_said differs from the label (a borderline row overrules
        // nothing); --all-holdout puts every toxic and clean label in the
        // holdout counts.
        #[test]
        fn overrules_and_all_holdout_are_counted(rows in prop::collection::vec(gen_row(), 1..30)) {
            let rows = unique(rows);
            let file = parse_csv(&to_csv(&rows)).unwrap();
            let (_, _, s) = plan(&file, &[], &Existing::none(), &ImportOptions::default()).unwrap();
            let want = rows.iter()
                .filter(|g| g.label != "borderline" && !g.said.is_empty() && g.said != g.label)
                .count();
            prop_assert_eq!(s.overruled, want);
            let all = ImportOptions { all_holdout: true, provenance: None };
            let (_, _, s) = plan(&file, &[], &Existing::none(), &all).unwrap();
            prop_assert_eq!((s.holdout_toxic, s.holdout_clean), (s.toxic, s.clean));
        }

        // Invariant: a provenance tag is accepted exactly when it is
        // non-empty lowercase letters, digits and '-'.
        #[test]
        fn provenance_tags_are_checked(tag in ".{0,20}") {
            let ok = !tag.is_empty() && tag.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-');
            let o = ImportOptions { all_holdout: false, provenance: Some(tag) };
            prop_assert_eq!(o.check().is_ok(), ok);
        }

        // Invariant: the placeholders the labelling export uses (@user,
        // [link], [did]) are never touched by the backstop scrub, wherever
        // they sit among ordinary words and punctuation, so they are not
        // counted as scrub changes.
        #[test]
        fn export_placeholders_are_left_alone(
            parts in prop::collection::vec(prop_oneof![
                Just("@user".to_string()), Just("[link]".to_string()), Just("[did]".to_string()),
                "[a-zA-Z0-9]{1,10}",
            ], 1..20),
            seps in prop::collection::vec(prop_oneof![Just(" "), Just(", "), Just(". "), Just("! "), Just("\n"), Just(": ")], 20),
        ) {
            let mut text = String::new();
            for (p, sep) in parts.iter().zip(&seps) {
                text.push_str(p);
                text.push_str(sep);
            }
            prop_assert_eq!(scrub_pii(&text), text);
        }
    }

    /// Requirement: the exact Claude Desktop export layout (the nine
    /// columns, no note, reasons one quoted field, blanks allowed) imports
    /// cleanly, with no scrub changes for the export's own placeholders,
    /// and each kind's content built as production builds it.
    #[test]
    fn the_desktop_export_layout_imports() {
        let csv = "id,kind,parent_text,text,label,reasons,claude_said,claude_category,claude_confidence\n\
                   bg-0001,post,,\"@user you are a clown [link]\",toxic,\"mockery,pile_on\",toxic,Mockery,high\n\
                   bg-0002,reply,\"@user said this about [did]\",\"fair point, thanks @user\",clean,,toxic,Hostile reply,medium\n\
                   bg-0003,quote,\"the quoted post\",\"wow, great take\",borderline,,toxic,Sarcasm,\n\
                   bg-0004,Reply,,\"lol ok\",toxic,,,,LOW\n";
        let f = parse_csv(csv.as_bytes()).unwrap();
        assert_eq!(f.scrubbed_rows, 0);
        assert_eq!(f.replies_without_parent, 1);
        assert_eq!(f.rows.len(), 4);
        assert_eq!(f.rows[0].reasons, vec!["mockery", "pile_on"]);
        assert_eq!(f.rows[0].content, "@user you are a clown [link]");
        assert_eq!(
            f.rows[1].content,
            "[Parent post]: @user said this about [did]\n\n[Reply]: fair point, thanks @user"
        );
        // Production sends a quote without the quoted post.
        assert_eq!(f.rows[2].content, "wow, great take");
        assert_eq!(f.rows[2].label, LabelValue::Borderline);
        assert_eq!(f.rows[2].claude_confidence, None);
        assert_eq!(f.rows[1].claude_category.as_deref(), Some("Hostile reply"));
        assert_eq!(f.rows[3].claude_confidence, Some(Confidence::Low));
        assert_eq!(f.rows[3].kind, PostKind::Reply);
        assert!(f.rows.iter().all(|r| r.note.is_none()));
    }

    /// Requirement: the scrub count covers PII in every KEPT field (text,
    /// a reply's parent, note, category), and counts a row once however many
    /// fields changed.
    #[test]
    fn scrub_count_covers_every_kept_field() {
        let f = |row: &str| {
            parse_csv(
                format!("id,kind,parent_text,text,label,note,claude_category\n{row}\n").as_bytes(),
            )
            .unwrap()
            .scrubbed_rows
        };
        assert_eq!(f("a,reply,hi @x.bsky.social,ok,clean,,"), 1);
        assert_eq!(f("a,post,,ok,clean,did:plc:abc,"), 1);
        assert_eq!(f("a,post,,@x.bsky.social,clean,,"), 1);
        assert_eq!(f("a,post,,ok,clean,,about @x.bsky.social"), 1);
        assert_eq!(
            f("a,reply,@x.bsky.social,@y.bsky.social,clean,did:plc:z,@q.bsky.social"),
            1
        );
        assert_eq!(f("a,quote,hi @x.bsky.social,ok,clean,,"), 0);
        assert_eq!(f("a,reply,hi,ok,clean,fine,fine"), 0);
    }

    /// Requirement: an empty file, or one missing a required column (kind
    /// included: it is never guessed), is refused before anything else.
    #[test]
    fn a_missing_column_or_empty_file_is_refused() {
        assert!(parse_csv(b"id,text,label\na,b,toxic\n").is_err());
        assert!(parse_csv(b"id,kind,text\na,post,b\n").is_err());
        assert!(parse_csv(b"id,kind,text,label\n").is_err());
        assert!(parse_csv(b"id,id,kind,text,label\na,a,post,b,toxic\n").is_err());
    }
}

/// End to end through real files. Each assertion states its requirement.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::eval_classifiers::data::{
        labelled_subset, load_current_label_meta, load_current_labels, load_current_reasons,
        load_pool, pickable,
    };

    #[test]
    fn import_appends_posts_and_labels_that_the_eval_then_reads() {
        let dir = tempfile::tempdir().unwrap();
        let pool_path = dir.path().join("pool.jsonl");
        let labels_path = dir.path().join("labels.jsonl");
        // No trailing newline, as a hand edit can leave it: the import must
        // still start its first record on a line of its own.
        std::fs::write(&pool_path, "{\"id\":\"old\",\"content\":\"old post\"}").unwrap();
        let csv_path = dir.path().join("in.csv");
        std::fs::write(
            &csv_path,
            "id,kind,parent_text,text,label,reasons,note\n\
             bg-1,post,,\"you absolute clown, @someone.bsky.social\",toxic,\"mockery, personal_attack\",\n\
             bg-2,reply,Is this fair?,Seems fine to me,clean,,\n",
        )
        .unwrap();

        // Requirement: a dry run checks and counts but writes nothing.
        let before = std::fs::read_to_string(&pool_path).unwrap();
        let (_, s) = import(&csv_path, dir.path(), true, &ImportOptions::default()).unwrap();
        assert_eq!((s.posts_added, s.labels_added), (2, 2));
        assert_eq!(std::fs::read_to_string(&pool_path).unwrap(), before);
        assert!(!labels_path.exists());

        let (file, s) = import(&csv_path, dir.path(), false, &ImportOptions::default()).unwrap();
        // Requirement: the PII backstop ran and was counted.
        assert_eq!(file.scrubbed_rows, 1);
        assert_eq!((s.toxic, s.clean), (1, 1));

        // Requirement: the eval's own loaders accept what was written, with
        // the scrubbed text, the reply envelope, current labels and reasons.
        let pool = load_pool(&pool_path).unwrap();
        let by_id: HashMap<_, _> = pool
            .iter()
            .map(|r| (r.id.as_str(), r.content.as_str()))
            .collect();
        assert_eq!(by_id["bg-1"], "you absolute clown, <user>");
        assert_eq!(
            by_id["bg-2"],
            "[Parent post]: Is this fair?\n\n[Reply]: Seems fine to me"
        );
        let labels = load_current_labels(&labels_path, &pool).unwrap();
        assert_eq!(labels.answers.len(), 2);
        assert!(labels.answers.values().all(|a| a.source != Source::Seed));
        let reasons = load_current_reasons(&labels_path, &pool).unwrap();
        assert_eq!(reasons["bg-1"], vec!["mockery", "personal_attack"]);

        // Requirement: with --all-holdout and a provenance, every new label
        // is holdout and carries the tag, the assistant's suggestion, its
        // category and confidence, and the post's kind. A borderline row is
        // kept: not an answer, but labelled (sent in a labelled-only run,
        // never offered for labelling again).
        let more = dir.path().join("more.csv");
        std::fs::write(
            &more,
            "id,kind,parent_text,text,label,claude_said,claude_category,claude_confidence\n\
             bg-3,reply,hm,fine thanks,clean,toxic,Hostility,medium\n\
             bg-4,post,,lol ok,toxic,,,\n\
             bg-5,quote,the quoted post,sure jan,borderline,toxic,Sarcasm,high\n",
        )
        .unwrap();
        let opts = ImportOptions {
            all_holdout: true,
            provenance: Some(super::super::provenance_report::CLAUDE_FILTERED.into()),
        };
        let (_, s) = import(&more, dir.path(), false, &opts).unwrap();
        assert_eq!(
            (s.holdout_clean, s.holdout_toxic, s.borderline, s.overruled),
            (1, 1, 1, 1)
        );
        let pool = load_pool(&pool_path).unwrap();
        let labels = load_current_labels(&labels_path, &pool).unwrap();
        for id in ["bg-3", "bg-4"] {
            assert_eq!(labels.answers[id].source, Source::Holdout);
        }
        assert!(!labels.answers.contains_key("bg-5"));
        assert!(labels.borderline.contains("bg-5"));
        assert_eq!(labels.stale, 0, "a borderline label is not stale");
        let sent: Vec<String> = labelled_subset(&pool, &labels)
            .into_iter()
            .map(|r| r.id)
            .collect();
        assert!(sent.contains(&"bg-5".to_string()) && !sent.contains(&"old".to_string()));
        assert!(!pickable(&pool, &labels).iter().any(|r| r.id == "bg-5"));
        let quote = pool.iter().find(|r| r.id == "bg-5").unwrap();
        assert_eq!(quote.content, "sure jan", "the quoted post is not stored");

        let meta = load_current_label_meta(&labels_path, &pool).unwrap();
        assert_eq!(meta["bg-3"].claude_said, Some(Truth::Toxic));
        assert_eq!(meta["bg-3"].claude_category.as_deref(), Some("Hostility"));
        assert_eq!(meta["bg-3"].claude_confidence, Some(Confidence::Medium));
        assert_eq!(meta["bg-3"].kind, Some(PostKind::Reply));
        assert_eq!(meta["bg-5"].kind, Some(PostKind::Quote));
        assert_eq!(
            meta["bg-4"].provenance.as_deref(),
            Some("claude-filtered-high-confidence")
        );
        assert_eq!(
            meta["bg-1"].kind,
            Some(PostKind::Post),
            "every imported label records its kind"
        );

        // Requirement: a bad provenance is refused before anything is read.
        let bad = ImportOptions {
            all_holdout: false,
            provenance: Some("Bad Tag".into()),
        };
        assert!(import(&more, dir.path(), true, &bad).is_err());

        // Requirement: importing the same files again adds nothing, and a
        // borderline post cannot be silently relabelled by a re-import.
        let (_, again) = import(&csv_path, dir.path(), false, &ImportOptions::default()).unwrap();
        assert_eq!(
            (again.posts_added, again.labels_added, again.unchanged),
            (0, 0, 2)
        );
        let (_, again) = import(&more, dir.path(), false, &opts).unwrap();
        assert_eq!((again.labels_added, again.unchanged), (0, 3));
        let flip = dir.path().join("flip.csv");
        std::fs::write(&flip, "id,kind,text,label\nbg-5,quote,sure jan,toxic\n").unwrap();
        let err = format!("{:#}", import(&flip, dir.path(), true, &opts).unwrap_err());
        assert!(err.contains("bg-5") && err.contains("Borderline"), "{err}");
    }
}
