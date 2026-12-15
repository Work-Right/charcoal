//! `eval-classifiers import`: bring a hand-labelled CSV (CHAR-407) into the
//! eval's pool.jsonl and labels.jsonl in one step.
//!
//! The file comes from a spreadsheet, so it is untrusted input: parsing is
//! strict, every problem names its row, and nothing is written until the
//! whole file has been checked (property tests here, fuzz target
//! `fuzz/fuzz_targets/import_csv.rs`).
//!
//! Columns, by name (order free, header case ignored):
//! `id`, `text`, `label` required; `parent_text`, `reasons`, `note` optional.

use anyhow::{bail, Context, Result};
use regex_lite::Regex;
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::sync::LazyLock;

use super::content_hash;
use super::data::{Label, Truth};
use super::reasons::check_reason_keys;

/// One checked row, ready to write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportRow {
    pub id: String,
    /// The text a model sees: the reply envelope when there is a parent.
    pub content: String,
    pub truth: Truth,
    pub reasons: Vec<String>,
    pub note: Option<String>,
}

/// The checked file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedFile {
    pub rows: Vec<ImportRow>,
    /// Rows whose text, parent text or note the PII scrub changed.
    pub scrubbed_rows: usize,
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
    text: usize,
    label: usize,
    parent: Option<usize>,
    reasons: Option<usize>,
    note: Option<usize>,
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
            .with_context(|| format!("the header has no {n:?} column (need id, text, label)"))
    };
    Ok(Columns {
        id: need("id")?,
        text: need("text")?,
        label: need("label")?,
        parent: at.get("parent_text").copied(),
        reasons: at.get("reasons").copied(),
        note: at.get("note").copied(),
    })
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
        let truth = match cell(&rec, Some(cols.label)).to_ascii_lowercase().as_str() {
            "toxic" => Truth::Toxic,
            "clean" => Truth::Clean,
            other => bail!("row {n} ({id}): label {other:?} is not toxic or clean"),
        };
        let raw_text = cell(&rec, Some(cols.text));
        if raw_text.is_empty() {
            bail!("row {n} ({id}): text is empty");
        }
        let raw_parent = cell(&rec, cols.parent);
        let raw_note = cell(&rec, cols.note);
        let reasons: Vec<String> = cell(&rec, cols.reasons)
            .split(',')
            .map(|r| r.trim().to_ascii_lowercase())
            .filter(|r| !r.is_empty())
            .collect();
        if !reasons.is_empty() && truth == Truth::Clean {
            bail!("row {n} ({id}): reasons are for toxic rows only");
        }
        check_reason_keys(&reasons).with_context(|| format!("row {n} ({id})"))?;
        let text = scrub_pii(raw_text);
        let parent = scrub_pii(raw_parent);
        let note = scrub_pii(raw_note);
        if text != raw_text || parent != raw_parent || note != raw_note {
            scrubbed_rows += 1;
        }
        let content = if parent.is_empty() {
            text
        } else {
            crate::toxicity::format_parent_reply(&parent, &text)
        };
        rows.push(ImportRow {
            id,
            content,
            truth,
            reasons,
            note: (!note.is_empty()).then_some(note),
        });
    }
    if rows.is_empty() {
        bail!("the file has no posts");
    }
    Ok(ParsedFile {
        rows,
        scrubbed_rows,
    })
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
    /// Of the new labels, how many fall in the hash-chosen holdout.
    pub holdout_toxic: usize,
    pub holdout_clean: usize,
}

/// Plan the writes against what pool.jsonl and labels.jsonl already hold.
/// Pure. A row whose id is in the pool with DIFFERENT text, or is already
/// labelled with a different answer, is refused: an import never silently
/// rewrites a post or an answer.
pub fn plan(
    file: &ParsedFile,
    pool: &[super::data::FixtureRow],
    current: &HashMap<String, super::data::Answer>,
    current_reasons: &HashMap<String, Vec<String>>,
) -> Result<(Vec<ImportRow>, Vec<ImportRow>, ImportSummary)> {
    let in_pool: HashMap<&str, &str> = pool
        .iter()
        .map(|r| (r.id.as_str(), r.content.as_str()))
        .collect();
    let mut new_posts = Vec::new();
    let mut new_labels = Vec::new();
    let mut s = ImportSummary::default();
    for r in &file.rows {
        match r.truth {
            Truth::Toxic => s.toxic += 1,
            Truth::Clean => s.clean += 1,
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
        let mut have = current_reasons.get(&r.id).cloned().unwrap_or_default();
        have.sort();
        match current.get(&r.id) {
            Some(a) if a.truth == r.truth && want == have => s.unchanged += 1,
            Some(a) if a.truth != r.truth => bail!(
                "{}: already labelled {:?} in labels.jsonl; change it there if that answer is wrong",
                r.id,
                a.truth
            ),
            _ => {
                if super::labelling::in_holdout(&r.id) {
                    match r.truth {
                        Truth::Toxic => s.holdout_toxic += 1,
                        Truth::Clean => s.holdout_clean += 1,
                    }
                }
                new_labels.push(r.clone());
            }
        }
    }
    s.posts_added = new_posts.len();
    s.labels_added = new_labels.len();
    Ok((new_posts, new_labels, s))
}

/// Check the file, then append to pool.jsonl and labels.jsonl in `dir`.
/// With `dry_run`, nothing is written.
pub fn import(csv_path: &Path, dir: &Path, dry_run: bool) -> Result<(ParsedFile, ImportSummary)> {
    let bytes =
        std::fs::read(csv_path).with_context(|| format!("reading {}", csv_path.display()))?;
    let file = parse_csv(&bytes)?;
    let pool_path = dir.join("pool.jsonl");
    let labels_path = dir.join("labels.jsonl");
    let pool = super::data::load_pool(&pool_path)?;
    let current = super::data::load_current_labels(&labels_path, &pool)?.answers;
    let current_reasons = super::data::load_current_reasons(&labels_path, &pool)?;
    let (posts, labels, summary) = plan(&file, &pool, &current, &current_reasons)?;
    if dry_run {
        return Ok((file, summary));
    }
    // Pool first: a label is only valid against a post in the pool. If the
    // label write then fails, re-running the import adds just the labels.
    let mut out = std::fs::OpenOptions::new()
        .append(true)
        .open(&pool_path)
        .with_context(|| format!("opening {}", pool_path.display()))?;
    for r in &posts {
        let line = serde_json::json!({
            "id": r.id,
            "label": match r.truth { Truth::Toxic => "toxic", Truth::Clean => "clean" },
            "category": "hand-labelled",
            "content": r.content,
            "note": r.note,
        });
        writeln!(out, "{line}")?;
    }
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&labels_path)
        .with_context(|| format!("opening {}", labels_path.display()))?;
    for r in &labels {
        let label = Label {
            id: r.id.clone(),
            label: r.truth,
            // Chosen by the id's hash, never by any model's answer: about a
            // third land in the scored holdout. Never seed.
            source: super::labelling::source_for(&r.id),
            note: r.note.clone(),
            content_hash: content_hash(&r.content),
            reasons: r.reasons.clone(),
        };
        writeln!(out, "{}", serde_json::to_string(&label)?)?;
    }
    Ok((file, summary))
}

#[cfg(test)]
mod props {
    use super::*;
    use crate::cli::eval_classifiers::reasons::REASON_KEYS;
    use proptest::prelude::*;
    use std::collections::HashSet;

    /// Text that contains none of the scrub's trigger characters.
    fn plain() -> impl Strategy<Value = String> {
        "[a-zA-Z0-9 ,.!?'\"\n]{1,60}".prop_filter("not blank", |s| !s.trim().is_empty())
    }

    #[derive(Debug, Clone)]
    struct Gen {
        id: String,
        parent: String,
        text: String,
        toxic: bool,
        reasons: Vec<&'static str>,
        note: String,
    }

    fn gen_row() -> impl Strategy<Value = Gen> {
        (
            "[a-z]{2}-[0-9]{1,5}",
            prop_oneof![Just(String::new()), plain()],
            plain(),
            any::<bool>(),
            prop::sample::subsequence(REASON_KEYS.to_vec(), 0..=3),
            prop_oneof![Just(String::new()), plain()],
        )
            .prop_map(|(id, parent, text, toxic, reasons, note)| Gen {
                id,
                parent,
                text,
                toxic,
                reasons: if toxic { reasons } else { vec![] },
                note,
            })
    }

    fn to_csv(rows: &[Gen]) -> Vec<u8> {
        let mut w = csv::Writer::from_writer(Vec::new());
        w.write_record(["id", "parent_text", "text", "label", "reasons", "note"])
            .unwrap();
        for r in rows {
            w.write_record([
                r.id.as_str(),
                r.parent.as_str(),
                r.text.as_str(),
                if r.toxic { "toxic" } else { "clean" },
                &r.reasons.join(", "),
                r.note.as_str(),
            ])
            .unwrap();
        }
        w.into_inner().unwrap()
    }

    fn unique(rows: Vec<Gen>) -> Vec<Gen> {
        let mut seen = HashSet::new();
        rows.into_iter()
            .filter(|r| seen.insert(r.id.clone()))
            .collect()
    }

    proptest! {
        // Invariant: a well-formed file round-trips: every row comes back
        // with its id, answer, reasons and note, and its content is the
        // (trimmed) text, wrapped in the reply envelope exactly when it has
        // a parent. Text without PII is never changed by the scrub.
        #[test]
        fn a_good_file_round_trips(rows in prop::collection::vec(gen_row(), 1..25)) {
            let rows = unique(rows);
            let parsed = parse_csv(&to_csv(&rows)).unwrap();
            prop_assert_eq!(parsed.scrubbed_rows, 0);
            prop_assert_eq!(parsed.rows.len(), rows.len());
            for (g, r) in rows.iter().zip(&parsed.rows) {
                prop_assert_eq!(&r.id, &g.id);
                prop_assert_eq!(r.truth == Truth::Toxic, g.toxic);
                prop_assert_eq!(&r.reasons, &g.reasons.iter().map(|s| s.to_string()).collect::<Vec<_>>());
                let note = g.note.trim();
                prop_assert_eq!(r.note.as_deref(), (!note.is_empty()).then_some(note));
                let want = if g.parent.trim().is_empty() {
                    g.text.trim().to_string()
                } else {
                    crate::toxicity::format_parent_reply(g.parent.trim(), g.text.trim())
                };
                prop_assert_eq!(&r.content, &want);
            }
        }

        // Invariant: column order does not matter (columns are found by name).
        #[test]
        fn column_order_is_free(rows in prop::collection::vec(gen_row(), 1..10)) {
            let rows = unique(rows);
            let mut w = csv::Writer::from_writer(Vec::new());
            w.write_record(["NOTE", "label", "Text", "reasons", "parent_text", "\u{feff}id"]).unwrap();
            for r in &rows {
                w.write_record([
                    r.note.as_str(), if r.toxic { "Toxic" } else { "CLEAN" }, r.text.as_str(),
                    &r.reasons.join(","), r.parent.as_str(), r.id.as_str(),
                ]).unwrap();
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

        // Invariant: a bad label, reasons on a clean row, or an unknown
        // reason is refused, naming the row and its id.
        #[test]
        fn bad_rows_are_refused_by_row(
            rows in prop::collection::vec(gen_row(), 1..10),
            pick in any::<prop::sample::Index>(),
            kind in 0u8..3,
        ) {
            let mut rows = unique(rows);
            let i = pick.index(rows.len());
            let mut bytes;
            match kind {
                0 => {
                    let mut w = csv::Writer::from_writer(Vec::new());
                    w.write_record(["id", "text", "label"]).unwrap();
                    for (j, r) in rows.iter().enumerate() {
                        let l = if j == i { "maybe" } else if r.toxic { "toxic" } else { "clean" };
                        w.write_record([r.id.as_str(), r.text.as_str(), l]).unwrap();
                    }
                    bytes = w.into_inner().unwrap();
                }
                1 => { rows[i].toxic = false; rows[i].reasons = vec!["threat"]; bytes = to_csv(&rows); }
                _ => { rows[i].toxic = true; rows[i].reasons = vec!["rudeness"]; bytes = to_csv(&rows); }
            }
            let err = format!("{:#}", parse_csv(&bytes).unwrap_err());
            prop_assert!(err.contains(&format!("row {}", i + 1)), "{}", err);
            prop_assert!(err.contains(&rows[i].id), "{}", err);
            bytes.clear();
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
        // identical re-imports as unchanged, and refuses changed text or a
        // changed answer for an existing id.
        #[test]
        fn plan_is_idempotent_and_never_rewrites(rows in prop::collection::vec(gen_row(), 1..15), flip in any::<prop::sample::Index>()) {
            let rows = unique(rows);
            let file = parse_csv(&to_csv(&rows)).unwrap();
            let (posts, labels, s) = plan(&file, &[], &HashMap::new(), &HashMap::new()).unwrap();
            prop_assert_eq!((posts.len(), labels.len(), s.unchanged), (rows.len(), rows.len(), 0));
            prop_assert_eq!(s.toxic + s.clean, rows.len());
            let held = |t: Truth| file.rows.iter()
                .filter(|r| r.truth == t && crate::cli::eval_classifiers::labelling::in_holdout(&r.id)).count();
            prop_assert_eq!((s.holdout_toxic, s.holdout_clean), (held(Truth::Toxic), held(Truth::Clean)));

            // Simulate the import having happened.
            let pool: Vec<super::super::data::FixtureRow> = file.rows.iter().map(|r| serde_json::from_value(
                serde_json::json!({"id": r.id, "content": r.content})).unwrap()).collect();
            let current: HashMap<String, super::super::data::Answer> = file.rows.iter().map(|r| (r.id.clone(),
                super::super::data::Answer { truth: r.truth, source: super::super::data::Source::Holdout })).collect();
            let reasons: HashMap<String, Vec<String>> = file.rows.iter().filter(|r| !r.reasons.is_empty())
                .map(|r| (r.id.clone(), r.reasons.clone())).collect();
            let (posts, labels, s) = plan(&file, &pool, &current, &reasons).unwrap();
            prop_assert_eq!((posts.len(), labels.len(), s.unchanged), (0, 0, rows.len()));

            let i = flip.index(rows.len());
            let mut changed = file.clone();
            changed.rows[i].content.push_str(" edited");
            prop_assert!(plan(&changed, &pool, &current, &reasons).is_err());
            // Same answer with different reasons: a new label row, not an error.
            if file.rows[i].truth == Truth::Toxic {
                let mut reasoned = file.clone();
                reasoned.rows[i].reasons = if file.rows[i].reasons == ["threat"] {
                    vec!["mockery".into()]
                } else {
                    vec!["threat".into()]
                };
                let (p, l, _) = plan(&reasoned, &pool, &current, &reasons).unwrap();
                prop_assert_eq!((p.len(), l.len()), (0, 1));
            }
            let mut relabelled = file.clone();
            relabelled.rows[i].truth = match relabelled.rows[i].truth { Truth::Toxic => Truth::Clean, Truth::Clean => Truth::Toxic };
            relabelled.rows[i].reasons.clear();
            prop_assert!(plan(&relabelled, &pool, &current, &reasons).is_err());
        }
    }

    /// Requirement: the scrub count covers PII in ANY of text, parent and
    /// note, and counts a row once however many fields changed.
    #[test]
    fn scrub_count_covers_every_field() {
        let f = |row: &str| {
            parse_csv(format!("id,parent_text,text,label,note\n{row}\n").as_bytes())
                .unwrap()
                .scrubbed_rows
        };
        assert_eq!(f("a,hi @x.bsky.social,ok,clean,"), 1);
        assert_eq!(f("a,,ok,clean,did:plc:abc"), 1);
        assert_eq!(f("a,,@x.bsky.social,clean,"), 1);
        assert_eq!(f("a,@x.bsky.social,@y.bsky.social,clean,did:plc:z"), 1);
        assert_eq!(f("a,hi,ok,clean,fine"), 0);
    }

    /// Requirement: an empty file, or one missing a required column, is
    /// refused before anything else.
    #[test]
    fn a_missing_column_or_empty_file_is_refused() {
        assert!(parse_csv(b"id,text\na,b\n").is_err());
        assert!(parse_csv(b"id,text,label\n").is_err());
        assert!(parse_csv(b"id,id,text,label\na,a,b,toxic\n").is_err());
    }
}

/// End to end through real files. Each assertion states its requirement.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn import_appends_posts_and_labels_that_the_eval_then_reads() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("pool.jsonl"),
            "{\"id\":\"old\",\"content\":\"old post\"}\n",
        )
        .unwrap();
        let csv_path = dir.path().join("in.csv");
        std::fs::write(
            &csv_path,
            "id,parent_text,text,label,reasons,note\n\
             bg-1,,\"you absolute clown, @someone.bsky.social\",toxic,\"mockery, personal_attack\",\n\
             bg-2,Is this fair?,Seems fine to me,clean,,\n",
        )
        .unwrap();

        // Requirement: a dry run checks and counts but writes nothing.
        let before = std::fs::read_to_string(dir.path().join("pool.jsonl")).unwrap();
        let (_, s) = import(&csv_path, dir.path(), true).unwrap();
        assert_eq!((s.posts_added, s.labels_added), (2, 2));
        assert_eq!(
            std::fs::read_to_string(dir.path().join("pool.jsonl")).unwrap(),
            before
        );
        assert!(!dir.path().join("labels.jsonl").exists());

        let (file, s) = import(&csv_path, dir.path(), false).unwrap();
        // Requirement: the PII backstop ran and was counted.
        assert_eq!(file.scrubbed_rows, 1);
        assert_eq!((s.toxic, s.clean), (1, 1));

        // Requirement: the eval's own loaders accept what was written, with
        // the scrubbed text, the reply envelope, current labels and reasons.
        let pool =
            crate::cli::eval_classifiers::data::load_pool(&dir.path().join("pool.jsonl")).unwrap();
        let by_id: HashMap<_, _> = pool
            .iter()
            .map(|r| (r.id.as_str(), r.content.as_str()))
            .collect();
        assert_eq!(by_id["bg-1"], "you absolute clown, <user>");
        assert_eq!(
            by_id["bg-2"],
            "[Parent post]: Is this fair?\n\n[Reply]: Seems fine to me"
        );
        let labels = crate::cli::eval_classifiers::data::load_current_labels(
            &dir.path().join("labels.jsonl"),
            &pool,
        )
        .unwrap();
        assert_eq!(labels.answers.len(), 2);
        assert!(labels
            .answers
            .values()
            .all(|a| a.source != crate::cli::eval_classifiers::data::Source::Seed));
        let reasons = crate::cli::eval_classifiers::data::load_current_reasons(
            &dir.path().join("labels.jsonl"),
            &pool,
        )
        .unwrap();
        assert_eq!(reasons["bg-1"], vec!["mockery", "personal_attack"]);

        // Requirement: importing the same file again adds nothing.
        let (_, again) = import(&csv_path, dir.path(), false).unwrap();
        assert_eq!(
            (again.posts_added, again.labels_added, again.unchanged),
            (0, 0, 2)
        );
    }
}
