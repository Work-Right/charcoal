//! Fuzz target: the hand-labelled CSV importer (CHAR-407).
//!
//! The file comes from a spreadsheet export, so it is untrusted input.
//! Invariant: for ANY bytes, `parse_csv` returns Ok or Err and never panics;
//! on Ok, ids are unique and non-empty, contents non-empty, reasons appear
//! only on toxic rows, and no Bluesky handle survives the PII scrub.
#![no_main]

use charcoal::cli::eval_classifiers::data::Truth;
use charcoal::cli::eval_classifiers::import::{parse_csv, scrub_pii};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(file) = parse_csv(data) {
        let mut ids = std::collections::HashSet::new();
        for r in &file.rows {
            assert!(!r.id.is_empty() && ids.insert(r.id.clone()));
            assert!(!r.content.is_empty());
            assert!(r.reasons.is_empty() || r.truth == Truth::Toxic);
            assert_eq!(scrub_pii(&r.content), r.content);
        }
    }
});
