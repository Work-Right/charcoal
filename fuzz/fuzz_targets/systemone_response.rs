//! Fuzz target: the System One response parser (CHAR-407).
//!
//! The body comes from a remote decision-model service (Parasail; later Jev
//! and Clef), so it is untrusted input. Invariant: for ANY byte string,
//! `parse_response` returns Ok or Err and never panics, hangs or overflows;
//! and when it returns Ok, every answer is either None or a probability in
//! [0, 1], with exactly one entry per question asked.
#![no_main]

use charcoal::cli::eval_classifiers::system_one::{parse_response, NoulQuestion};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // The client reads the body as text, so feed it what reqwest would.
    let body = String::from_utf8_lossy(data);
    let asked: Vec<NoulQuestion> = ["master", "mockery", "threat"]
        .iter()
        .map(|n| NoulQuestion {
            name: (*n).to_string(),
            instructions: "q".to_string(),
        })
        .collect();
    if let Ok(r) = parse_response(&body, "zentropi-ai/cope-b-s1", &asked) {
        assert_eq!(r.answers.len(), asked.len());
        for p in r.answers.values().flatten() {
            assert!((0.0..=1.0).contains(p));
        }
    }
});
