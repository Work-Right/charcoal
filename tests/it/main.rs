//! Charcoal's integration tests, compiled as ONE test binary.
//!
//! Cargo turns every top-level file in `tests/` into its own executable, and
//! each one statically links the whole `charcoal` crate plus every dependency.
//! With 66 files that meant 66 near-identical multi-hundred-MB binaries, which
//! grew `target/` past 180 GB and made every test build pay 66 link steps.
//! Each former file now lives here as a module, so there is one link.
//!
//! Run one area with a name filter, which matches the module path:
//!   cargo test --features web --test it unit_scoring::
//!
//! Feature-gated modules keep their own `#![cfg(feature = "...")]` at the top
//! of the module file, so they compile to nothing without that feature, as
//! they did when they were separate binaries.
//!
//! Two binaries stay separate on purpose, because each needs a process to
//! itself:
//! - `tests/onnx_memory_release.rs` measures this process's resident memory
//!   from /proc. Other tests allocating in parallel would move the number.
//! - `tests/process_env.rs` holds every test that writes environment
//!   variables. Here a write would leak into every module, and on Linux a
//!   `setenv` racing C code's `getenv` can crash the run.
//!
//! Adding a test file: put it in `tests/it/` and add a `mod` line below.
//! The `layout` module at the bottom fails if you forget either rule.

mod cli_eval_classifiers;
mod composition;
mod db_postgres;
mod golden_build_profile;
mod regression_language_gate;
mod regression_onnx_batch_stride;
mod regression_stage1_reply_gate;
mod unit_access;
mod unit_actions_crypto;
mod unit_actions_db;
mod unit_actions_pds;
mod unit_actions_runner;
mod unit_actions_session;
mod unit_admin;
mod unit_audit_log;
mod unit_behavioral;
mod unit_bluesky_client;
mod unit_cache_stats;
mod unit_cached_classifier;
mod unit_cached_scoring;
mod unit_classifier;
mod unit_classify_compare;
mod unit_classify_gate;
mod unit_clean_pass_isolation;
mod unit_constellation;
mod unit_context;
mod unit_cost_meter;
mod unit_cpu_sample;
mod unit_direct_pairs;
mod unit_discovery;
mod unit_ensemble;
mod unit_feed_cache;
mod unit_feed_page_cap;
mod unit_labels;
mod unit_language;
mod unit_likes;
mod unit_nli;
mod unit_oauth;
mod unit_post_sanitize;
mod unit_profile;
mod unit_progress_output;
mod unit_refresh_candidates;
mod unit_relationships;
mod unit_replies;
mod unit_sampling;
mod unit_sampling_personas;
mod unit_scan_cost_record;
mod unit_scan_costs;
mod unit_scan_kind;
mod unit_scan_phases;
mod unit_scan_skips;
mod unit_score_export;
mod unit_scoring;
mod unit_staleness;
mod unit_topics;
mod unit_toxicity_token_limit;
mod unit_typeahead;
mod web_access_admin;
mod web_access_gate;
mod web_actions;
mod web_admin_costs;
mod web_admin_scan_visibility;
mod web_labels;
mod web_oauth;
mod web_scan_queue;

/// Guards on the single-binary layout itself.
mod layout {
    use std::path::Path;

    fn it_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/it")
    }

    /// Requirement: every `.rs` file in tests/it/ is compiled and run.
    ///
    /// Cargo only builds the modules main.rs declares. A file without its
    /// `mod` line is silently skipped: not compiled, not linted, not run, and
    /// a name filter for it matches zero tests and still passes. Before the
    /// consolidation every tests/*.rs file was picked up automatically, so
    /// this check is what keeps that guarantee.
    #[test]
    fn every_file_in_tests_it_has_a_mod_line() {
        let main = include_str!("main.rs");
        let mut missing = Vec::new();
        for entry in std::fs::read_dir(it_dir()).expect("read tests/it") {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            if stem == "main" {
                continue;
            }
            let declared = main.lines().any(|l| l.trim() == format!("mod {stem};"));
            if !declared {
                missing.push(stem.to_string());
            }
        }
        assert!(
            missing.is_empty(),
            "tests/it files with no `mod` line in tests/it/main.rs (they never run): {missing:?}"
        );
    }

    /// Requirement: no test in this binary writes process environment
    /// variables. All modules share one process here, so a write would leak
    /// into every other module, and on Linux a `setenv` racing C code's
    /// `getenv` can crash the run. Such tests go in tests/process_env.rs.
    #[test]
    fn no_module_writes_environment_variables() {
        // Built from pieces so this file does not match its own search.
        let writers = [concat!("set", "_var("), concat!("remove", "_var(")];
        let mut offenders = Vec::new();
        for entry in std::fs::read_dir(it_dir()).expect("read tests/it") {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("read test file");
            for (n, line) in text.lines().enumerate() {
                let code = line.split("//").next().unwrap_or_default();
                if writers.iter().any(|w| code.contains(w)) {
                    offenders.push(format!("{}:{}", path.display(), n + 1));
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "env writes in tests/it (move them to tests/process_env.rs): {offenders:?}"
        );
    }
}
