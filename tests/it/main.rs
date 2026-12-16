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
//! One test is NOT here on purpose: `tests/onnx_memory_release.rs` measures
//! this process's resident memory from /proc, so it needs a process of its
//! own. Other tests allocating in parallel would move the number it checks.
//!
//! Adding a test file: put it in `tests/it/` and add a `mod` line below.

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
