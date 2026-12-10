use std::path::Path;

use pob_oracle::fuzz::{FuzzOptions, run_fuzz};

fn root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn hundred_builds_match_headless_pob2() {
    let root = root();
    let options = FuzzOptions {
        count: 100,
        seed: 42,
        workers: 8,
        max_drift: 0.0001,
        ir_path: root.join("data/ir.rkyv"),
        pob_dir: root.join("vendor/PathOfBuilding-PoE2"),
    };
    let report = run_fuzz(&options).expect("differential fuzz run");
    for failure in &report.failures {
        eprintln!(
            "build {} (seed {}) drifted:\n{}",
            failure.index, failure.seed, failure.summary
        );
        for metric in &failure.failures {
            eprintln!(
                "  {} oracle={} rust={} drift={}",
                metric.metric, metric.oracle, metric.rust, metric.relative_drift
            );
        }
    }
    assert_eq!(
        report.failed_builds, 0,
        "{} of {} builds drifted by more than {}",
        report.failed_builds, report.total_builds, options.max_drift
    );
    assert_eq!(report.passed_builds, report.total_builds);
}
