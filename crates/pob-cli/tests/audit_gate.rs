//! Gate 5 integration tests: zero-drift PoB2 export, blind historical sanity,
//! adversarial perturbations, and `pob-cli export-pob` binary verification.

use std::path::{Path, PathBuf};
use std::process::Command;

use pob_cli::audit::{AuditOptions, run_audit};
use pob_oracle::{decode_share_code, parse_pob2_xml};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn gate5_audit_suite_passes() {
    let root = workspace_root();
    let options = AuditOptions {
        ir_path: root.join("data/ir.rkyv"),
        pob_dir: root.join("vendor/PathOfBuilding-PoE2"),
        seed: 42,
        threads: 4,
        workers: 4,
        top_k: 10,
        max_drift: 0.0001,
        shadow_overlay: false,
    };

    let report = run_audit(&options).expect("Gate 5 audit completes cleanly");
    assert!(
        report.all_passed,
        "Gate 5 audit failed: exports={:?}, blind_sanity={:?}, adversarial={:?}",
        report
            .zero_drift_export
            .builds
            .iter()
            .filter(|b| !b.passed)
            .collect::<Vec<_>>(),
        report.blind_historical_sanity.diagnostics,
        report.adversarial_perturbations.passed
    );

    // (A) Zero-drift export across top-10 builds.
    let z = &report.zero_drift_export;
    assert!(z.passed);
    assert_eq!(z.evaluated_builds, 10);
    assert_eq!(z.passed_builds, 10);
    assert!(
        z.max_drift_overall < 0.0001,
        "expected max_drift_overall < 0.0001, got {}",
        z.max_drift_overall
    );
    assert_eq!(z.builds.len(), 10);
    for b in &z.builds {
        assert!(
            b.passed,
            "build {} failed zero-drift export: {:?}",
            b.build_id, b.drifted_metrics
        );
        assert!(b.all_legal, "build {} failed legality", b.build_id);
        assert!(
            b.config_clean,
            "build {} had unearned config entries",
            b.build_id
        );
        assert!(
            b.share_code_len > 0,
            "build {} had empty share code",
            b.build_id
        );
        assert!(
            b.max_drift < 0.0001,
            "build {} drift {} >= 0.0001",
            b.build_id,
            b.max_drift
        );
    }

    // (B) Blind historical sanity on PoE 2 0_5 + cadence/OOM/glass-cannon traps.
    let blind = &report.blind_historical_sanity;
    assert!(
        blind.passed,
        "blind sanity diagnostics: {:?}",
        blind.diagnostics
    );
    assert!(blind.feasible_winners > 0);
    assert!(blind.distinct_skills >= 2);
    assert!(blind.traps_tested >= 3);
    assert_eq!(blind.traps_outranked, blind.traps_tested);

    // (C) Adversarial perturbation degradation curves for top-10 builds.
    let adv = &report.adversarial_perturbations;
    assert!(adv.passed);
    assert_eq!(adv.builds.len(), 10);
    for curve in &adv.builds {
        assert!(curve.base_dps.is_finite() && curve.base_dps > 0.0);
        assert!(
            curve.combined_worst_case.dps.is_finite()
                && curve.combined_worst_case.dps > 0.0
                && curve.combined_worst_case.dps < curve.base_dps,
            "build {} perturbation curve invalid: base={}, combined={}",
            curve.build_id,
            curve.base_dps,
            curve.combined_worst_case.dps
        );
        assert!(
            curve.worst_case_retention_pct > 0.0 && curve.worst_case_retention_pct < 100.0,
            "unexpected retention {} for {}",
            curve.worst_case_retention_pct,
            curve.build_id
        );
        assert!((1..=10).contains(&curve.base_rank));
        assert!((1..=10).contains(&curve.robust_rank));
    }
}

#[test]
fn gate5_export_pob_cli_produces_valid_share_code() {
    let root = workspace_root();
    let bin = env!("CARGO_BIN_EXE_pob-cli");
    let output = Command::new(bin)
        .current_dir(&root)
        .args([
            "export-pob",
            "--ir",
            "data/ir.rkyv",
            "--seed",
            "42",
            "--threads",
            "4",
            "--stage",
            "late",
            "--rank",
            "1",
            "--raw",
        ])
        .output()
        .expect("run pob-cli export-pob");

    assert!(
        output.status.success(),
        "export-pob exited with {:?}: stderr={}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );

    let share_code = String::from_utf8(output.stdout)
        .expect("utf8 share code")
        .trim()
        .to_string();
    assert!(!share_code.is_empty(), "share code must not be empty");

    let xml = decode_share_code(&share_code).expect("share code decodes to XML");
    let spec = parse_pob2_xml(&xml).expect("decoded XML parses cleanly as BuildSpec");
    assert!(!spec.items.is_empty(), "exported build must contain items");
    assert!(
        spec.skill_groups.len() > 1
            && spec.skill_groups[0].include_in_full_dps
            && spec.skill_groups[1..]
                .iter()
                .all(|g| !g.include_in_full_dps),
        "late export must include its auxiliary skill groups outside Full DPS"
    );
    assert_ne!(
        spec.ascend_class_id, 0,
        "late export must have an Ascendancy"
    );
    assert!(
        spec.config.iter().all(|c| matches!(
            c.name.as_str(),
            "enemyLevel"
                | "enemyIsBoss"
                | "enemyDistance"
                | "usePowerCharges"
                | "overridePowerCharges"
                | "useFrenzyCharges"
                | "overrideFrenzyCharges"
                | "useEnduranceCharges"
                | "overrideEnduranceCharges"
                | "windDancerStacks"
        )),
        "exported config contains unexpected settings: {:?}",
        spec.config
    );
}
