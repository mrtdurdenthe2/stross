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

    // (A) Zero-drift export across the raw Top-10 plus one winner per main
    // skill family.
    let z = &report.zero_drift_export;
    assert!(z.passed);
    assert!(z.evaluated_builds >= 10);
    assert_eq!(z.passed_builds, z.evaluated_builds);
    assert!(
        z.max_drift_overall < 0.0001,
        "expected max_drift_overall < 0.0001, got {}",
        z.max_drift_overall
    );
    assert_eq!(z.builds.len(), z.evaluated_builds);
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
    assert_eq!(adv.builds.len(), z.evaluated_builds);
    for curve in &adv.builds {
        assert!(curve.base_dps.is_finite() && curve.base_dps > 0.0);
        assert!(
            curve.combined_worst_case.dps.is_finite()
                && curve.combined_worst_case.dps > 0.0
                // Equality is legitimate only for flask-charge-limited builds
                // (Concoctions bank charges through boss downtime);
                // time-limited builds must strictly degrade, and no build
                // may gain DPS from perturbations.
                && curve.combined_worst_case.dps <= curve.base_dps
                && (curve.flask_charge_limited
                    || curve.combined_worst_case.dps < curve.base_dps),
            "build {} perturbation curve invalid: base={}, combined={}",
            curve.build_id,
            curve.base_dps,
            curve.combined_worst_case.dps
        );
        assert!(
            curve.worst_case_retention_pct > 0.0
                && curve.worst_case_retention_pct <= 100.0
                && (curve.flask_charge_limited || curve.worst_case_retention_pct < 100.0),
            "unexpected retention {} for {}",
            curve.worst_case_retention_pct,
            curve.build_id
        );
        let max_rank = z.evaluated_builds;
        assert!((1..=max_rank).contains(&curve.base_rank));
        assert!((1..=max_rank).contains(&curve.robust_rank));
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

#[test]
fn gate5_combat_frenzy_not_exported_with_elemental_focus() {
    use pob_calc::HighwayAttributePool;
    use pob_calc::input::{ActiveSkillInput, CalcBuildInput, SupportGemInput};
    use pob_cli::export::export_candidate_to_pob;
    use pob_ir::DisconnectedAllocations;
    use pob_ir::loader::deserialize_ir;
    use pob_opt::types::{
        CandidateBuild, DefenseAxis, NicheKey, OffenseAxis, ProgressionStage, SuffixPoolTax,
    };
    use pob_sim::EarnedSources;

    let root = workspace_root();
    let ir = deserialize_ir(&root.join("data/ir.rkyv")).expect("compiled IR");

    let make_candidate = |with_elemental_focus: bool| -> CandidateBuild {
        let mut calc_input = CalcBuildInput::new(95, 2);
        calc_input.ascendancy_id = 2;
        calc_input.earned_conditions.use_frenzy_charges = true;
        let mut main = ActiveSkillInput::new("ShatteringConcoctionPlayer", 20);
        main.quality = 20;
        if with_elemental_focus {
            main.supports
                .push(SupportGemInput::new("SupportElementalFocusPlayer", 1));
        }
        calc_input.main_skill = main;
        let mut frenzy = ActiveSkillInput::new("CombatFrenzyPlayer", 20);
        frenzy.quality = 20;
        calc_input.auxiliary_skills = vec![frenzy];
        CandidateBuild {
            id: "gate5-concoction".to_string(),
            stage: ProgressionStage::Late,
            niche: NicheKey {
                main_skill: "ShatteringConcoctionPlayer".to_string(),
                class_id: 2,
                ascendancy_id: 2,
                offense: OffenseAxis::HitCrit,
                defense: DefenseAxis::EvasionEs,
            },
            class_id: 2,
            ascendancy_id: 2,
            level: 95,
            main_skill_id: "ShatteringConcoctionPlayer".to_string(),
            main_skill_name: "Shattering Concoction".to_string(),
            support_names: Vec::new(),
            shared_nodes: Vec::new(),
            weapon_set1_nodes: Vec::new(),
            weapon_set2_nodes: Vec::new(),
            ascendancy_nodes: Vec::new(),
            auxiliary_skill_names: vec!["CombatFrenzyPlayer".to_string()],
            disconnected: DisconnectedAllocations::default(),
            highway_pool: HighwayAttributePool::default(),
            jewel_radii: Vec::new(),
            affix_picks: Vec::new(),
            unique_names: Vec::new(),
            weapon_base: "Unarmed".to_string(),
            suffix_tax: SuffixPoolTax::default(),
            earned_sources: EarnedSources::default(),
            calc_input,
        }
    };

    let blocked = export_candidate_to_pob(&ir, &make_candidate(true), None)
        .expect("export blocked concoction");
    assert!(
        !blocked
            .spec
            .config
            .iter()
            .any(|c| c.name == "useFrenzyCharges"),
        "Elemental Focus build must export zero Combat Frenzy charges: {:?}",
        blocked.spec.config
    );
    assert!(!blocked.calc_input.earned_conditions.use_frenzy_charges);

    let allowed = export_candidate_to_pob(&ir, &make_candidate(false), None)
        .expect("export unfocused concoction");
    assert!(
        allowed
            .spec
            .config
            .iter()
            .any(|c| c.name == "useFrenzyCharges" && c.boolean == Some(true)),
        "Cold Concoction without Elemental Focus should export earned Frenzy Charges: {:?}",
        allowed.spec.config
    );
}
