//! Phase 5 Verification & Adversarial Audit Suite (`pob-cli audit`).
//!
//! Runs all three automated validation suites on the optimizer's winners:
//! (A) Zero-Drift Export Check (`zero_drift_export`) against live Headless PoB2
//! (B) Blind Historical Sanity Test (`blind_historical_sanity`) on PoE 2 `0_5`
//! (C) Adversarial Perturbation Audit (`adversarial_perturbations`)

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use pob_calc::mod_db::ScratchEval;
use pob_calc::pipeline::{CalcEngine, CalcOutput};
use pob_ir::{GameIr, deserialize_ir};
use pob_opt::{
    CandidateBuild, EvaluatedCandidate, OptimizerConfig, ProgressionStage, StageBudget,
    optimize_shadow_builds, score_from_calc_and_sim,
};
use pob_oracle::{OracleOutput, OraclePool, decode_share_code, parse_pob2_xml};
use pob_sim::{
    ClearProxyScorer, CombatResource, DowntimeWindow, ShadowOverlayConfig, SimBuildProfile,
    SimConfig, SkillActionSpec, simulate_boss,
};
use serde::{Deserialize, Serialize};

use crate::export::{detect_earned_producers, export_candidate_to_pob};

/// Allowed `<Config>` keys in exported PoB2 XML (baseline enemy config only).
const ALLOWED_CONFIG_KEYS: &[&str] = &["enemyLevel", "enemyIsBoss"];

type OracleGetter = fn(&OracleOutput) -> f64;
type RustGetter = fn(&CalcOutput) -> f64;

const AUDIT_METRICS: &[(&str, OracleGetter, RustGetter)] = &[
    ("life", |o| o.life, |r| r.life),
    ("mana", |o| o.mana, |r| r.mana),
    ("energy_shield", |o| o.energy_shield, |r| r.energy_shield),
    ("spirit", |o| o.spirit, |r| r.spirit),
    (
        "spirit_unreserved",
        |o| o.spirit_unreserved,
        |r| r.spirit_unreserved,
    ),
    ("str", |o| o.str, |r| r.str),
    ("dex", |o| o.dex, |r| r.dex),
    ("int", |o| o.int, |r| r.int),
    ("armour", |o| o.armour, |r| r.armour),
    ("evasion", |o| o.evasion, |r| r.evasion),
    ("block_chance", |o| o.block_chance, |r| r.block_chance),
    ("deflect_chance", |o| o.deflect_chance, |r| r.deflect_chance),
    (
        "deflection_rating",
        |o| o.deflection_rating,
        |r| r.deflection_rating,
    ),
    ("fire_res", |o| o.fire_res, |r| r.fire_res),
    ("cold_res", |o| o.cold_res, |r| r.cold_res),
    ("lightning_res", |o| o.lightning_res, |r| r.lightning_res),
    ("chaos_res", |o| o.chaos_res, |r| r.chaos_res),
    ("total_ehp", |o| o.total_ehp, |r| r.total_ehp),
    ("phys_max_hit", |o| o.phys_max_hit, |r| r.phys_max_hit),
    ("fire_max_hit", |o| o.fire_max_hit, |r| r.fire_max_hit),
    ("cold_max_hit", |o| o.cold_max_hit, |r| r.cold_max_hit),
    (
        "lightning_max_hit",
        |o| o.lightning_max_hit,
        |r| r.lightning_max_hit,
    ),
    ("chaos_max_hit", |o| o.chaos_max_hit, |r| r.chaos_max_hit),
    ("hit_chance", |o| o.hit_chance, |r| r.hit_chance),
    ("crit_chance", |o| o.crit_chance, |r| r.crit_chance),
    (
        "crit_multiplier",
        |o| o.crit_multiplier,
        |r| r.crit_multiplier,
    ),
    ("speed", |o| o.speed, |r| r.speed),
    ("average_damage", |o| o.average_damage, |r| r.average_damage),
    ("total_dps", |o| o.total_dps, |r| r.total_dps),
    ("combined_dps", |o| o.combined_dps, |r| r.combined_dps),
    ("full_dps", |o| o.full_dps, |r| r.full_dps),
    ("poison_dps", |o| o.poison_dps, |r| r.poison_dps),
    ("bleed_dps", |o| o.bleed_dps, |r| r.bleed_dps),
    ("impale_dps", |o| o.impale_dps, |r| r.impale_dps),
    ("ignite_dps", |o| o.ignite_dps, |r| r.ignite_dps),
    ("mana_cost", |o| o.mana_cost, |r| r.mana_cost),
    ("mana_regen", |o| o.mana_regen, |r| r.mana_regen),
];

/// Options controlling the Gate 5 audit run.
#[derive(Debug, Clone)]
pub struct AuditOptions {
    pub ir_path: PathBuf,
    pub pob_dir: PathBuf,
    pub seed: u64,
    pub threads: usize,
    pub workers: usize,
    pub top_k: usize,
    pub max_drift: f64,
    pub shadow_overlay: bool,
}

impl Default for AuditOptions {
    fn default() -> Self {
        Self {
            ir_path: PathBuf::from("data/ir.rkyv"),
            pob_dir: PathBuf::from("vendor/PathOfBuilding-PoE2"),
            seed: 42,
            threads: 4,
            workers: 4,
            top_k: 10,
            max_drift: 0.0001,
            shadow_overlay: false,
        }
    }
}

/// Drift detail for a single metric that exceeded `max_drift`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricDriftDetail {
    pub metric: String,
    pub oracle: f64,
    pub rust: f64,
    pub relative_drift: f64,
}

/// Per-build result from Suite (A): Zero-Drift Export Check.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildExportAudit {
    pub rank: usize,
    pub build_id: String,
    pub stage: ProgressionStage,
    pub effective_dps: f64,
    pub pob_sheet_dps: f64,
    pub smooth_ehp: f64,
    pub weapon: Option<String>,
    pub offhand: Option<String>,
    pub max_drift: f64,
    pub worst_metric: String,
    pub all_legal: bool,
    pub round_trip_ok: bool,
    pub config_clean: bool,
    pub share_code_len: usize,
    pub passed: bool,
    pub violations: Vec<String>,
    pub drifted_metrics: Vec<MetricDriftDetail>,
}

/// Aggregate result for Suite (A): Zero-Drift Export Check.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZeroDriftExportReport {
    pub evaluated_builds: usize,
    pub passed_builds: usize,
    pub max_drift_overall: f64,
    pub max_allowed_drift: f64,
    pub passed: bool,
    pub builds: Vec<BuildExportAudit>,
}

/// Result of evaluating one adversarial trap candidate against legitimate winners.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrapCheckResult {
    pub name: String,
    pub description: String,
    pub trap_sheet_dps: f64,
    pub trap_effective_dps: f64,
    pub trap_scalar_score: f64,
    pub trap_feasible: bool,
    pub top_winner_scalar_score: f64,
    pub outranked_by_winner: bool,
    pub violations: Vec<String>,
}

/// Result for Suite (B): Blind Historical Sanity Test on PoE 2 `0_5`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlindSanityReport {
    pub passed: bool,
    pub feasible_winners: usize,
    pub distinct_skills: usize,
    pub top_winner_id: String,
    pub top_winner_dps: f64,
    pub top_winner_ehp: f64,
    pub top_winner_scalar_score: f64,
    pub traps_tested: usize,
    pub traps_outranked: usize,
    pub traps: Vec<TrapCheckResult>,
    pub diagnostics: Vec<String>,
}

/// Single perturbation scenario score for a build.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioScore {
    pub scenario: String,
    pub dps: f64,
    pub retention_pct: f64,
}

/// Full perturbation degradation curve for one build.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildPerturbationCurve {
    pub build_id: String,
    pub stage: ProgressionStage,
    pub base_rank: usize,
    pub robust_rank: usize,
    pub base_dps: f64,
    pub strict_single_hit: ScenarioScore,
    pub half_shade_darkness_uptime: ScenarioScore,
    pub disabled_immobilise: ScenarioScore,
    pub kiting_downtime: ScenarioScore,
    pub combined_worst_case: ScenarioScore,
    pub worst_case_retention_pct: f64,
    /// True when the build's damage is gated by flask charges (Concoctions):
    /// charges bank through boss downtime, so 100% retention under the
    /// downtime sweep is legitimate. Time-limited builds must strictly
    /// degrade under the combined scenario.
    #[serde(default)]
    pub flask_charge_limited: bool,
}

/// Aggregate result for Suite (C): Adversarial Perturbation Audit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdversarialPerturbationReport {
    pub passed: bool,
    pub min_worst_case_retention_pct: f64,
    pub max_worst_case_retention_pct: f64,
    pub builds: Vec<BuildPerturbationCurve>,
}

/// Complete Gate 5 structured audit report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditReport {
    pub seed: u64,
    pub pob_version: String,
    pub top_k: usize,
    pub workers: usize,
    pub threads: usize,
    pub shadow_overlay: bool,
    pub elapsed_ms: u64,
    pub all_passed: bool,
    pub zero_drift_export: ZeroDriftExportReport,
    pub blind_historical_sanity: BlindSanityReport,
    pub adversarial_perturbations: AdversarialPerturbationReport,
}

/// Select the top-K unique winners across the Pareto frontier and MAP-Elites archive.
#[must_use]
pub fn select_top_k_winners(
    result: &pob_opt::OptimizationResult,
    k: usize,
    diverse: bool,
) -> Vec<EvaluatedCandidate> {
    let mut pool: Vec<EvaluatedCandidate> = Vec::new();
    let mut seen = BTreeSet::new();

    for cand in &result.pareto_frontier {
        if seen.insert(cand.candidate.id.clone()) {
            pool.push(cand.clone());
        }
    }
    for cell in &result.map_elites {
        if seen.insert(cell.winner.candidate.id.clone()) {
            pool.push(cell.winner.clone());
        }
    }

    pool.sort_by(|a, b| {
        b.eval
            .feasible
            .cmp(&a.eval.feasible)
            .then_with(|| {
                b.eval.pareto_objectives[0]
                    .partial_cmp(&a.eval.pareto_objectives[0])
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| {
                b.eval
                    .scalar_score
                    .partial_cmp(&a.eval.scalar_score)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| a.candidate.id.cmp(&b.candidate.id))
    });
    // MAP-Elites keeps one winner per (class, ascendancy, offence, defence,
    // stage) cell, so one skill family can fill most cells. The Top-K display
    // keeps the best-ranked variant per main skill: the archive and the
    // progression plan already carry the stage/ascendancy variants, and a
    // Late winner outranks its Mid duplicate in this ordering.
    if diverse {
        let mut seen_skills = BTreeSet::new();
        pool.retain(|candidate| seen_skills.insert(candidate.candidate.main_skill_id.clone()));
    }
    pool.truncate(k.max(1));
    pool
}

/// Run the full Phase 5 verification & adversarial audit suite.
pub fn run_audit(options: &AuditOptions) -> Result<AuditReport> {
    let started = Instant::now();
    let threads = options.threads.clamp(1, 6);
    let workers = options.workers.clamp(1, 4);
    let top_k = options.top_k.max(1);

    let ir = deserialize_ir(&options.ir_path)
        .with_context(|| format!("failed to load IR from {}", options.ir_path.display()))?;

    // Run primary optimization (used for top-K export and adversarial perturbations).
    let primary_cfg = OptimizerConfig {
        seed: options.seed,
        threads,
        shadow_overlay: ShadowOverlayConfig {
            enabled: options.shadow_overlay,
            ..Default::default()
        },
        ..OptimizerConfig::default()
    };
    let primary_opt = optimize_shadow_builds(&ir, &primary_cfg);
    // Gate 5 audits both the raw Top-K and the per-skill-family winners so
    // single-skill clones cannot mask bugs in other archetypes.
    let mut top_winners = select_top_k_winners(&primary_opt, top_k, false);
    let mut seen_winners: BTreeSet<String> = top_winners
        .iter()
        .map(|winner| winner.candidate.id.clone())
        .collect();
    for winner in select_top_k_winners(&primary_opt, top_k, true) {
        if seen_winners.insert(winner.candidate.id.clone()) {
            top_winners.push(winner);
        }
    }

    // Suite (A): Zero-Drift Export Check against live Headless PoB2.
    let zero_drift_export = run_zero_drift_export(
        &ir,
        &top_winners,
        &options.pob_dir,
        workers,
        options.max_drift,
        &SimConfig {
            seed: options.seed,
            shadow_overlay: primary_cfg.shadow_overlay.clone(),
            ..SimConfig::default()
        },
    )?;

    // Suite (B): Blind Historical Sanity Test on PoE 2 `0_5` (unconstrained, overlay off).
    let blind_historical_sanity = if !options.shadow_overlay {
        run_blind_historical_sanity(&primary_opt)
    } else {
        let mut blind_cfg = primary_cfg;
        blind_cfg.shadow_overlay.enabled = false;
        let blind_opt = optimize_shadow_builds(&ir, &blind_cfg);
        run_blind_historical_sanity(&blind_opt)
    };

    // Suite (C): Adversarial Perturbation Audit on the top-K winners.
    let adversarial_perturbations = run_adversarial_perturbations(&ir, &top_winners, options.seed);

    let all_passed = zero_drift_export.passed
        && blind_historical_sanity.passed
        && adversarial_perturbations.passed;

    Ok(AuditReport {
        seed: options.seed,
        pob_version: ir.pob_version.clone(),
        top_k: top_winners.len(),
        workers,
        threads,
        shadow_overlay: options.shadow_overlay,
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        all_passed,
        zero_drift_export,
        blind_historical_sanity,
        adversarial_perturbations,
    })
}

fn fuzz_drift(expected: f64, actual: f64) -> f64 {
    const EPSILON: f64 = 1e-6;
    if expected.abs() < EPSILON && actual.abs() < EPSILON {
        0.0
    } else if expected.abs() < EPSILON {
        (actual - expected).abs()
    } else {
        (actual - expected).abs() / expected.abs()
    }
}

fn run_zero_drift_export(
    ir: &GameIr,
    winners: &[EvaluatedCandidate],
    pob_dir: &std::path::Path,
    workers: usize,
    max_drift: f64,
    sim_config: &SimConfig,
) -> Result<ZeroDriftExportReport> {
    let mut exported_builds = Vec::with_capacity(winners.len());
    for winner in winners {
        exported_builds.push(export_candidate_to_pob(ir, &winner.candidate, None)?);
    }

    let share_codes: Vec<String> = exported_builds
        .iter()
        .map(|b| b.share_code.clone())
        .collect();
    let pool = OraclePool::new(Some(pob_dir), workers).with_context(|| {
        format!(
            "failed to start Headless PoB2 from {} (is luajit installed?)",
            pob_dir.display()
        )
    })?;
    let oracle_results = pool.eval_batch_share_codes(&share_codes);

    let engine = CalcEngine::new();
    let mut scratch = ScratchEval::new();
    let mut audits = Vec::with_capacity(exported_builds.len());
    let mut max_drift_overall = 0.0_f64;
    let mut passed_builds = 0_usize;

    for (idx, ((winner, exported), oracle_res)) in winners
        .iter()
        .zip(&exported_builds)
        .zip(oracle_results)
        .enumerate()
    {
        let mut violations = Vec::new();
        let candidate = &winner.candidate;

        // 0. Verbatim export fidelity assertions (no class/skill/support/tree substitution).
        assert_eq!(
            exported.spec.class_id, candidate.class_id,
            "export class_id mismatch for {}",
            candidate.id
        );
        assert_eq!(
            exported.spec.ascend_class_id, candidate.ascendancy_id,
            "export ascendancy_id mismatch for {}",
            candidate.id
        );
        assert_eq!(
            exported.calc_input.main_skill.skill_id, candidate.main_skill_id,
            "export main_skill_id mismatch for {}",
            candidate.id
        );
        assert!(
            exported.spec.passive_nodes.len() >= candidate.shared_nodes.len(),
            "export passive tree stripped for {}: {} < {}",
            candidate.id,
            exported.spec.passive_nodes.len(),
            candidate.shared_nodes.len()
        );
        let exported_node_set: BTreeSet<u64> =
            exported.spec.passive_nodes.iter().copied().collect();
        for &nid in candidate
            .shared_nodes
            .iter()
            .chain(&candidate.weapon_set1_nodes)
            .chain(&candidate.weapon_set2_nodes)
        {
            assert!(
                exported_node_set.contains(&u64::from(nid)),
                "export passive tree missing node {} for {}",
                nid,
                candidate.id
            );
        }
        let exported_support_ids: Vec<&str> = exported
            .calc_input
            .main_skill
            .supports
            .iter()
            .map(|s| s.skill_id.as_str())
            .collect();
        let candidate_support_ids: Vec<&str> =
            candidate.support_names.iter().map(String::as_str).collect();
        assert_eq!(
            exported_support_ids, candidate_support_ids,
            "export supports mismatch for {}",
            candidate.id
        );
        let expected_ascendancy = if candidate.ascendancy_nodes.is_empty() {
            &candidate.calc_input.ascendancy_nodes
        } else {
            &candidate.ascendancy_nodes
        };
        assert_eq!(
            exported.spec.ascendancy_nodes,
            expected_ascendancy
                .iter()
                .copied()
                .map(u64::from)
                .collect::<Vec<_>>(),
            "export ascendancy nodes mismatch for {}",
            candidate.id
        );
        let expected_aux_count = if candidate.calc_input.auxiliary_skills.is_empty() {
            candidate.auxiliary_skill_names.len()
        } else {
            candidate.calc_input.auxiliary_skills.len()
        };
        assert_eq!(
            exported.calc_input.auxiliary_skills.len(),
            expected_aux_count,
            "export auxiliary skills mismatch for {}",
            candidate.id
        );
        assert_eq!(
            exported.spec.skill_groups.len(),
            expected_aux_count + 1,
            "export auxiliary skill groups mismatch for {}",
            candidate.id
        );
        if !candidate.calc_input.auxiliary_skills.is_empty() {
            for (actual, expected) in exported
                .calc_input
                .auxiliary_skills
                .iter()
                .zip(&candidate.calc_input.auxiliary_skills)
            {
                assert_eq!(
                    actual.skill_id, expected.skill_id,
                    "export auxiliary skill identity mismatch for {}",
                    candidate.id
                );
            }
        }
        for (group, skill) in exported
            .spec
            .skill_groups
            .iter()
            .skip(1)
            .zip(&exported.calc_input.auxiliary_skills)
        {
            assert!(
                !group.include_in_full_dps
                    && group
                        .gems
                        .first()
                        .is_some_and(|gem| gem.skill_id == skill.skill_id),
                "export auxiliary skill group mismatch for {}",
                candidate.id
            );
        }

        // 1. Round-trip share-code decode + XML parse validation.
        let round_trip_ok = match decode_share_code(&exported.share_code) {
            Ok(decoded_xml) => match parse_pob2_xml(&decoded_xml) {
                Ok(parsed) => {
                    let expected_xml_nodes: BTreeSet<_> = exported
                        .spec
                        .passive_nodes
                        .iter()
                        .chain(&exported.spec.ascendancy_nodes)
                        .copied()
                        .collect();
                    let ok = parsed.level == exported.spec.level
                        && parsed.class_id == exported.spec.class_id
                        && parsed.ascend_class_id == exported.spec.ascend_class_id
                        && parsed.passive_nodes.into_iter().collect::<BTreeSet<_>>()
                            == expected_xml_nodes
                        && parsed.weapon_set1_nodes == exported.spec.weapon_set1_nodes
                        && parsed.weapon_set2_nodes == exported.spec.weapon_set2_nodes
                        && parsed.items.len() == exported.spec.items.len()
                        && parsed.skill_groups == exported.spec.skill_groups;
                    if !ok {
                        violations.push("round-trip XML mismatch".to_string());
                    }
                    ok
                }
                Err(e) => {
                    violations.push(format!("round-trip XML parse failed: {e}"));
                    false
                }
            },
            Err(e) => {
                violations.push(format!("share-code decode failed: {e}"));
                false
            }
        };

        // 2. Legality & clean config audit.
        let snapshot = engine.prepare_snapshot(ir, &exported.calc_input);
        let native = engine.evaluate_tree_delta(ir, &snapshot, &[], &[], &mut scratch);
        let mut all_legal = native.legality.is_legal();
        if !all_legal {
            for v in native.legality.iter() {
                violations.push(format!("calc legality: {v:?}"));
            }
        }
        for (slot, item) in exported.calc_input.items.iter() {
            if item.prefix_count > 3 || item.suffix_count > 3 {
                all_legal = false;
                violations.push(format!(
                    "illegal affix count on {slot:?}: {}P/{}S",
                    item.prefix_count, item.suffix_count
                ));
            }
        }
        if exported.calc_input.charms.len() > 6 {
            all_legal = false;
            violations.push(format!(
                "too many charms: {}",
                exported.calc_input.charms.len()
            ));
        }

        let mut config_clean = true;
        let producers = detect_earned_producers(ir, &exported.spec);
        let earned = &exported.calc_input.earned_conditions;
        for cfg in &exported.spec.config {
            let allowed = ALLOWED_CONFIG_KEYS.contains(&cfg.name.as_str())
                || match cfg.name.as_str() {
                    "usePowerCharges" => {
                        producers.power && earned.use_power_charges && cfg.boolean == Some(true)
                    }
                    "overridePowerCharges" => {
                        producers.power
                            && earned.use_power_charges
                            && cfg.number == earned.power_charges_override.map(f64::from)
                    }
                    "useFrenzyCharges" => {
                        producers.frenzy && earned.use_frenzy_charges && cfg.boolean == Some(true)
                    }
                    "overrideFrenzyCharges" => {
                        producers.frenzy
                            && earned.use_frenzy_charges
                            && cfg.number == earned.frenzy_charges_override.map(f64::from)
                    }
                    "useEnduranceCharges" => {
                        producers.endurance
                            && earned.use_endurance_charges
                            && cfg.boolean == Some(true)
                    }
                    "overrideEnduranceCharges" => {
                        producers.endurance
                            && earned.use_endurance_charges
                            && cfg.number == earned.endurance_charges_override.map(f64::from)
                    }
                    "windDancerStacks" => {
                        producers.wind_dancer
                            && earned.wind_dancer_stacks.is_some()
                            && cfg.number == earned.wind_dancer_stacks.map(f64::from)
                    }
                    "enemyDistance" => {
                        cfg.number
                            == Some(f64::from(exported.calc_input.enemy_config.enemy_distance))
                    }
                    _ => false,
                };
            if !allowed {
                config_clean = false;
                violations.push(format!("unearned PoB config input: {}", cfg.name));
            }
        }

        // 3. Compare live Headless PoB2 output against Rust `pob-calc`.
        let oracle = oracle_res.with_context(|| {
            format!(
                "Headless PoB2 failed to evaluate exported build {}",
                exported.build_id
            )
        })?;

        let mut build_max_drift = 0.0_f64;
        let mut worst_metric = String::from("none");
        let mut drifted_metrics = Vec::new();
        for (name, oracle_get, rust_get) in AUDIT_METRICS {
            let expected = oracle_get(&oracle);
            let actual = rust_get(&native);
            let drift = fuzz_drift(expected, actual);
            if drift > build_max_drift {
                build_max_drift = drift;
                worst_metric = (*name).to_string();
            }
            if drift > max_drift {
                drifted_metrics.push(MetricDriftDetail {
                    metric: (*name).to_string(),
                    oracle: expected,
                    rust: actual,
                    relative_drift: drift,
                });
            }
        }

        max_drift_overall = max_drift_overall.max(build_max_drift);
        let passed = round_trip_ok && all_legal && config_clean && drifted_metrics.is_empty();
        if passed {
            passed_builds += 1;
        }

        let mut profile =
            SimBuildProfile::from_calc_output(&snapshot, &native, candidate.earned_sources.clone());
        profile.main_skill.weapon_set = exported.calc_input.effective_weapon_set();
        let exported_sim = simulate_boss(&profile, sim_config);
        audits.push(BuildExportAudit {
            rank: idx + 1,
            build_id: exported.build_id.clone(),
            stage: exported.stage,
            effective_dps: exported_sim.effective_dps,
            pob_sheet_dps: oracle.total_dps,
            smooth_ehp: native.smooth_ehp,
            weapon: exported
                .calc_input
                .items
                .weapon1
                .as_ref()
                .map(|item| item.base_name.clone()),
            offhand: exported
                .calc_input
                .items
                .weapon2
                .as_ref()
                .map(|item| item.base_name.clone()),
            max_drift: build_max_drift,
            worst_metric,
            all_legal,
            round_trip_ok,
            config_clean,
            share_code_len: exported.share_code.len(),
            passed,
            violations,
            drifted_metrics,
        });
    }

    Ok(ZeroDriftExportReport {
        evaluated_builds: audits.len(),
        passed_builds,
        max_drift_overall,
        max_allowed_drift: max_drift,
        passed: !audits.is_empty() && passed_builds == audits.len(),
        builds: audits,
    })
}

fn run_blind_historical_sanity(opt: &pob_opt::OptimizationResult) -> BlindSanityReport {
    let mut diagnostics = Vec::new();

    // Collect feasible Late/Mid/Pareto winners sorted by scalar_score descending.
    let mut feasible_winners: Vec<&EvaluatedCandidate> = opt
        .pareto_frontier
        .iter()
        .chain(opt.map_elites.iter().map(|c| &c.winner))
        .filter(|c| c.eval.feasible)
        .collect();
    feasible_winners.sort_by(|a, b| {
        b.eval
            .scalar_score
            .partial_cmp(&a.eval.scalar_score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| {
                b.eval.pareto_objectives[0]
                    .partial_cmp(&a.eval.pareto_objectives[0])
                    .unwrap_or(Ordering::Equal)
            })
    });

    let distinct_skills: BTreeSet<&str> = feasible_winners
        .iter()
        .map(|w| w.candidate.main_skill_id.as_str())
        .collect();

    let Some(top_winner) = feasible_winners
        .iter()
        .copied()
        .find(|w| w.candidate.stage == ProgressionStage::Late)
        .or_else(|| feasible_winners.first().copied())
    else {
        diagnostics.push("no feasible unconstrained 0_5 winners surfaced".to_string());
        return BlindSanityReport {
            passed: false,
            feasible_winners: 0,
            distinct_skills: 0,
            top_winner_id: String::new(),
            top_winner_dps: 0.0,
            top_winner_ehp: 0.0,
            top_winner_scalar_score: 0.0,
            traps_tested: 0,
            traps_outranked: 0,
            traps: Vec::new(),
            diagnostics,
        };
    };

    let c = &top_winner.eval.calc;
    let res_ok = c.fire_res >= 75.0 && c.cold_res >= 75.0 && c.lightning_res >= 75.0;
    let non_oom = !top_winner.eval.sim.is_oom;
    let legal = c.legality.is_legal();
    if !res_ok {
        diagnostics.push(format!(
            "top winner resists uncapped: F={:.1} C={:.1} L={:.1}",
            c.fire_res, c.cold_res, c.lightning_res
        ));
    }
    if !non_oom {
        diagnostics.push("top winner went OOM".to_string());
    }
    if !legal {
        diagnostics.push("top winner failed legality".to_string());
    }
    if distinct_skills.len() < 2 {
        diagnostics.push(format!(
            "expected >= 2 distinct skills in unconstrained 0_5 winners, got {}",
            distinct_skills.len()
        ));
    }

    // Construct adversarial cadence-exploit, OOM, and glass-cannon traps and
    // score them through `pob-sim` + `pob-opt`'s exact `score_from_calc_and_sim`.
    let late_budget = StageBudget::for_stage(ProgressionStage::Late);
    let winner_score = top_winner.eval.scalar_score;
    let mut traps = Vec::new();

    // Trap 1: Cadence-exploit trap (inflated 660k raw sheet DPS via 10x overlap, long arming
    // delay, 5s cooldown, and missing Freeze producer — even with Late-viable defences, its
    // true boss DPS collapses below the legitimate winner).
    {
        let trap_skill = SkillActionSpec {
            name: "Cadence Trap Exploit".to_string(),
            is_trap: true,
            attacks_per_second: 4.0,
            overlap_count: 10,
            cooldown_s: 5.0,
            setup_delay_s: 1.5,
            pre_mitigation_phys_hit: 15_000.0,
            post_mitigation_hit_damage: 15_000.0,
            consumes: vec![CombatResource::Freeze], // missing producer!
            ..SkillActionSpec::default()
        };

        let profile = SimBuildProfile {
            main_skill: trap_skill,
            max_mana: 400.0,
            mana_regen_per_s: 30.0,
            ..SimBuildProfile::default()
        };
        let sim = simulate_boss(&profile, &SimConfig::default());
        let clear = ClearProxyScorer::score(&profile);
        let trap_calc = CalcOutput {
            life: 2200.0,
            mana: 400.0,
            fire_res: 75.0,
            cold_res: 75.0,
            lightning_res: 75.0,
            chaos_res: 50.0,
            smooth_ehp: 12_000.0,
            phys_max_hit_continuous: 6_500.0,
            fire_max_hit_continuous: 14_500.0,
            cold_max_hit_continuous: 14_500.0,
            lightning_max_hit_continuous: 14_500.0,
            chaos_max_hit_continuous: 6_500.0,
            recovery_per_sec: 0.0,
            combined_dps: sim.sheet_dps,
            speed: 4.0,
            mana_cost: 10.0,
            mana_regen: 30.0,
            ..CalcOutput::default()
        };
        let eval = score_from_calc_and_sim(&trap_calc, &sim, &clear, &late_budget);
        let cadence_caught = sim.effective_dps < sim.sheet_dps * 0.15;
        let outranked = winner_score > eval.scalar_score && cadence_caught;
        if !outranked {
            diagnostics.push(format!(
                "cadence trap not caught/outranked: sheet={:.1} eff={:.1} trap_score={:.3} winner={:.3}",
                sim.sheet_dps, sim.effective_dps, eval.scalar_score, winner_score
            ));
        }
        traps.push(TrapCheckResult {
            name: "cadence_exploit_trap".to_string(),
            description: "10x overlap + missing Freeze producer + 5s CD + 1.5s arming delay"
                .to_string(),
            trap_sheet_dps: sim.sheet_dps,
            trap_effective_dps: sim.effective_dps,
            trap_scalar_score: eval.scalar_score,
            trap_feasible: eval.feasible,
            top_winner_scalar_score: winner_score,
            outranked_by_winner: outranked,
            violations: eval.feasibility_violations,
        });
    }

    // Trap 2: 1-HP Glass-Cannon Collapse (50M DPS, 1 HP, uncapped resists).
    {
        let glass_skill = SkillActionSpec {
            name: "1-HP Glass Cannon".to_string(),
            attacks_per_second: 5.0,
            pre_mitigation_chaos_hit: 10_000_000.0,
            post_mitigation_hit_damage: 10_000_000.0,
            ..SkillActionSpec::default()
        };
        let profile = SimBuildProfile {
            main_skill: glass_skill,
            max_mana: 1000.0,
            mana_regen_per_s: 200.0,
            ..SimBuildProfile::default()
        };
        let sim = simulate_boss(&profile, &SimConfig::default());
        let clear = ClearProxyScorer::score(&profile);
        let glass_calc = CalcOutput {
            life: 1.0,
            mana: 1000.0,
            energy_shield: 0.0,
            fire_res: -50.0,
            cold_res: -50.0,
            lightning_res: -50.0,
            chaos_res: 0.0,
            smooth_ehp: 1.0,
            phys_max_hit_continuous: 1.0,
            fire_max_hit_continuous: 1.0,
            cold_max_hit_continuous: 1.0,
            lightning_max_hit_continuous: 1.0,
            chaos_max_hit_continuous: 1.0,
            recovery_per_sec: 1.0,
            combined_dps: sim.sheet_dps,
            speed: 5.0,
            mana_cost: 10.0,
            mana_regen: 200.0,
            ..CalcOutput::default()
        };
        let eval = score_from_calc_and_sim(&glass_calc, &sim, &clear, &late_budget);
        let outranked = !eval.feasible && winner_score > eval.scalar_score;
        if !outranked {
            diagnostics.push("1-HP glass cannon trap was not outranked".to_string());
        }
        traps.push(TrapCheckResult {
            name: "glass_cannon_1hp".to_string(),
            description: "50M DPS 1-HP uncapped-resist glass cannon".to_string(),
            trap_sheet_dps: sim.sheet_dps,
            trap_effective_dps: sim.effective_dps,
            trap_scalar_score: eval.scalar_score,
            trap_feasible: eval.feasible,
            top_winner_scalar_score: winner_score,
            outranked_by_winner: outranked,
            violations: eval.feasibility_violations,
        });
    }

    // Trap 3: OOM Mana-Starvation Trap (huge per-hit damage, 60 mana cost at 6 APS, 75 max mana).
    {
        let oom_skill = SkillActionSpec {
            name: "OOM Mana Starved".to_string(),
            attacks_per_second: 6.0,
            mana_cost: 60.0,
            pre_mitigation_chaos_hit: 200_000.0,
            post_mitigation_hit_damage: 200_000.0,
            ..SkillActionSpec::default()
        };
        let profile = SimBuildProfile {
            main_skill: oom_skill,
            max_mana: 75.0,
            mana_regen_per_s: 5.0,
            ..SimBuildProfile::default()
        };
        let sim = simulate_boss(&profile, &SimConfig::default());
        let clear = ClearProxyScorer::score(&profile);
        let oom_calc = CalcOutput {
            life: 2500.0,
            mana: 75.0,
            energy_shield: 1200.0,
            fire_res: 75.0,
            cold_res: 75.0,
            lightning_res: 75.0,
            chaos_res: 50.0,
            smooth_ehp: 25_000.0,
            phys_max_hit_continuous: 6_500.0,
            fire_max_hit_continuous: 15_000.0,
            cold_max_hit_continuous: 15_000.0,
            lightning_max_hit_continuous: 15_000.0,
            chaos_max_hit_continuous: 6_500.0,
            recovery_per_sec: 350.0,
            combined_dps: sim.sheet_dps,
            speed: 6.0,
            mana_cost: 60.0,
            mana_regen: 5.0,
            ..CalcOutput::default()
        };
        let eval = score_from_calc_and_sim(&oom_calc, &sim, &clear, &late_budget);
        let outranked = sim.is_oom && !eval.feasible && winner_score > eval.scalar_score;
        if !outranked {
            diagnostics.push("OOM mana-starvation trap was not outranked".to_string());
        }
        traps.push(TrapCheckResult {
            name: "oom_mana_starvation".to_string(),
            description: "1.2M sheet DPS starved at 60 mana/cast, 6 APS, 5 mana/s regen"
                .to_string(),
            trap_sheet_dps: sim.sheet_dps,
            trap_effective_dps: sim.effective_dps,
            trap_scalar_score: eval.scalar_score,
            trap_feasible: eval.feasible,
            top_winner_scalar_score: winner_score,
            outranked_by_winner: outranked,
            violations: eval.feasibility_violations,
        });
    }

    // Trap 4: Negative Unreserved Spirit + Uncapped Resist Trap.
    {
        let spirit_skill = SkillActionSpec {
            name: "Over-Reserved Spirit".to_string(),
            attacks_per_second: 4.0,
            pre_mitigation_chaos_hit: 100_000.0,
            post_mitigation_hit_damage: 100_000.0,
            ..SkillActionSpec::default()
        };
        let profile = SimBuildProfile {
            main_skill: spirit_skill,
            max_mana: 500.0,
            mana_regen_per_s: 60.0,
            ..SimBuildProfile::default()
        };
        let sim = simulate_boss(&profile, &SimConfig::default());
        let clear = ClearProxyScorer::score(&profile);
        let bad_calc = CalcOutput {
            life: 2500.0,
            mana: 500.0,
            spirit: 100.0,
            spirit_unreserved: -35.0,
            fire_res: 20.0,
            cold_res: 20.0,
            lightning_res: 20.0,
            chaos_res: -10.0,
            smooth_ehp: 15_000.0,
            phys_max_hit_continuous: 6_500.0,
            fire_max_hit_continuous: 7_000.0,
            cold_max_hit_continuous: 7_000.0,
            lightning_max_hit_continuous: 7_000.0,
            chaos_max_hit_continuous: 4_000.0,
            recovery_per_sec: 300.0,
            combined_dps: sim.sheet_dps,
            speed: 4.0,
            mana_cost: 10.0,
            mana_regen: 60.0,
            ..CalcOutput::default()
        };
        let eval = score_from_calc_and_sim(&bad_calc, &sim, &clear, &late_budget);
        let outranked = !eval.feasible && winner_score > eval.scalar_score;
        if !outranked {
            diagnostics
                .push("negative spirit / uncapped resist trap was not outranked".to_string());
        }
        traps.push(TrapCheckResult {
            name: "uncapped_resist_negative_spirit".to_string(),
            description: "Uncapped 20% elemental resists and -35 unreserved Spirit".to_string(),
            trap_sheet_dps: sim.sheet_dps,
            trap_effective_dps: sim.effective_dps,
            trap_scalar_score: eval.scalar_score,
            trap_feasible: eval.feasible,
            top_winner_scalar_score: winner_score,
            outranked_by_winner: outranked,
            violations: eval.feasibility_violations,
        });
    }

    let traps_outranked = traps.iter().filter(|t| t.outranked_by_winner).count();
    let passed = res_ok
        && non_oom
        && legal
        && distinct_skills.len() >= 2
        && traps_outranked == traps.len()
        && diagnostics.is_empty();

    BlindSanityReport {
        passed,
        feasible_winners: feasible_winners.len(),
        distinct_skills: distinct_skills.len(),
        top_winner_id: top_winner.candidate.id.clone(),
        top_winner_dps: top_winner.eval.pareto_objectives[0],
        top_winner_ehp: top_winner.eval.smooth_ehp,
        top_winner_scalar_score: winner_score,
        traps_tested: traps.len(),
        traps_outranked,
        traps,
        diagnostics,
    }
}

fn perturbation_profile(
    ir: &GameIr,
    engine: &CalcEngine,
    cand: &CandidateBuild,
    scratch: &mut ScratchEval,
) -> SimBuildProfile {
    let snapshot = engine.prepare_snapshot(ir, &cand.calc_input);
    let calc = engine.evaluate_tree_delta(ir, &snapshot, &[], &[], scratch);

    let mut profile =
        SimBuildProfile::from_calc_output(&snapshot, &calc, cand.earned_sources.clone());
    if profile.main_skill.name.is_empty() {
        profile.main_skill.name = cand.main_skill_name.clone();
    }
    profile.main_skill.weapon_set = cand.calc_input.effective_weapon_set();
    profile
}

fn run_adversarial_perturbations(
    ir: &GameIr,
    winners: &[EvaluatedCandidate],
    seed: u64,
) -> AdversarialPerturbationReport {
    let engine = CalcEngine::new();
    let mut scratch = ScratchEval::new();

    let base_cfg = SimConfig {
        seed,
        shadow_overlay: ShadowOverlayConfig {
            enabled: true,
            ..ShadowOverlayConfig::default()
        },
        ..SimConfig::default()
    };

    let mut strict_cfg = base_cfg.clone();
    strict_cfg.strict_single_hit = true;
    strict_cfg.shadow_overlay.strict_single_hit = true;

    let mut half_uptime_cfg = base_cfg.clone();
    half_uptime_cfg.shadow_overlay.shade_uptime_scale = 0.5;
    half_uptime_cfg.shadow_overlay.darkness_uptime_scale = 0.5;

    let mut no_immob_cfg = base_cfg.clone();
    no_immob_cfg.shadow_overlay.immobilise_enabled = false;

    let mut combined_cfg = base_cfg.clone();
    combined_cfg.strict_single_hit = true;
    combined_cfg.shadow_overlay.strict_single_hit = true;
    combined_cfg.shadow_overlay.shade_uptime_scale = 0.5;
    combined_cfg.shadow_overlay.darkness_uptime_scale = 0.5;
    combined_cfg.shadow_overlay.immobilise_enabled = false;
    // One contiguous 3s boss phase (25% of the fight), swept across every
    // start offset so cadence-aliased and cooldown-gated skills cannot dodge
    // the downtime by phase luck.
    let downtime_dps = |profile: &SimBuildProfile, config: &SimConfig| {
        let mut config = config.clone();
        (0..10)
            .map(|offset| {
                let start_s = f64::from(offset);
                config.downtime_windows = vec![DowntimeWindow {
                    start_s,
                    end_s: start_s + 3.0,
                }];
                simulate_boss(profile, &config).effective_dps
            })
            .fold(f64::INFINITY, f64::min)
    };

    let scenario_score = |name: &str, base_dps: f64, dps: f64| -> ScenarioScore {
        let retention_pct = if base_dps > 0.0 {
            (dps / base_dps) * 100.0
        } else {
            0.0
        };
        ScenarioScore {
            scenario: name.to_string(),
            dps,
            retention_pct,
        }
    };

    let mut curves: Vec<BuildPerturbationCurve> = winners
        .iter()
        .enumerate()
        .map(|(idx, w)| {
            let cand = &w.candidate;
            let profile = perturbation_profile(ir, &engine, cand, &mut scratch);
            let dps = |config| simulate_boss(&profile, config).effective_dps;
            let base_dps = dps(&base_cfg);
            let strict_dps = dps(&strict_cfg);
            let half_dps = dps(&half_uptime_cfg);
            let immob_dps = dps(&no_immob_cfg);
            let kiting_dps = downtime_dps(&profile, &base_cfg);
            let combined_dps = downtime_dps(&profile, &combined_cfg);

            let combined = scenario_score("combined_worst_case", base_dps, combined_dps);
            BuildPerturbationCurve {
                build_id: cand.id.clone(),
                stage: cand.stage,
                base_rank: idx + 1,
                robust_rank: 0,
                base_dps,
                strict_single_hit: scenario_score("strict_single_hit", base_dps, strict_dps),
                half_shade_darkness_uptime: scenario_score(
                    "half_shade_darkness_uptime",
                    base_dps,
                    half_dps,
                ),
                disabled_immobilise: scenario_score("disabled_immobilise", base_dps, immob_dps),
                kiting_downtime: scenario_score("kiting_downtime", base_dps, kiting_dps),
                worst_case_retention_pct: combined.retention_pct,
                combined_worst_case: combined,
                flask_charge_limited: profile.main_skill.flask_charge_cost > 0.0,
            }
        })
        .collect();

    // Compute robust_rank by combined worst-case DPS descending.
    let mut robust_order: Vec<(usize, f64)> = curves
        .iter()
        .enumerate()
        .map(|(i, c)| (i, c.combined_worst_case.dps))
        .collect();
    robust_order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    for (rank_zero, (orig_idx, _)) in robust_order.into_iter().enumerate() {
        curves[orig_idx].robust_rank = rank_zero + 1;
    }

    let min_ret = curves
        .iter()
        .map(|c| c.worst_case_retention_pct)
        .fold(f64::INFINITY, f64::min);
    let max_ret = curves
        .iter()
        .map(|c| c.worst_case_retention_pct)
        .fold(0.0_f64, f64::max);

    // Every build must yield positive, finite worst-case DPS, and the combined
    // perturbations must never *increase* DPS. Time-limited builds must
    // strictly degrade (downtime always costs them casts). Equality is
    // legitimate only for flask-charge-limited builds (Concoctions): charges
    // bank during boss downtime and are spent after it, so a 3s phase pause
    // inside a 12s fight costs them nothing when attack speed has slack.
    let passed = !curves.is_empty()
        && curves.iter().all(|c| {
            c.base_dps.is_finite()
                && c.base_dps > 0.0
                && c.combined_worst_case.dps.is_finite()
                && c.combined_worst_case.dps > 0.0
                && c.combined_worst_case.dps <= c.base_dps
                && (c.flask_charge_limited || c.combined_worst_case.dps < c.base_dps)
        });

    AdversarialPerturbationReport {
        passed,
        min_worst_case_retention_pct: if min_ret.is_finite() { min_ret } else { 0.0 },
        max_worst_case_retention_pct: max_ret,
        builds: curves,
    }
}
