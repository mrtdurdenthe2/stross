//! Gate 4 integration tests for `pob-opt` against real `data/ir.rkyv`.

use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

use pob_ir::deserialize_ir;
use pob_opt::{
    DefenseAxis, EvaluatedCandidate, OffenseAxis, OptimizerConfig, ProgressionStage, StageBudget,
    optimize_shadow_builds,
};

fn load_real_ir() -> pob_ir::GameIr {
    let ir_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("data/ir.rkyv");
    deserialize_ir(&ir_path).expect("data/ir.rkyv loads cleanly")
}

fn assert_tree_and_gear_legal(ir: &pob_ir::GameIr, eval_cand: &EvaluatedCandidate) {
    let cand = &eval_cand.candidate;
    let class_start = ir
        .passive_graph
        .classes
        .iter()
        .find(|c| c.class_id == cand.class_id)
        .map(|c| c.start_node_id)
        .expect("valid class_id");

    let max_ws = cand.stage.max_weapon_set_points();
    assert!(
        cand.weapon_set1_nodes.len() <= max_ws && cand.weapon_set1_nodes.len() <= 24,
        "ws1 exceeded weapon set cap: {} > {}",
        cand.weapon_set1_nodes.len(),
        max_ws
    );
    assert!(
        cand.weapon_set2_nodes.len() <= max_ws && cand.weapon_set2_nodes.len() <= 24,
        "ws2 exceeded weapon set cap: {} > {}",
        cand.weapon_set2_nodes.len(),
        max_ws
    );

    let total_points = cand.shared_nodes.len()
        + cand
            .weapon_set1_nodes
            .len()
            .max(cand.weapon_set2_nodes.len());
    assert!(
        total_points <= cand.stage.max_passive_points(),
        "total passive points {} exceeded stage max {}",
        total_points,
        cand.stage.max_passive_points()
    );

    ir.passive_graph
        .validate_dual_weapon_set_with_disconnected(
            class_start,
            &cand.shared_nodes,
            &cand.weapon_set1_nodes,
            &cand.weapon_set2_nodes,
            max_ws,
            &cand.disconnected,
        )
        .expect("passive tree must remain connected and disjoint across weapon sets");

    let asc_cap = match cand.stage {
        ProgressionStage::Early => 2,
        ProgressionStage::Mid => 6,
        ProgressionStage::Late => 8,
    };
    assert_eq!(cand.ascendancy_nodes, cand.calc_input.ascendancy_nodes);
    ir.passive_graph
        .validate_ascendancy_allocation(
            cand.class_id,
            cand.ascendancy_id,
            &cand.ascendancy_nodes,
            asc_cap,
        )
        .expect("ascendancy allocation must be connected and within the stage budget");
    assert_eq!(
        cand.auxiliary_skill_names,
        cand.calc_input
            .auxiliary_skills
            .iter()
            .map(|s| s.skill_id.clone())
            .collect::<Vec<_>>()
    );
    assert!(eval_cand.eval.calc.spirit_unreserved >= 0.0);
    let has_aux = |id: &str| cand.auxiliary_skill_names.iter().any(|s| s == id);
    assert!(
        cand.calc_input
            .earned_conditions
            .wind_dancer_stacks
            .is_none()
            || has_aux("WindDancerPlayer")
    );
    let charges = &cand.calc_input.earned_conditions;
    if charges.use_power_charges || charges.use_frenzy_charges || charges.use_endurance_charges {
        assert!(
            [
                "CombatFrenzyPlayer",
                "SnipersMarkPlayer",
                "LingeringIllusionPlayer",
                "KillingPalmPlayer",
                "SiphoningStrikePlayer",
                "ProfaneRitualPlayer"
            ]
            .iter()
            .any(|id| has_aux(id))
        );
    }

    for (_, item) in cand.calc_input.items.iter() {
        assert!(item.prefix_count <= 3, "prefix_count {}", item.prefix_count);
        assert!(item.suffix_count <= 3, "suffix_count {}", item.suffix_count);
        assert!(
            u16::from(item.catalyst.quality)
                <= StageBudget::for_stage(cand.stage).catalyst_quality_cap,
            "catalyst quality {}",
            item.catalyst.quality
        );
    }
}

#[test]
fn gate4_shadow_sweep_is_deterministic_fast_legal_and_populated() {
    let ir = load_real_ir();
    let mut cfg = OptimizerConfig {
        seed: 42,
        bcd_cycles: 3,
        sa_iterations_per_cycle: 120,
        threads: 4,
        ..OptimizerConfig::default()
    };
    cfg.shadow_overlay.enabled = true;

    let started = Instant::now();
    let res1 = optimize_shadow_builds(&ir, &cfg);
    let elapsed = started.elapsed();
    assert!(
        elapsed.as_secs_f64() < 60.0,
        "Gate 4 Shadow sweep took {:?}, expected < 60s",
        elapsed
    );

    // 1. Determinism check: identical seed produces bit-identical output metrics & winners.
    let res2 = optimize_shadow_builds(&ir, &cfg);
    assert_eq!(res1.evaluations_performed, res2.evaluations_performed);
    assert_eq!(res1.synergy_pairs, res2.synergy_pairs);
    assert_eq!(res1.pareto_frontier.len(), res2.pareto_frontier.len());
    assert_eq!(res1.map_elites.len(), res2.map_elites.len());
    assert_eq!(
        res1.progression_plan.coupled_score,
        res2.progression_plan.coupled_score
    );
    assert_eq!(
        res1.progression_plan.late.candidate.id,
        res2.progression_plan.late.candidate.id
    );

    // 2. Non-empty Pareto frontier sorted by effective_dps descending and non-dominated.
    assert!(!res1.pareto_frontier.is_empty(), "Pareto frontier is empty");
    for pair in res1.pareto_frontier.windows(2) {
        assert!(
            pair[0].eval.pareto_objectives[0] >= pair[1].eval.pareto_objectives[0],
            "Pareto frontier not sorted by effective_dps descending"
        );
    }
    for entry in &res1.pareto_frontier {
        assert!(
            entry.eval.feasible,
            "Pareto frontier build {} infeasible: {:?}",
            entry.candidate.id, entry.eval.feasibility_violations
        );
        assert!(
            entry.eval.pareto_objectives[0].is_finite() && entry.eval.pareto_objectives[0] > 0.0
        );
        assert!(entry.eval.smooth_ehp.is_finite() && entry.eval.smooth_ehp > 0.0);
        assert!(entry.eval.clear.clear_score.is_finite() && entry.eval.clear.clear_score > 0.0);
        assert_tree_and_gear_legal(&ir, entry);
    }

    // 3. MAP-Elites archive spans multiple offense and defense niches.
    assert!(
        res1.map_elites.len() >= 6,
        "expected >= 6 populated MAP-Elites cells, got {}",
        res1.map_elites.len()
    );
    let offenses: BTreeSet<OffenseAxis> = res1.map_elites.iter().map(|c| c.niche.offense).collect();
    let defenses: BTreeSet<DefenseAxis> = res1.map_elites.iter().map(|c| c.niche.defense).collect();
    assert!(
        offenses.len() >= 2,
        "expected >= 2 offense niches, got {offenses:?}"
    );
    assert!(
        defenses.len() >= 2,
        "expected >= 2 defense niches, got {defenses:?}"
    );

    for cell in &res1.map_elites {
        assert_tree_and_gear_legal(&ir, &cell.winner);
    }

    // 4. Discovered superadditive synergy pairs.
    assert!(
        !res1.synergy_pairs.is_empty(),
        "expected discovered superadditive synergy pairs"
    );
    assert!(
        res1.synergy_pairs
            .iter()
            .all(|p| p.superadditivity_ratio > 1.05 && p.score_combined.is_finite())
    );

    // 5. Coupled Early -> Mid -> Late progression plan is valid, ordered, and legal.
    let plan = &res1.progression_plan;
    assert!(
        plan.early.eval.feasible,
        "Early infeasible: {:?}",
        plan.early.eval.feasibility_violations
    );
    assert!(
        plan.mid.eval.feasible,
        "Mid infeasible: {:?}",
        plan.mid.eval.feasibility_violations
    );
    assert!(
        plan.late.eval.feasible,
        "Late infeasible: {:?}",
        plan.late.eval.feasibility_violations
    );
    assert_eq!(plan.early.candidate.stage, ProgressionStage::Early);
    assert_eq!(plan.mid.candidate.stage, ProgressionStage::Mid);
    assert_eq!(plan.late.candidate.stage, ProgressionStage::Late);
    assert!(plan.coupled_score.is_finite());
    assert!((0.0..=1.0).contains(&plan.support_overlap_early_to_mid));
    assert!((0.0..=1.0).contains(&plan.support_overlap_mid_to_late));
    assert_tree_and_gear_legal(&ir, &plan.early);
    assert_tree_and_gear_legal(&ir, &plan.mid);
    assert_tree_and_gear_legal(&ir, &plan.late);
    assert!(
        plan.late.eval.pareto_objectives[0] > plan.early.eval.pareto_objectives[0],
        "Late DPS {} should exceed Early DPS {}",
        plan.late.eval.pareto_objectives[0],
        plan.early.eval.pareto_objectives[0]
    );
}
