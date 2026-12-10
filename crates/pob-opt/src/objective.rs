//! Smooth survivability objective, hard feasibility gates, zero-allocation
//! Graph-SA scoring, and full `pob-calc` + `pob-sim` candidate evaluation.

use pob_calc::{CalcEngine, CalcOutput, LegalityViolation, ScratchEval};
use pob_ir::GameIr;
use pob_sim::{
    ClearProxyReport, ClearProxyScorer, SimBuildProfile, SimConfig, SimReport, simulate_boss,
};

use crate::types::{CandidateBuild, EvalSummary, ProgressionStage, StageBudget};

const MAX_FINITE_SURVIVAL: f64 = 1.0e9;

#[derive(Debug, Clone, Copy)]
struct ObjectiveRefs {
    dps: f64,
    ehp: f64,
    max_hit: f64,
    recovery: f64,
    clear: f64,
}

impl ObjectiveRefs {
    const fn for_stage(stage: ProgressionStage) -> Self {
        match stage {
            ProgressionStage::Early => Self {
                dps: 1_000.0,
                ehp: 1_500.0,
                max_hit: 700.0,
                recovery: 40.0,
                clear: 80.0,
            },
            ProgressionStage::Mid => Self {
                dps: 15_000.0,
                ehp: 10_000.0,
                max_hit: 3_000.0,
                recovery: 150.0,
                clear: 120.0,
            },
            ProgressionStage::Late => Self {
                dps: 50_000.0,
                ehp: 25_000.0,
                max_hit: 6_000.0,
                recovery: 350.0,
                clear: 160.0,
            },
        }
    }
}

/// Shared post-floor objective core: strong primary DPS scaling with a bounded
/// survival gate below `refs.ehp` and steep diminishing returns (`0.12 * ln(...)`)
/// on excess EHP / max hit above `1.5x` stage floor.
#[inline]
fn post_floor_objective_core(
    dps: f64,
    smooth_ehp: f64,
    min_max_hit: f64,
    recovery: f64,
    budget: &StageBudget,
    refs: &ObjectiveRefs,
) -> f64 {
    let dps_ratio = dps / refs.dps;
    let dps_score = (1.0 + dps_ratio).ln() + 0.35 * ((1.0 + dps_ratio).powf(0.25) - 1.0);
    let survival_gate = 0.25 + 0.75 * (smooth_ehp / refs.ehp).min(1.0);

    let floor_ehp = 1.5 * refs.ehp;
    let base_ehp_term = (1.0 + smooth_ehp.min(floor_ehp) / refs.ehp).ln();
    let excess_ehp = (smooth_ehp - floor_ehp).max(0.0);
    let excess_ehp_term = (1.0 + excess_ehp / refs.ehp).ln();
    let ehp_score = 0.30 * base_ehp_term + 0.12 * excess_ehp_term;

    let floor_hit = 1.5 * budget.min_phys_max_hit.max(refs.max_hit);
    let base_hit_term = (1.0 + min_max_hit.min(floor_hit) / refs.max_hit).ln();
    let excess_hit = (min_max_hit - floor_hit).max(0.0);
    let excess_hit_term = (1.0 + excess_hit / refs.max_hit).ln();
    let hit_score = 0.30 * base_hit_term + 0.06 * excess_hit_term;

    let rec_floor = 2.0 * refs.recovery;
    let rec_score = 0.18 * (1.0 + recovery.min(rec_floor) / refs.recovery).ln()
        + 0.04 * (1.0 + (recovery - rec_floor).max(0.0) / refs.recovery).ln();

    2.0 * dps_score * survival_gate + ehp_score + hit_score + rec_score
}

/// Sanitize `calc.smooth_ehp` into a finite non-negative value suitable for
/// Pareto dominance and logarithmic scoring.
#[inline]
fn sanitize_smooth_ehp(smooth_ehp: f64) -> f64 {
    if smooth_ehp.is_finite() {
        smooth_ehp.clamp(0.0, MAX_FINITE_SURVIVAL)
    } else if smooth_ehp.is_infinite() && smooth_ehp.is_sign_positive() {
        MAX_FINITE_SURVIVAL
    } else {
        0.0
    }
}

/// Continuous minimum max hit taken across all damage channels.
#[inline]
#[must_use]
fn continuous_min_max_hit(calc: &CalcOutput) -> f64 {
    let ele_min = calc
        .fire_max_hit_continuous
        .min(calc.cold_max_hit_continuous)
        .min(calc.lightning_max_hit_continuous);
    let phys_ele_min = calc.phys_max_hit_continuous.min(ele_min);
    let total = if calc.keystones.chaos_inoculation {
        phys_ele_min
    } else {
        phys_ele_min.min(calc.chaos_max_hit_continuous)
    };
    if total.is_finite() {
        total.clamp(0.0, MAX_FINITE_SURVIVAL)
    } else {
        0.0
    }
}

#[inline]
fn continuous_min_ele_max_hit(calc: &CalcOutput) -> f64 {
    let ele = calc
        .fire_max_hit_continuous
        .min(calc.cold_max_hit_continuous)
        .min(calc.lightning_max_hit_continuous);
    if ele.is_finite() {
        ele.clamp(0.0, MAX_FINITE_SURVIVAL)
    } else {
        0.0
    }
}

/// Zero-allocation feasibility penalty computed solely from `CalcOutput` + `StageBudget`.
#[inline]
fn calc_feasibility_penalty(calc: &CalcOutput, budget: &StageBudget) -> f64 {
    let mut penalty = 0.0_f64;

    for res in [calc.fire_res, calc.cold_res, calc.lightning_res] {
        if res < budget.min_ele_res {
            let gap = budget.min_ele_res - res;
            penalty += 2.5 + 0.12 * gap;
        }
    }

    if !calc.keystones.chaos_inoculation && calc.chaos_res < budget.min_chaos_res {
        let gap = budget.min_chaos_res - calc.chaos_res;
        penalty += 2.0 + 0.08 * gap;
    }

    if calc.phys_max_hit_continuous < budget.min_phys_max_hit {
        let ratio = (budget.min_phys_max_hit - calc.phys_max_hit_continuous.max(0.0))
            / budget.min_phys_max_hit.max(1.0);
        penalty += 5.0 + 12.0 * ratio;
    }

    let min_ele_hit = continuous_min_ele_max_hit(calc);
    if min_ele_hit < budget.min_ele_max_hit {
        let ratio = (budget.min_ele_max_hit - min_ele_hit) / budget.min_ele_max_hit.max(1.0);
        penalty += 5.0 + 12.0 * ratio;
    }

    if calc.recovery_per_sec < budget.min_recovery_per_s {
        let ratio = (budget.min_recovery_per_s - calc.recovery_per_sec.max(0.0))
            / budget.min_recovery_per_s.max(1.0);
        penalty += 2.0 * ratio;
    }

    if calc.spirit_unreserved < 0.0 {
        penalty += 6.0 + 0.25 * (-calc.spirit_unreserved);
    }

    if !calc.legality.is_legal() {
        penalty += 6.0 * (calc.legality.len() as f64);
    }

    penalty
}

#[inline]
fn mana_sustain_seconds(calc: &CalcOutput) -> f64 {
    let mana_drain = calc.mana_cost.max(0.0) * calc.speed.max(0.0);
    // Credit the banked Mana Flask charges (full flask at fight start, as in
    // the sim) plus passive flask-charge income, mirroring the flask credit
    // in `score_from_calc_and_sim`. Without this, the sustain penalty rewards
    // arbitrarily slow skills (e.g. cooldown-granting supports) far more than
    // their DPS loss, because drain scales with attack/cast rate.
    let flask_uses_banked = if calc.mana_flask_charges_per_use > 0.0 {
        calc.mana_flask_max_charges.max(0.0) / calc.mana_flask_charges_per_use
    } else {
        0.0
    };
    let banked_mana = flask_uses_banked * calc.mana_flask_recovery.max(0.0);
    let flask_income_per_s = if calc.mana_flask_charges_per_use > 0.0 {
        (calc.flask_charges_per_s.max(0.0) / calc.mana_flask_charges_per_use)
            * calc.mana_flask_recovery.max(0.0)
    } else {
        0.0
    };
    let net_drain = (mana_drain - calc.mana_regen.max(0.0) - flask_income_per_s).max(0.0);
    if net_drain <= 1e-9 {
        f64::INFINITY
    } else {
        (calc.mana.max(0.0) + banked_mana) / net_drain
    }
}

/// Zero-allocation inner-loop scalar objective for Graph-SA.
///
/// Uses continuous [`CalcOutput::smooth_ehp`] and continuous max-hit channels
/// (never PoB2's discontinuous integer `total_ehp`) with logarithmic
/// diminishing-returns softcaps to prevent 1-HP glass-cannon collapse.
#[must_use]
pub fn fast_scalar_score_from_calc(calc: &CalcOutput, budget: &StageBudget) -> f64 {
    let refs = ObjectiveRefs::for_stage(budget.stage);
    let dps = if calc.combined_dps.is_finite() {
        calc.combined_dps.max(0.0)
    } else {
        0.0
    };
    let smooth_ehp = sanitize_smooth_ehp(calc.smooth_ehp);
    let min_max_hit = continuous_min_max_hit(calc);
    let recovery = if calc.recovery_per_sec.is_finite() {
        calc.recovery_per_sec.clamp(0.0, MAX_FINITE_SURVIVAL)
    } else {
        0.0
    };

    // Search-guidance penalties are deliberately softened relative to the
    // hard feasibility gate in `score_from_calc_and_sim`: at full strength
    // (~40 points vs a ~2-point DPS term) SA optimises penalty cliffs —
    // e.g. rejecting every cast-speed node for worsening mana sustain —
    // instead of trading small shortfalls against large DPS gains. The
    // final candidate selection still enforces every floor exactly.
    let mut penalty = 0.08 * calc_feasibility_penalty(calc, budget);
    let sustain_s = mana_sustain_seconds(calc);
    if sustain_s < budget.min_mana_sustain_s {
        let ratio =
            (budget.min_mana_sustain_s - sustain_s.max(0.0)) / budget.min_mana_sustain_s.max(1.0);
        penalty += 0.08 * (4.0 + 8.0 * ratio);
    }
    // Flask-charge sustain (Concoctions): casts consume flask charges, so a
    // build whose charge income cannot sustain full-rate casts past the
    // opening bank stalls long before the sustain floor — the flask-bearing
    // analogue of running out of mana. Penalized symmetrically.
    if let Some(bank_s) = flask_sustain_seconds(calc)
        && bank_s < budget.min_mana_sustain_s
    {
        let ratio =
            (budget.min_mana_sustain_s - bank_s.max(0.0)) / budget.min_mana_sustain_s.max(1.0);
        penalty += 0.08 * (5.0 + 8.0 * ratio);
    }

    post_floor_objective_core(dps, smooth_ehp, min_max_hit, recovery, budget, &refs) - penalty
}

/// Seconds the opening flask-charge bank sustains full-rate casts for
/// flask-consuming skills (Concoctions): `None` when the skill costs no
/// flask charges, `INFINITY` when passive generation alone covers the
/// full-rate charge cost.
#[inline]
fn flask_sustain_seconds(calc: &CalcOutput) -> Option<f64> {
    let cost = calc.flask_charge_cost_per_cast.max(0.0);
    if cost <= 0.0 {
        return None;
    }
    let needed_rate = calc.speed.max(0.0) * cost;
    let income = calc.flask_charges_per_s.max(0.0);
    if needed_rate <= income {
        Some(f64::INFINITY)
    } else {
        Some(calc.mana_flask_max_charges.max(0.0) / (needed_rate - income))
    }
}

/// Score a fully evaluated build across `pob-calc`, `pob-sim`, and the
/// Waystone clear proxy, enforcing all six hard feasibility gates.
#[must_use]
pub fn score_from_calc_and_sim(
    calc: &CalcOutput,
    sim: &SimReport,
    clear: &ClearProxyReport,
    budget: &StageBudget,
) -> EvalSummary {
    let smooth_ehp = sanitize_smooth_ehp(calc.smooth_ehp);
    let min_max_hit = continuous_min_max_hit(calc);
    let min_ele_hit = continuous_min_ele_max_hit(calc);
    let recovery = if calc.recovery_per_sec.is_finite() {
        calc.recovery_per_sec.clamp(0.0, MAX_FINITE_SURVIVAL)
    } else {
        0.0
    };
    let effective_dps = if sim.effective_dps.is_finite() {
        sim.effective_dps.max(0.0)
    } else {
        0.0
    };
    let clear_score = if clear.clear_score.is_finite() {
        clear.clear_score.max(0.0)
    } else {
        0.0
    };

    let mut violations = Vec::new();
    if calc.fire_res < budget.min_ele_res {
        violations.push(format!(
            "Fire resist {:.1}% < {:.1}%",
            calc.fire_res, budget.min_ele_res
        ));
    }
    if calc.cold_res < budget.min_ele_res {
        violations.push(format!(
            "Cold resist {:.1}% < {:.1}%",
            calc.cold_res, budget.min_ele_res
        ));
    }
    if calc.lightning_res < budget.min_ele_res {
        violations.push(format!(
            "Lightning resist {:.1}% < {:.1}%",
            calc.lightning_res, budget.min_ele_res
        ));
    }
    if !calc.keystones.chaos_inoculation && calc.chaos_res < budget.min_chaos_res {
        violations.push(format!(
            "Chaos resist {:.1}% < {:.1}%",
            calc.chaos_res, budget.min_chaos_res
        ));
    }
    if calc.phys_max_hit_continuous < budget.min_phys_max_hit {
        violations.push(format!(
            "Continuous phys max hit {:.0} < {:.0}",
            calc.phys_max_hit_continuous, budget.min_phys_max_hit
        ));
    }
    if min_ele_hit < budget.min_ele_max_hit {
        violations.push(format!(
            "Continuous ele max hit {:.0} < {:.0}",
            min_ele_hit, budget.min_ele_max_hit
        ));
    }
    if calc.spirit_unreserved < 0.0 {
        violations.push(format!(
            "Unreserved spirit {:.1} < 0",
            calc.spirit_unreserved
        ));
    }
    if !calc.legality.is_legal() {
        for violation in calc.legality.iter() {
            if !matches!(violation, LegalityViolation::None) {
                violations.push(format!("Legality violation: {violation:?}"));
            }
        }
    }

    let sustain_s = mana_sustain_seconds(calc);
    let covered_by_flask_or_charm = sim.flask_uses > 0 || sim.charm_procs > 0;
    let mana_sustained =
        !sim.is_oom && (covered_by_flask_or_charm || sustain_s >= budget.min_mana_sustain_s);
    if !mana_sustained {
        if sim.is_oom {
            violations.push(format!(
                "Out of mana during boss sim ({} OOM events)",
                sim.oom_events
            ));
        } else {
            violations.push(format!(
                "Mana sustain {:.1}s < {:.1}s",
                sustain_s, budget.min_mana_sustain_s
            ));
        }
    }

    // A life-cost skill that drains the life pool is the Sanguimancy analogue
    // of going OOM; degen sustainability is a hard legality check in the calc.
    if sim.is_life_depleted {
        violations.push("Life cost could not be sustained during boss sim".to_string());
    }

    // Flask-charge starvation is the Concoction analogue of going OOM: the
    // sim ran casts dry before the fight ended because passive charge
    // generation cannot sustain full-rate throws past the opening bank.
    // Hard gate + steep penalty, symmetric with the mana gate above — a
    // 12s burst on a full flask is not sustained boss DPS.
    let flask_starved = calc.flask_charge_cost_per_cast > 0.0 && sim.flask_starved_casts > 0;
    if flask_starved {
        violations.push(format!(
            "Flask-starved during boss sim ({} casts); charge income cannot sustain full-rate casts",
            sim.flask_starved_casts
        ));
    }

    let mut penalty = calc_feasibility_penalty(calc, budget);
    if sim.is_life_depleted {
        penalty += 8.0;
    }
    if !mana_sustained {
        let ratio = if sim.is_oom {
            1.0
        } else {
            (budget.min_mana_sustain_s - sustain_s.max(0.0)) / budget.min_mana_sustain_s.max(1.0)
        };
        penalty += 5.0 + 8.0 * ratio + 0.5 * f64::from(sim.oom_events.min(10));
    }
    if flask_starved {
        let ratio = flask_sustain_seconds(calc).map_or(1.0, |bank_s| {
            if bank_s.is_infinite() {
                0.0
            } else {
                ((budget.min_mana_sustain_s - bank_s.max(0.0)) / budget.min_mana_sustain_s.max(1.0))
                    .clamp(0.0, 1.0)
            }
        });
        penalty += 5.0 + 8.0 * ratio + 0.5 * f64::from(sim.flask_starved_casts.min(10));
    }

    let refs = ObjectiveRefs::for_stage(budget.stage);
    let clear_term = (1.0 + clear_score / refs.clear).ln();

    let scalar_score = post_floor_objective_core(
        effective_dps,
        smooth_ehp,
        min_max_hit,
        recovery,
        budget,
        &refs,
    ) + 0.25 * clear_term
        - penalty;

    let feasible = violations.is_empty();

    EvalSummary {
        calc: *calc,
        sim: sim.clone(),
        clear: clear.clone(),
        smooth_ehp,
        continuous_min_max_hit: min_max_hit,
        recovery_per_sec: recovery,
        feasible,
        feasibility_violations: violations,
        feasibility_penalty: penalty,
        scalar_score,
        pareto_objectives: [effective_dps, smooth_ehp, clear_score],
    }
}

/// Evaluate a candidate build end-to-end through `pob-calc`, `pob-sim`, and the
/// Waystone clear proxy.
#[must_use]
pub fn evaluate_candidate(
    ir: &GameIr,
    engine: &CalcEngine,
    candidate: &CandidateBuild,
    budget: &StageBudget,
    sim_cfg: &SimConfig,
    scratch: &mut ScratchEval,
) -> EvalSummary {
    let snapshot = engine.prepare_snapshot(ir, &candidate.calc_input);
    let calc = engine.evaluate_tree_delta(ir, &snapshot, &[], &[], scratch);

    let mut profile =
        SimBuildProfile::from_calc_output(&snapshot, &calc, candidate.earned_sources.clone());
    if profile.main_skill.name.is_empty() {
        profile.main_skill.name = if candidate.main_skill_name.is_empty() {
            candidate.main_skill_id.clone()
        } else {
            candidate.main_skill_name.clone()
        };
    }
    profile.main_skill.weapon_set = candidate.calc_input.effective_weapon_set();

    let sim = simulate_boss(&profile, sim_cfg);
    let clear = ClearProxyScorer::score(&profile);
    score_from_calc_and_sim(&calc, &sim, &clear, budget)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{DefenseAxis, NicheKey, OffenseAxis};
    use pob_calc::{
        ActiveSkillInput, ArmourBaseStats, CalcBuildInput, CompiledMod, EquipmentSet, ModType,
        ParsedItem, QuestRewards, StatId, WeaponBaseStats,
    };
    use pob_ir::graph::{ClassInfo, PassiveGraph};
    use pob_ir::schema::GameIr;
    use pob_ir::stat_ids::baseline_stat_names;
    use pob_sim::EarnedSources;

    fn base_calc(dps: f64, smooth_ehp: f64, phys_hit: f64, ele_hit: f64) -> CalcOutput {
        CalcOutput {
            life: 2500.0,
            mana: 800.0,
            energy_shield: 1500.0,
            spirit: 100.0,
            spirit_unreserved: 40.0,
            fire_res: 75.0,
            cold_res: 75.0,
            lightning_res: 75.0,
            chaos_res: 25.0,
            smooth_ehp,
            phys_max_hit_continuous: phys_hit,
            fire_max_hit_continuous: ele_hit,
            cold_max_hit_continuous: ele_hit,
            lightning_max_hit_continuous: ele_hit,
            chaos_max_hit_continuous: ele_hit,
            recovery_per_sec: 300.0,
            combined_dps: dps,
            speed: 3.0,
            mana_cost: 10.0,
            mana_regen: 35.0,
            ..CalcOutput::default()
        }
    }

    fn base_sim(effective_dps: f64, is_oom: bool) -> SimReport {
        SimReport {
            duration_s: 12.0,
            effective_dps,
            is_oom,
            oom_events: if is_oom { 4 } else { 0 },
            ..SimReport::default()
        }
    }

    fn base_clear(score: f64) -> ClearProxyReport {
        ClearProxyReport {
            clear_score: score,
            movement_factor: 1.2,
            coverage_factor: 1.5,
            delay_penalty: 1.0,
        }
    }

    #[test]
    fn objective_rejects_one_hp_glass_cannons() {
        let budget = StageBudget::for_stage(ProgressionStage::Mid);

        let glass_calc = CalcOutput {
            life: 1.0,
            energy_shield: 0.0,
            smooth_ehp: 1.0,
            phys_max_hit_continuous: 1.0,
            fire_max_hit_continuous: 4.0,
            cold_max_hit_continuous: 4.0,
            lightning_max_hit_continuous: 4.0,
            chaos_max_hit_continuous: 1.0,
            combined_dps: 100_000_000.0,
            ..base_calc(100_000_000.0, 1.0, 1.0, 4.0)
        };
        let glass_eval = score_from_calc_and_sim(
            &glass_calc,
            &base_sim(100_000_000.0, false),
            &base_clear(200.0),
            &budget,
        );

        let balanced_calc = base_calc(100_000.0, 35_000.0, 4_500.0, 9_000.0);
        let balanced_eval = score_from_calc_and_sim(
            &balanced_calc,
            &base_sim(100_000.0, false),
            &base_clear(150.0),
            &budget,
        );

        assert!(!glass_eval.feasible);
        assert!(balanced_eval.feasible);
        assert!(
            balanced_eval.scalar_score > glass_eval.scalar_score,
            "balanced {} must beat 1-HP glass cannon {}",
            balanced_eval.scalar_score,
            glass_eval.scalar_score
        );
        assert!(
            fast_scalar_score_from_calc(&balanced_calc, &budget)
                > fast_scalar_score_from_calc(&glass_calc, &budget)
        );
    }

    #[test]
    fn objective_rejects_oom_builds_and_short_mana_sustain() {
        let budget = StageBudget::for_stage(ProgressionStage::Mid);
        let ok_calc = base_calc(80_000.0, 25_000.0, 4_000.0, 8_000.0);

        let oom_eval = score_from_calc_and_sim(
            &ok_calc,
            &base_sim(80_000.0, true),
            &base_clear(140.0),
            &budget,
        );
        assert!(!oom_eval.feasible);

        // Even if 12s sim hasn't hit OOM yet, 30s sustain check catches unsustainable drain.
        let mut short_sustain_calc = ok_calc;
        short_sustain_calc.mana = 200.0;
        short_sustain_calc.mana_cost = 20.0;
        short_sustain_calc.speed = 2.0; // 40/s burn
        short_sustain_calc.mana_regen = 20.0; // net drain 20/s -> 10s < 30s
        let short_eval = score_from_calc_and_sim(
            &short_sustain_calc,
            &base_sim(80_000.0, false),
            &base_clear(140.0),
            &budget,
        );
        assert!(!short_eval.feasible);
        assert!(
            short_eval
                .feasibility_violations
                .iter()
                .any(|v| v.contains("Mana sustain"))
        );
    }

    #[test]
    fn fast_score_credits_banked_flask_mana_and_rejects_slow_cooldown_farming() {
        let budget = StageBudget::for_stage(ProgressionStage::Late);

        // Fast build: drain 200/s vs regen 50/s on an 800 mana pool would
        // sustain only ~5s, but a full banked flask (80 charges / 10 per use
        // x 480 mana) extends sustain past the 30s floor.
        let mut fast = base_calc(40_000.0, 30_000.0, 7_000.0, 16_000.0);
        fast.speed = 2.0;
        fast.mana_cost = 100.0;
        fast.mana_regen = 50.0;
        let no_flask_score = fast_scalar_score_from_calc(&fast, &budget);
        fast.mana_flask_max_charges = 80.0;
        fast.mana_flask_charges_per_use = 10.0;
        fast.mana_flask_recovery = 480.0;
        let flask_score = fast_scalar_score_from_calc(&fast, &budget);
        assert!(
            flask_score > no_flask_score,
            "banked flask mana must credit sustain: {flask_score} vs {no_flask_score}"
        );

        // Cooldown-capped build: 10x less DPS at 0.1 attacks/s (Hourglass-style)
        // must not outscore the fast build merely by dodging mana drain.
        let mut slow = fast;
        slow.combined_dps = 4_000.0;
        slow.speed = 0.1;
        let slow_score = fast_scalar_score_from_calc(&slow, &budget);
        assert!(
            flask_score > slow_score,
            "fast build {flask_score} must beat cooldown-capped twin {slow_score}"
        );
    }

    #[test]
    fn objective_gates_flask_starved_concoction_builds() {
        let budget = StageBudget::for_stage(ProgressionStage::Late);
        let mut calc = base_calc(30_000.0, 30_000.0, 7_000.0, 16_000.0);
        calc.flask_charge_cost_per_cast = 5.0;
        calc.speed = 2.5;
        calc.mana_flask_max_charges = 80.0;
        calc.mana_flask_charges_per_use = 10.0;
        calc.mana_flask_recovery = 480.0;
        calc.flask_charges_per_s = 0.15;

        let mut starved_sim = base_sim(30_000.0, false);
        starved_sim.flask_starved_casts = 4;
        let starved_eval =
            score_from_calc_and_sim(&calc, &starved_sim, &base_clear(140.0), &budget);
        assert!(!starved_eval.feasible);
        assert!(
            starved_eval
                .feasibility_violations
                .iter()
                .any(|v| v.contains("Flask-starved")),
            "violations: {:?}",
            starved_eval.feasibility_violations
        );

        // Fast score mirrors the gate: the 80-charge bank at 2.5 casts/s x 5
        // charges sustains only ~6.5s at 0.15/s income, far under the 30s floor.
        let mut invested = calc;
        let starved_fast = fast_scalar_score_from_calc(&calc, &budget);
        invested.flask_charges_per_s = 12.5; // fully sustained income
        let invested_fast = fast_scalar_score_from_calc(&invested, &budget);
        assert!(
            invested_fast > starved_fast,
            "charge-invested build {invested_fast} must beat starved build {starved_fast}"
        );
    }

    #[test]
    fn objective_is_strictly_monotone_in_smooth_ehp() {
        let budget = StageBudget::for_stage(ProgressionStage::Mid);
        let sim = base_sim(80_000.0, false);
        let clear = base_clear(120.0);

        let mut prev_full = f64::NEG_INFINITY;
        let mut prev_fast = f64::NEG_INFINITY;
        for step in 0..10 {
            let ehp = 1_000.0 + (step as f64) * 5_000.0;
            let calc = base_calc(80_000.0, ehp, 4_000.0, 8_000.0);
            let full = score_from_calc_and_sim(&calc, &sim, &clear, &budget).scalar_score;
            let fast = fast_scalar_score_from_calc(&calc, &budget);
            assert!(full > prev_full, "full score not monotone at step {step}");
            assert!(fast > prev_fast, "fast score not monotone at step {step}");
            prev_full = full;
            prev_fast = fast;
        }
    }

    #[test]
    fn evaluate_candidate_runs_full_calc_and_sim_pipeline() {
        let mut stat_names = vec!["Unknown".to_string()];
        stat_names.extend(baseline_stat_names().iter().map(|s| (*s).to_string()));
        let ir = GameIr {
            pob_version: "0_5".to_string(),
            stat_names,
            tag_strings: Vec::new(),
            mods: Vec::new(),
            tags: Vec::new(),
            passive_graph: PassiveGraph {
                nodes: Vec::new(),
                adjacency: Vec::new(),
                dense_index: Vec::new(),
                classes: vec![ClassInfo {
                    class_id: 10,
                    name: "Shadow".to_string(),
                    base_str: 10,
                    base_dex: 20,
                    base_int: 15,
                    start_node_id: 1,
                    ascendancies: Vec::new(),
                }],
                attribute_pool: Default::default(),
                switch_options: Vec::new(),
            },
            skills: Vec::new(),
            bases: Vec::new(),
            uniques: Vec::new(),
            affixes: Vec::new(),
            runes: Vec::new(),
            mod_templates: vec![],
            granted_skills: vec![],
            ailment_thresholds: vec![],
            patch_constants: Default::default(),
        };

        let mut dagger = ParsedItem::new("Test Dagger");
        dagger.item_type = "Dagger".to_string();
        dagger.base_weapon = Some(WeaponBaseStats {
            phys_min: 40.0,
            phys_max: 80.0,
            crit: 8.0,
            aps: 1.6,
            range: 10.0,
        });

        let mut body = ParsedItem::new("Test Body");
        body.item_type = "Body Armour".to_string();
        body.base_armour = Some(ArmourBaseStats {
            evasion: 600.0,
            energy_shield: 200.0,
            ..Default::default()
        });
        body.global_mods = vec![
            CompiledMod {
                stat: StatId::Life.as_u16(),
                mod_type: ModType::Base,
                value: 1200.0,
                flags: 0,
                keyword_flags: 0,
                tag_offset: 0,
                tag_len: 0,
            },
            CompiledMod {
                stat: StatId::FireResist.as_u16(),
                mod_type: ModType::Base,
                value: 130.0,
                flags: 0,
                keyword_flags: 0,
                tag_offset: 0,
                tag_len: 0,
            },
            CompiledMod {
                stat: StatId::ColdResist.as_u16(),
                mod_type: ModType::Base,
                value: 130.0,
                flags: 0,
                keyword_flags: 0,
                tag_offset: 0,
                tag_len: 0,
            },
            CompiledMod {
                stat: StatId::LightningResist.as_u16(),
                mod_type: ModType::Base,
                value: 130.0,
                flags: 0,
                keyword_flags: 0,
                tag_offset: 0,
                tag_len: 0,
            },
            CompiledMod {
                stat: StatId::ChaosResist.as_u16(),
                mod_type: ModType::Base,
                value: 30.0,
                flags: 0,
                keyword_flags: 0,
                tag_offset: 0,
                tag_len: 0,
            },
        ];

        let mut calc_input = CalcBuildInput::new(80, 10);
        calc_input.quest_rewards = QuestRewards::campaign();
        calc_input.main_skill = ActiveSkillInput::new("BasicAttack", 17);
        calc_input.items = EquipmentSet {
            weapon1: Some(dagger),
            body_armour: Some(body),
            ..EquipmentSet::default()
        };

        let candidate = CandidateBuild {
            id: "test-cand".to_string(),
            stage: ProgressionStage::Mid,
            niche: NicheKey {
                main_skill: "BasicAttack".to_string(),
                class_id: 10,
                ascendancy_id: 0,
                offense: OffenseAxis::HitCrit,
                defense: DefenseAxis::EvasionEs,
            },
            class_id: 10,
            ascendancy_id: 0,
            level: 80,
            main_skill_id: "BasicAttack".to_string(),
            main_skill_name: "Basic Attack".to_string(),
            support_names: Vec::new(),
            ascendancy_nodes: Vec::new(),
            auxiliary_skill_names: Vec::new(),
            shared_nodes: Vec::new(),
            weapon_set1_nodes: Vec::new(),
            weapon_set2_nodes: Vec::new(),
            disconnected: Default::default(),
            highway_pool: Default::default(),
            jewel_radii: Vec::new(),
            affix_picks: Vec::new(),
            unique_names: Vec::new(),
            weapon_base: "Test Dagger".to_string(),
            suffix_tax: Default::default(),
            earned_sources: EarnedSources::default(),
            calc_input,
        };

        let engine = CalcEngine::new();
        let mut scratch = ScratchEval::new();
        let budget = StageBudget::for_stage(ProgressionStage::Mid);
        let eval = evaluate_candidate(
            &ir,
            &engine,
            &candidate,
            &budget,
            &SimConfig::default(),
            &mut scratch,
        );

        assert!(eval.smooth_ehp > 0.0);
        assert!(eval.pareto_objectives[1] > 0.0);
        assert!(eval.pareto_objectives[2] > 0.0);
    }

    #[test]
    fn post_floor_dps_strongly_outweighs_excess_ehp() {
        let mut budget = StageBudget::for_stage(ProgressionStage::Late);
        budget.min_chaos_res = 20.0;

        let tank_calc = base_calc(30_000.0, 120_000.0, 18_000.0, 70_000.0);
        let dps_calc = base_calc(120_000.0, 35_000.0, 7_500.0, 18_000.0);
        let high_dps_calc = base_calc(200_000.0, 32_000.0, 7_000.0, 16_000.0);

        let clear = base_clear(140.0);
        let tank_eval =
            score_from_calc_and_sim(&tank_calc, &base_sim(30_000.0, false), &clear, &budget);
        let dps_eval =
            score_from_calc_and_sim(&dps_calc, &base_sim(120_000.0, false), &clear, &budget);
        let high_dps_eval =
            score_from_calc_and_sim(&high_dps_calc, &base_sim(200_000.0, false), &clear, &budget);

        assert!(tank_eval.feasible && dps_eval.feasible && high_dps_eval.feasible);
        assert!(
            dps_eval.scalar_score > tank_eval.scalar_score,
            "120k post-floor DPS {} must beat 30k DPS / 70k ele hit tank {}",
            dps_eval.scalar_score,
            tank_eval.scalar_score
        );
        assert!(high_dps_eval.scalar_score > dps_eval.scalar_score);
        assert!(
            fast_scalar_score_from_calc(&dps_calc, &budget)
                > fast_scalar_score_from_calc(&tank_calc, &budget)
        );
    }
}
