//! Waystone clear-speed proxy.
//!
//! Mapping is not a single-target DPS check. A build clears fast when it moves
//! quickly, covers a whole pack with area/chaining, and does not spend its life
//! arming traps or winding up slams. This is deliberately a fast, separate
//! heuristic so the optimizer can rank clear speed without running the full
//! boss simulator.

use crate::types::{ClearProxyReport, SimBuildProfile, SkillActionSpec};

/// Fast independent clear-speed heuristic.
#[derive(Debug, Clone, Copy, Default)]
pub struct ClearProxyScorer;

impl ClearProxyScorer {
    /// Score a complete build profile.
    #[must_use]
    pub fn score(profile: &SimBuildProfile) -> ClearProxyReport {
        score_clear(
            &profile.main_skill,
            profile.movement_speed_inc,
            profile.aoe_radius_mult,
            profile.chains_or_pierces,
        )
    }
}

/// Score one skill with explicit movement, area and chaining inputs.
///
/// * `movement_speed_inc` — increased movement speed in percent.
/// * `aoe_radius_mult` — area-of-effect radius multiplier (1.0 = baseline).
/// * `chains_or_pierces` — extra pack targets from chaining or piercing.
#[must_use]
pub fn score_clear(
    main: &SkillActionSpec,
    movement_speed_inc: f64,
    aoe_radius_mult: f64,
    chains_or_pierces: u32,
) -> ClearProxyReport {
    let movement_factor = (1.0 + movement_speed_inc.max(-100.0) / 100.0).clamp(0.25, 4.0);

    // Area scales roughly with the square root of the radius multiplier, while
    // chains/pierces add extra pack targets.
    let area = aoe_radius_mult.max(0.05).sqrt().clamp(0.35, 4.0);
    let chain_factor = 1.0 + 0.18 * f64::from(chains_or_pierces);
    let overlap_factor = (f64::from(main.overlap_count.max(1)))
        .sqrt()
        .clamp(1.0, 3.0);
    let coverage_factor = (area * chain_factor * overlap_factor).clamp(0.2, 12.0);

    // Traps, mines and slams pay their arming/wind-up cost on every pack.
    let setup = main.setup_delay_s.max(0.0);
    let cooldown = main.cooldown_s.max(0.0);
    let trap_penalty = if main.is_trap { 0.75 } else { 1.0 };
    let delay_penalty =
        (1.0 / (1.0 + 1.2 * setup + 0.6 * cooldown)).clamp(0.02, 1.0) * trap_penalty;

    // Faster repeat activations sweep packs more quickly; square-root damping
    // keeps a 10 APS skill from dominating an already-wide clear skill.
    let speed_factor = main.attacks_per_second.max(0.05).sqrt().clamp(0.3, 3.0);

    let clear_score = 100.0 * movement_factor * coverage_factor * delay_penalty * speed_factor;

    ClearProxyReport {
        clear_score,
        movement_factor,
        coverage_factor,
        delay_penalty,
    }
}

#[cfg(test)]
mod tests {
    use super::{ClearProxyScorer, score_clear};
    use crate::types::{SimBuildProfile, SkillActionSpec};

    fn skill(name: &str, tags: &[&str]) -> SkillActionSpec {
        SkillActionSpec {
            name: name.to_string(),
            tags: tags.iter().map(|tag| (*tag).to_string()).collect(),
            attacks_per_second: 1.0,
            mana_cost: 0.0,
            crit_chance: 0.0,
            is_melee: tags.contains(&"Melee"),
            is_trap: tags.contains(&"Trap"),
            is_ambush_capable: false,
            ..SkillActionSpec::default()
        }
    }

    #[test]
    fn fast_high_aoe_build_beats_slow_delayed_trap() {
        let mut fast = skill("Lightning Arrow", &["Attack", "Projectile"]);
        fast.attacks_per_second = 5.0;

        let mut slow = skill("Volcanic Fissure", &["Attack", "Trap", "Slam"]);
        slow.attacks_per_second = 0.8;
        slow.setup_delay_s = 1.4;
        slow.cooldown_s = 2.5;

        let fast_report = score_clear(&fast, 60.0, 2.2, 3);
        let slow_report = score_clear(&slow, -10.0, 1.4, 0);

        assert!(
            fast_report.clear_score > slow_report.clear_score * 5.0,
            "fast {} vs slow {}",
            fast_report.clear_score,
            slow_report.clear_score
        );
        assert!(fast_report.delay_penalty > slow_report.delay_penalty);
        assert!(fast_report.coverage_factor > slow_report.coverage_factor);
    }

    #[test]
    fn movement_speed_increases_clear_score() {
        let main = skill("Sweep", &["Attack", "Melee"]);
        let slow = score_clear(&main, 0.0, 1.0, 0);
        let fast = score_clear(&main, 80.0, 1.0, 0);
        assert!(fast.clear_score > slow.clear_score);
        assert!(fast.movement_factor > slow.movement_factor);
    }

    #[test]
    fn area_and_chaining_increase_coverage() {
        let main = skill("Spark", &["Spell", "Projectile"]);
        let narrow = score_clear(&main, 0.0, 1.0, 0);
        let wide = score_clear(&main, 0.0, 2.5, 4);
        assert!(wide.coverage_factor > narrow.coverage_factor);
        assert!(wide.clear_score > narrow.clear_score);
    }

    #[test]
    fn arming_and_cooldown_apply_a_strict_penalty() {
        let mut main = skill("Hammer Slam", &["Attack", "Melee", "Slam"]);
        let instant = score_clear(&main, 0.0, 1.0, 0);
        main.setup_delay_s = 1.0;
        main.cooldown_s = 2.0;
        let delayed = score_clear(&main, 0.0, 1.0, 0);
        assert!(delayed.delay_penalty < instant.delay_penalty);
        assert!(delayed.clear_score < instant.clear_score);
    }

    #[test]
    fn profile_wrapper_uses_main_skill_and_movement() {
        let main = skill("Tornado Shot", &["Attack", "Projectile"]);
        let profile = SimBuildProfile {
            main_skill: main.clone(),
            max_mana: 100.0,
            mana_regen_per_s: 10.0,
            movement_speed_inc: 40.0,
            aoe_radius_mult: 1.5,
            chains_or_pierces: 2,
            ..SimBuildProfile::default()
        };
        let scored = ClearProxyScorer::score(&profile);
        let direct = score_clear(&main, 40.0, 1.5, 2);
        assert!((scored.clear_score - direct.clear_score).abs() < 1e-12);
    }
}
