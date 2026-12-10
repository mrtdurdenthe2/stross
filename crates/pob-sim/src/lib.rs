#![deny(clippy::all)]

//! Discrete-event Pinnacle Boss simulator, Producer -> Consumer cadence graph,
//! Top-N crit-fished Poison tracker, Waystone clear proxy, and modular
//! Day-0 1.0.0 Shadow mechanics overlay for `poe2-forge`.

pub mod cadence;
pub mod clear;
pub mod engine;
pub mod poison;
pub mod shadow_overlay;
pub mod types;

pub use cadence::{
    UNSATISFIED_CONSUMER_PENALTY, earned_resources, expected_crit_multiplier, infer_resources,
};
pub use clear::{ClearProxyScorer, score_clear};
pub use engine::{
    ASSASSINS_MARK_CRIT_CHANCE_BONUS, ASSASSINS_MARK_CRIT_MULT_BONUS, BossSimulator,
    COMBO_FINISHER_THRESHOLD, CRITICAL_WEAKNESS_CRIT_PER_STACK, CRITICAL_WEAKNESS_DURATION_S,
    DEFAULT_MAX_CRITICAL_WEAKNESS_STACKS, DESPAIR_CHAOS_RES_REDUCTION, MAX_IMPALE_STACKS,
    META_ENERGY_TRIGGER_THRESHOLD, PINNACLE_BOSS_MONSTER_POWER, armour_mitigation,
    effective_crit_chance, from_calc_output, profile_from_calc_output, simulate, simulate_boss,
    simulate_build,
};
pub use poison::{PoisonInstance, PoisonTracker};
pub use shadow_overlay::{
    AMBUSH_CRIT_BONUS, BLOODSTALKER_CRIT_BONUS, BLOODSTALKER_RECHARGE_S, DARK_FORTUNE_REGEN_PER_S,
    DARKNESS_MORE_PER_STACK, ENGULF_DARKNESS_GAIN, IMMOBILISE_EXPLOSION_MULT, SHADE_MIMIC_MULT,
    SHROUD_RECHARGE_S, ShadowOverlay, TRAP_ESCALATION_STEP,
};
pub use types::{
    CadenceGraph, CadenceNode, ClearProxyReport, CombatResource, DowntimeWindow, EarnedSources,
    ProducerConsumerEdge, ShadowActionContext, ShadowActionEffects, ShadowOverlayConfig,
    SimBuildProfile, SimConfig, SimReport, SkillActionSpec,
};

/// Return the crate name.
#[must_use]
pub fn crate_name() -> &'static str {
    "pob-sim"
}
