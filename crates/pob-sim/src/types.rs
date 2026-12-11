//! Shared data types for `pob-sim` discrete-event boss simulation,
//! Producer -> Consumer cadence analysis, Waystone clear proxy, and
//! the modular Day-0 1.0.0 Shadow mechanics overlay.

use pob_calc::pipeline::{IgniteApplication, ManaRemnants};
use serde::{Deserialize, Serialize};

/// Combat resources produced and consumed across a skill rotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CombatResource {
    Stealth,
    Darkness,
    Impale,
    Mark,
    Corpse,
    Freeze,
    Electrocute,
    PowerCharge,
    FrenzyCharge,
    EnduranceCharge,
    Immobilise,
    Combo,
    MetaEnergy,
}

/// Earned sources proving that buffs, debuffs, and Shadow mechanics are actually
/// produced by an equipped skill, passive, or unique (Hard Boundary #4).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EarnedSources {
    pub produces_stealth: bool,
    pub has_shroud: bool,
    pub has_bloodstalker: bool,
    pub produces_darkness: bool,
    pub has_dark_fortune: bool,
    pub has_impale_on_engulf: bool,
    pub produces_shades: bool,
    pub has_eclipse: bool,
    pub has_null_trap: bool,
    pub has_engulf_in_darkness: bool,
    pub has_assassins_mark: bool,
    /// Sniper's Mark equipped (enemy takes extra critical damage; consumed on crit for a Frenzy Charge).
    pub has_snipers_mark: bool,
    pub has_despair: bool,
    pub wither_stacks_per_hit: u32,
    pub max_wither_stacks: u32,
    pub armour_break_per_hit: f64,
    pub shock_chance: f64,
    pub shock_magnitude: f64,
    pub immobilise_buildup_per_hit: f64,
    pub has_garukhans_resolve: bool,
    /// Critical Weakness stacks inflicted per hit (0 = unearned).
    /// Each stack grants +0.5% flat final critical strike chance.
    pub critical_weakness_per_hit: u32,
    /// Maximum Critical Weakness stacks (0 defaults to 20 when earned).
    pub max_critical_weakness_stacks: u32,
}

/// Individually toggleable feature flags for the Day-0 1.0.0 Shadow overlay
/// (Hard Boundary #5: disable each feature cleanly once upstream PoB2 merges it).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShadowOverlayConfig {
    pub enabled: bool,
    pub stealth_enabled: bool,
    pub darkness_enabled: bool,
    pub shades_enabled: bool,
    pub eclipse_enabled: bool,
    pub null_trap_engulf_enabled: bool,
    pub immobilise_enabled: bool,
    pub strict_single_hit: bool,
    /// Perturbation multiplier for Darkness generation/uptime (1.0 = baseline, 0.5 = 50% audit).
    pub darkness_uptime_scale: f64,
    /// Perturbation multiplier for Shade uptime/mimicry (1.0 = baseline, 0.5 = 50% audit).
    pub shade_uptime_scale: f64,
    pub max_darkness: f64,
    pub max_shades: u32,
    pub shade_duration_s: f64,
    pub eclipse_duration_s: f64,
    pub eclipse_cooldown_s: f64,
    pub max_null_traps: usize,
    pub null_trap_arm_time_s: f64,
}

impl Default for ShadowOverlayConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            stealth_enabled: true,
            darkness_enabled: true,
            shades_enabled: true,
            eclipse_enabled: true,
            null_trap_engulf_enabled: true,
            immobilise_enabled: true,
            strict_single_hit: false,
            darkness_uptime_scale: 1.0,
            shade_uptime_scale: 1.0,
            max_darkness: 100.0,
            max_shades: 3,
            shade_duration_s: 6.0,
            eclipse_duration_s: 4.0,
            eclipse_cooldown_s: 10.0,
            max_null_traps: 5,
            null_trap_arm_time_s: 0.40,
        }
    }
}

/// Context passed into `ShadowOverlay::on_action` on each simulated skill activation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShadowActionContext {
    pub time_s: f64,
    pub base_hit_damage: f64,
    pub is_melee_hit: bool,
    pub is_ambush_capable: bool,
    pub is_trap_throw: bool,
    pub is_engulf_trigger: bool,
}

/// Effects returned by `ShadowOverlay::on_action` for a single action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShadowActionEffects {
    pub triggered_ambush: bool,
    pub hit_damage_mult: f64,
    pub bonus_crit_chance: f64,
    pub darkness_consumed: f64,
    pub shade_mimic_damage: f64,
    pub trap_detonation_damage: f64,
    pub traps_detonated: u32,
    pub bonus_impales: u32,
}

impl Default for ShadowActionEffects {
    fn default() -> Self {
        Self {
            triggered_ambush: false,
            hit_damage_mult: 1.0,
            bonus_crit_chance: 0.0,
            darkness_consumed: 0.0,
            shade_mimic_damage: 0.0,
            trap_detonation_damage: 0.0,
            traps_detonated: 0,
            bonus_impales: 0,
        }
    }
}

/// A single active or auxiliary skill in a build's simulated combat rotation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkillActionSpec {
    pub name: String,
    pub is_main_skill: bool,
    pub is_melee: bool,
    pub is_trap: bool,
    pub is_ambush_capable: bool,
    pub is_engulf_trigger: bool,
    pub attacks_per_second: f64,
    pub mana_cost: f64,
    /// Mana Flask charges consumed per cast (Concoction throws; 0 otherwise).
    pub flask_charge_cost: f64,
    /// Damage `more` multiplier while a mana threshold is met (1.0 = none).
    #[serde(default)]
    pub mana_threshold_more: f64,
    /// Fraction of maximum mana required for the threshold multiplier.
    #[serde(default)]
    pub mana_threshold_fraction: f64,
    pub cooldown_s: f64,
    pub setup_delay_s: f64,
    pub overlap_count: u32,
    pub pre_mitigation_phys_hit: f64,
    pub pre_mitigation_chaos_hit: f64,
    pub pre_mitigation_ele_hit: f64,
    pub post_mitigation_hit_damage: f64,
    pub hit_chance: f64,
    pub crit_chance: f64,
    /// True when `crit_chance` already includes final adjustments (Bifurcated /
    /// Inevitable) from `pob-calc`; the simulator must not re-apply them.
    pub crit_chance_is_final: bool,
    pub crit_multiplier: f64,
    pub poison_chance: f64,
    pub poison_duration_s: f64,
    pub poison_magnitude_mult: f64,
    pub poison_max_stacks: usize,
    pub bleed_chance: f64,
    pub bleed_duration_s: f64,
    pub impale_chance: f64,
    pub impale_max_stacks: u32,
    pub weapon_set: u8,
    pub tags: Vec<String>,
    pub produces: Vec<CombatResource>,
    pub consumes: Vec<CombatResource>,
}

impl SkillActionSpec {
    /// Total pre-mitigation hit damage across physical, chaos, and elemental channels.
    #[must_use]
    pub fn total_pre_mitigation_hit(&self) -> f64 {
        self.pre_mitigation_phys_hit.max(0.0)
            + self.pre_mitigation_chaos_hit.max(0.0)
            + self.pre_mitigation_ele_hit.max(0.0)
    }

    /// Pre-mitigation physical + chaos hit damage that contributes to PoE 2 Poison.
    #[must_use]
    pub fn poison_source_hit(&self) -> f64 {
        self.pre_mitigation_phys_hit.max(0.0) + self.pre_mitigation_chaos_hit.max(0.0)
    }

    /// Post-mitigation hit damage when present (PoB-calced profiles), else the
    /// total pre-mitigation hit (synthetic specs). Used for damage so calc-derived
    /// builds are not re-mitigated against the simulator's divergent boss numbers.
    #[must_use]
    pub fn mitigated_base_hit(&self) -> f64 {
        if self.post_mitigation_hit_damage > 0.0 {
            self.post_mitigation_hit_damage.max(0.0)
        } else {
            self.total_pre_mitigation_hit()
        }
    }

    /// Base hit damage used for sheet comparisons and fallback when pre-mitigation
    /// damage channels are zero.
    #[must_use]
    pub fn effective_base_hit(&self) -> f64 {
        let pre = self.total_pre_mitigation_hit();
        if pre > 0.0 {
            pre
        } else {
            self.post_mitigation_hit_damage.max(0.0)
        }
    }
}

impl Default for SkillActionSpec {
    fn default() -> Self {
        Self {
            name: "Default Attack".to_string(),
            is_main_skill: true,
            is_melee: true,
            is_trap: false,
            is_ambush_capable: true,
            is_engulf_trigger: false,
            attacks_per_second: 1.5,
            mana_cost: 10.0,
            mana_threshold_more: 1.0,
            mana_threshold_fraction: 0.0,
            flask_charge_cost: 0.0,
            cooldown_s: 0.0,
            setup_delay_s: 0.0,
            overlap_count: 1,
            pre_mitigation_phys_hit: 100.0,
            pre_mitigation_chaos_hit: 0.0,
            pre_mitigation_ele_hit: 0.0,
            post_mitigation_hit_damage: 100.0,
            hit_chance: 1.0,
            crit_chance: 0.10,
            crit_chance_is_final: false,
            crit_multiplier: 2.0,
            poison_chance: 0.0,
            poison_duration_s: 4.0,
            poison_magnitude_mult: 1.0,
            poison_max_stacks: 1,
            bleed_chance: 0.0,
            bleed_duration_s: 5.0,
            impale_chance: 0.0,
            impale_max_stacks: 20,
            weapon_set: 1,
            tags: Vec::new(),
            produces: Vec::new(),
            consumes: Vec::new(),
        }
    }
}

/// Complete combat profile evaluated by the discrete-event boss simulator and clear proxy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimBuildProfile {
    pub main_skill: SkillActionSpec,
    pub auxiliary_skills: Vec<SkillActionSpec>,
    pub max_mana: f64,
    pub mana_regen_per_s: f64,
    /// Ignite inflicted by the main skill.
    #[serde(default)]
    pub ignite: IgniteApplication,
    /// Recovery earned by critically hitting a target with an elemental ailment.
    #[serde(default)]
    pub mana_remnants: Option<ManaRemnants>,
    pub movement_speed_inc: f64,
    pub aoe_radius_mult: f64,
    pub chains_or_pierces: u32,
    pub earned_sources: EarnedSources,
    pub weapon_swap_time_s: f64,
    /// Optional mana flask maximum charges (0.0 disables flask automation).
    pub mana_flask_max_charges: f64,
    /// Charges consumed per mana flask use.
    pub mana_flask_charges_per_use: f64,
    /// Flat mana restored per mana flask use.
    pub mana_flask_recovery: f64,
    /// Passive flask charge generation per second during boss combat.
    pub flask_charges_per_s: f64,
    /// Optional utility/mana charm cooldown in seconds (0.0 disables charm procs).
    pub charm_cooldown_s: f64,
    /// Mana restored when the charm triggers off cooldown.
    pub charm_mana_recovery: f64,
    /// Passive Meta Skill energy accumulated per second.
    pub meta_energy_per_s: f64,
    /// Duration of the mana flask effect, in seconds.
    #[serde(default)]
    pub mana_flask_duration_s: f64,
    /// Fraction of mana-flask recovery applied instantly.
    #[serde(default)]
    pub mana_flask_instant_fraction: f64,
    /// Maximum life (0 disables life simulation).
    #[serde(default)]
    pub max_life: f64,
    /// Life paid per main-skill cast (Sanguimancy and similar).
    #[serde(default)]
    pub life_cost_per_cast: f64,
    /// Net life recovery per second after degens (no ES regeneration).
    #[serde(default)]
    pub life_recovery_per_s: f64,
    /// Life lost per second to degens, reported separately from recovery.
    #[serde(default)]
    pub life_degen_per_s: f64,
}

impl Default for SimBuildProfile {
    fn default() -> Self {
        Self {
            main_skill: SkillActionSpec::default(),
            auxiliary_skills: Vec::new(),
            max_mana: 400.0,
            mana_regen_per_s: 30.0,
            ignite: IgniteApplication::default(),
            mana_remnants: None,
            movement_speed_inc: 25.0,
            aoe_radius_mult: 1.0,
            chains_or_pierces: 0,
            earned_sources: EarnedSources::default(),
            weapon_swap_time_s: 0.25,
            mana_flask_max_charges: 0.0,
            mana_flask_charges_per_use: 10.0,
            mana_flask_recovery: 0.0,
            flask_charges_per_s: 0.0,
            charm_cooldown_s: 0.0,
            charm_mana_recovery: 0.0,
            meta_energy_per_s: 0.0,
            mana_flask_duration_s: 0.0,
            mana_flask_instant_fraction: 0.0,
            max_life: 0.0,
            life_cost_per_cast: 0.0,
            life_recovery_per_s: 0.0,
            life_degen_per_s: 0.0,
        }
    }
}

/// Kiting or boss phase-pause window during which the player cannot land new hits.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DowntimeWindow {
    pub start_s: f64,
    pub end_s: f64,
}

/// Configuration for the 12-second discrete-event Pinnacle Boss simulator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimConfig {
    pub duration_s: f64,
    pub tick_s: f64,
    pub seed: u64,
    pub boss_level: u32,
    pub boss_armour: f64,
    pub boss_chaos_res: f64,
    pub boss_ele_res: f64,
    pub boss_immobilise_threshold: f64,
    pub boss_immobilise_consumption_mult: f64,
    pub downtime_windows: Vec<DowntimeWindow>,
    pub inevitable_crit: bool,
    pub bifurcated_crit: bool,
    pub strict_single_hit: bool,
    pub shadow_overlay: ShadowOverlayConfig,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            duration_s: 12.0,
            tick_s: 0.05,
            seed: 42,
            boss_level: 82,
            boss_armour: 8063.0,
            boss_chaos_res: 0.0,
            boss_ele_res: 50.0,
            boss_immobilise_threshold: 100.0,
            boss_immobilise_consumption_mult: 3.0,
            downtime_windows: Vec::new(),
            inevitable_crit: false,
            bifurcated_crit: false,
            strict_single_hit: false,
            shadow_overlay: ShadowOverlayConfig::default(),
        }
    }
}

/// A node in the Producer -> Consumer cadence graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CadenceNode {
    /// Display name of the skill.
    pub name: String,
    /// Whether this is the build's main damage skill.
    pub is_main: bool,
    /// Weapon set index (1 or 2).
    pub weapon_set: u8,
    /// Resources this skill produces when it lands.
    pub produces: Vec<CombatResource>,
    /// Resources this skill consumes.
    pub consumes: Vec<CombatResource>,
    /// Consumed resources that have no producer anywhere on the build.
    pub blocked_consumes: Vec<CombatResource>,
    /// Sustained activation interval before setup/rotation overhead.
    pub activation_interval_s: f64,
    /// Arming / throw / wind-up delay before the hit lands.
    pub setup_delay_s: f64,
    /// Skill cooldown in seconds (0 = none).
    pub cooldown_s: f64,
    /// Time the player is occupied per activation (cast + setup).
    pub occupancy_s: f64,
    /// Rotation-adjusted interval between effective hits.
    pub effective_interval_s: f64,
    /// Raw sheet DPS before cadence/setup/cooldown penalties.
    pub raw_sheet_dps: f64,
    /// Rotation-adjusted DPS for this node.
    pub effective_dps: f64,
}

/// Directed Producer -> Consumer edge in a skill rotation graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProducerConsumerEdge {
    /// Producer node index in [`CadenceGraph::nodes`].
    pub producer: usize,
    /// Consumer node index in [`CadenceGraph::nodes`].
    pub consumer: usize,
    /// Display name of the producer skill.
    pub producer_skill: String,
    /// Display name of the consumer skill.
    pub consumer_skill: String,
    /// Resource flowing along the edge.
    pub resource: CombatResource,
}

/// Summary of the Producer -> Consumer cadence analysis.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CadenceGraph {
    pub nodes: Vec<CadenceNode>,
    pub edges: Vec<ProducerConsumerEdge>,
    pub missing_producers: Vec<CombatResource>,
    pub effective_cycle_time_s: f64,
    pub cadence_efficiency: f64,
}

/// Output metrics from the 12-second discrete-event boss simulation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SimReport {
    pub duration_s: f64,
    pub effective_dps: f64,
    pub sheet_dps: f64,
    pub cadence_efficiency: f64,
    pub total_damage: f64,
    pub hit_damage_total: f64,
    pub poison_damage_total: f64,
    pub bleed_damage_total: f64,
    #[serde(default)]
    pub ignite_damage_total: f64,
    #[serde(default)]
    pub mana_remnants_collected: u32,
    pub impale_damage_total: f64,
    pub overlay_bonus_damage_total: f64,
    pub casts_attempted: u32,
    pub casts_completed: u32,
    pub hits_landed: u32,
    pub crits_landed: u32,
    pub oom_events: u32,
    pub is_oom: bool,
    /// The main skill's life cost could not be paid from the life pool.
    #[serde(default)]
    pub is_life_depleted: bool,
    /// Lowest life observed during the fight.
    #[serde(default)]
    pub min_life_observed: f64,
    pub min_mana_observed: f64,
    pub peak_poison_dps: f64,
    pub average_active_poison_stacks: f64,
    pub ambush_count: u32,
    pub immobilise_triggers: u32,
    pub total_darkness_consumed: f64,
    pub trap_detonations: u32,
    pub weapon_swaps: u32,
    pub flask_uses: u32,
    /// Casts delayed because the Mana Flask charge pool was insufficient.
    pub flask_starved_casts: u32,
    /// Lowest Mana Flask charge pool observed during the fight.
    pub min_flask_charges_observed: f64,
    /// Total Mana Flask charges consumed by flask-cost skills.
    pub flask_charges_consumed: f64,
    pub charm_procs: u32,
    pub meta_triggers: u32,
    pub combo_finisher_triggers: u32,
    pub active_debuffs_used: Vec<String>,
    pub cadence: CadenceGraph,
}

/// Fast separate heuristic scoring Waystone pack-clear speed.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ClearProxyReport {
    pub clear_score: f64,
    pub movement_factor: f64,
    pub coverage_factor: f64,
    pub delay_penalty: f64,
}
