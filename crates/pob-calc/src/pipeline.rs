//! Deterministic PoE 2 calculation pipeline.
//!
//! The pass order mirrors PoB2:
//! 1. local weapon/armour resolution,
//! 2. attributes and legality,
//! 3. defences,
//! 4. dynamic per-stat modifiers,
//! 5. offence,
//! 6. ailments and secondary damage.

use pob_ir::schema::{PatchConstantsIr, SkillIr, SkillLevelIr, StatSetIr};
use pob_ir::{CompiledMod, GameIr, GrantedSkillSource, KeywordFlags, ModFlags, ModType, StatId};

use crate::crit::{
    bifurcated_crit_chance_with_cap, pob2_bifurcated_double_crit_fraction,
    pob2_inevitable_bonus_with_penalty,
};
use crate::input::{ActiveSkillInput, CalcBuildInput, EnemyConfig, FlaskKind, QuestRewards};
use crate::legality::{
    GemAttributeReq, ItemRequirement, KeystoneState, LegalityReport, LegalityViolation,
    get_gem_stat_requirement, validate_affix_counts, validate_attribute_requirements,
    validate_charms, validate_gem_attribute_requirements, validate_item_loadout, validate_skills,
    validate_spirit,
};
use crate::mod_db::{
    ConditionTable, DenseSnapshot, DynamicMod, EvalContext, ModApplier, ModDb, ModDbArrays,
    ModDisposition, MultiplierTable, ResourcePools, ScratchEval, SkillTypes, lua_round,
    lua_round_dec, lua_trunc, tag_string_id,
};
use crate::weapon::{
    DamageType, EquipmentSet, GearDefences, ItemSlot, WeaponSetResolution, is_local_armour_stat,
    is_local_weapon_stat, resolve_equipment_for_set,
};

const BASE_CRIT_MULTIPLIER: f64 = 100.0;
const SKILL_DAMAGE_MORE_STATS: [StatId; 7] = [
    StatId::Damage,
    StatId::PhysicalDamage,
    StatId::LightningDamage,
    StatId::ColdDamage,
    StatId::FireDamage,
    StatId::ChaosDamage,
    StatId::ElementalDamage,
];
const BASE_EVASION: f64 = 7.0;
const ACCURACY_PER_DEX: f64 = 6.0;
const LIFE_PER_LEVEL: f64 = 12.0;
const LIFE_LEVEL_OFFSET: f64 = 16.0;
const MANA_PER_LEVEL: f64 = 4.0;
const MANA_LEVEL_OFFSET: f64 = 30.0;
const ACCURACY_PER_LEVEL: f64 = 6.0;
const RESIST_PENALTY: f64 = -60.0;
const ARMOUR_RATIO: f64 = 10.0;
const MAX_RESIST: f64 = 90.0;
const RESIST_FLOOR: f64 = -200.0;
const BLOCK_CAP: f64 = 90.0;
const DEFLECT_CHANCE_CAP: f64 = 95.0;
const DEFLECT_EFFECT_BASE: f64 = 40.0;
const EVADE_CHANCE_CAP: f64 = 95.0;
const MAX_DELTA_DYNAMIC: usize = 32;
/// PoB2 `data.misc.EnemyPhysicalDamageReductionCap` (monster constant).
const ENEMY_PHYS_REDUCTION_CAP: f64 = 75.0;
/// PoB2 `data.misc.NegArmourDmgBonusCap`.
const NEG_ARMOUR_DAMAGE_BONUS_CAP: f64 = 100.0;
/// PoB2 `data.misc.ServerTickRate` (30.3030... ticks per second).
const SERVER_TICK_RATE: f64 = 1.0 / 0.033;
/// PoB2 `Data.lua` unarmed base attack rate.
const UNARMED_ATTACK_RATE: f64 = 1.65;
/// PoB2 `Data/Misc.lua` `unarmed_base_critical_strike_chance / 100`.
const UNARMED_CRIT_CHANCE: f64 = 5.0;
/// Natural maximum level of granted skill gems (PoB2 `naturalMaxLevel`).
const GRANTED_SKILL_MAX_LEVEL: u16 = 20;

/// Default maximum charge capacity in PoE 2 `Data/Misc.lua`.
const BASE_MAX_CHARGES: f64 = 3.0;
/// SkillType enum IDs from `vendor/PathOfBuilding-PoE2/src/Data/Global.lua`.
const SKILL_TYPE_HAS_RESERVATION: u16 = 12;
const SKILL_TYPE_RESERVATION_BECOMES_COST: u16 = 13;
const SKILL_TYPE_AURA: u16 = 39;
const SKILL_TYPE_MARK: u16 = 99;

/// Aggregated enemy debuffs applied by active curses and marks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnemyDebuffs {
    /// Additive enemy resistance delta per [`DamageType`].
    pub res_delta: [f64; 5],
    /// Enemy armour ignored (`IgnoreArmour` BASE, e.g. Vulnerability).
    pub ignore_armour: f64,
    /// Additive extra critical damage taken by enemy (`SelfCritMultiplier` BASE, e.g. Sniper's Mark).
    pub self_crit_mult_base: f64,
    /// Increased extra critical damage taken by enemy (`SelfCritMultiplier` INC).
    pub self_crit_mult_inc: f64,
    /// Increased damage taken per [`DamageType`].
    pub damage_taken_inc: [f64; 5],
    /// More damage taken per [`DamageType`].
    pub damage_taken_more: [f64; 5],
}

impl Default for EnemyDebuffs {
    fn default() -> Self {
        Self {
            res_delta: [0.0; 5],
            ignore_armour: 0.0,
            self_crit_mult_base: 0.0,
            self_crit_mult_inc: 0.0,
            damage_taken_inc: [0.0; 5],
            damage_taken_more: [1.0; 5],
        }
    }
}

/// Opt-in charge toggles captured on the snapshot for zero-alloc tree deltas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ChargeOptInFlags {
    pub use_power_charges: bool,
    pub use_frenzy_charges: bool,
    pub use_endurance_charges: bool,
    pub power_override: Option<u32>,
    pub frenzy_override: Option<u32>,
    pub endurance_override: Option<u32>,
}

/// Interned `tag_strings` indices used when refreshing dynamic multipliers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChargeMultiplierIds {
    pub power: u32,
    pub power_max: u32,
    pub removable_power: u32,
    pub frenzy: u32,
    pub removable_frenzy: u32,
    pub endurance: u32,
    pub removable_endurance: u32,
    pub total: u32,
    pub removable_total: u32,
    pub extra_consumable_power: u32,
    pub excess_hit_chance: u32,
    pub use_power_cond: u32,
    pub use_frenzy_cond: u32,
    pub use_endurance_cond: u32,
}

impl Default for ChargeMultiplierIds {
    fn default() -> Self {
        Self {
            power: u32::MAX,
            power_max: u32::MAX,
            removable_power: u32::MAX,
            frenzy: u32::MAX,
            removable_frenzy: u32::MAX,
            endurance: u32::MAX,
            removable_endurance: u32::MAX,
            total: u32::MAX,
            removable_total: u32::MAX,
            extra_consumable_power: u32::MAX,
            excess_hit_chance: u32::MAX,
            use_power_cond: u32::MAX,
            use_frenzy_cond: u32::MAX,
            use_endurance_cond: u32::MAX,
        }
    }
}

impl ChargeMultiplierIds {
    fn from_ir(ir: &GameIr) -> Self {
        let lookup = |name: &str| tag_string_id(ir, name).unwrap_or(u32::MAX);
        Self {
            power: lookup("PowerCharge"),
            power_max: lookup("PowerChargeMax"),
            removable_power: lookup("RemovablePowerCharge"),
            frenzy: lookup("FrenzyCharge"),
            removable_frenzy: lookup("RemovableFrenzyCharge"),
            endurance: lookup("EnduranceCharge"),
            removable_endurance: lookup("RemovableEnduranceCharge"),
            total: lookup("TotalCharges"),
            removable_total: lookup("RemovableTotalCharges"),
            extra_consumable_power: lookup("ExtraConsumablePowerCharges"),
            excess_hit_chance: lookup("ExcessHitChance"),
            use_power_cond: lookup("Condition:UsePowerCharges"),
            use_frenzy_cond: lookup("Condition:UseFrenzyCharges"),
            use_endurance_cond: lookup("Condition:UseEnduranceCharges"),
        }
    }
}

/// A resolved main skill.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SkillSnapshot {
    /// Display name.
    pub name: String,
    /// Base critical strike chance for spells (attacks use the weapon).
    pub base_crit: f64,
    /// Attack speed multiplier in percent.
    pub attack_speed_multiplier: f64,
    /// Damage multiplier (`baseMultiplier`) as a ratio.
    pub damage_multiplier: f64,
    /// Cast time for spells.
    pub cast_time: f64,
    /// Mana cost.
    pub mana_cost: f64,
    /// Spirit reservation.
    pub spirit_cost: f64,
    /// Gem level used.
    pub level: u16,
    /// Required character level.
    pub req_level: u16,
    /// Flat added minimum damage per type.
    pub base_min: [f64; 5],
    /// Flat added maximum damage per type.
    pub base_max: [f64; 5],
    /// Conversion percentages `[from][to]`.
    pub conversion: [[f64; 5]; 5],
    /// Gain-as-extra percentages `[from][to]`.
    pub gain: [[f64; 5]; 5],
    /// Whether the skill is an attack.
    pub is_attack: bool,
    /// Whether the skill is melee.
    pub is_melee: bool,
    /// Whether the skill is a projectile.
    pub is_projectile: bool,
    /// Whether the skill is a spell.
    pub is_spell: bool,
    /// Whether the skill is a trap.
    pub is_trap: bool,
    /// Whether this stat set deals area damage.
    pub is_area: bool,
    /// Whether the skill deals a hit.
    pub is_hit: bool,
    /// Whether the skill always hits.
    pub cannot_be_evaded: bool,
    /// Whether the skill can cull enemies.
    pub can_cull: bool,
    /// Whether the skill displays average damage instead of DPS.
    pub show_average: bool,
    /// Cooldown in seconds (from active skill or support gem).
    pub cooldown: f64,
    /// Stored cooldown uses (`<= 1` snaps cooldown to server ticks).
    pub stored_uses: u16,
    /// Hit time multiplier relative to attack/cast time (`0.0` = `1.0`).
    pub hit_time_multiplier: f64,
    /// Minimum channel time in seconds (`0.0` if none).
    pub min_channel_time: f64,
    /// Whether the skill exclusively requires Unarmed (`weapon_types == ["None"]`).
    pub is_unarmed_only: bool,
    /// Whether the skill is triggered.
    pub is_triggered: bool,
    /// Whether the skill is a mine.
    pub is_mine: bool,
    /// PoE2 skill type ids.
    pub skill_types: Vec<u16>,
    /// Keyword flags derived from gem tags.
    pub keyword_flags: KeywordFlags,
}

/// A prepared, immutable calculation snapshot.
#[derive(Debug, Clone)]
pub struct CalcSnapshot {
    /// Dense modifier state.
    pub dense: DenseSnapshot,
    /// Enemy condition table (`ActorCondition` with `actor = "enemy"`).
    pub enemy_conditions: ConditionTable,
    /// Evaluation context.
    pub ctx: EvalContext,
    /// Enemy configuration.
    pub enemy: EnemyConfig,
    /// Base ailment threshold for the configured enemy level.
    pub enemy_ailment_threshold: f64,
    /// Mana remnant pickup from an enabled auxiliary skill.
    pub mana_remnants: Option<ManaRemnants>,
    /// Weapon sets.
    pub weapons: [WeaponSetResolution; 2],
    /// Gear defences.
    pub gear: GearDefences,
    /// Main skill.
    pub skill: SkillSnapshot,
    /// Static MORE products from the main skill and its supports, before
    /// PoB's separate skill-list/character-list rounding.
    pub skill_damage_more: [f64; 7],
    /// Character level.
    pub level: u32,
    /// Class id.
    pub class_id: u32,
    /// Ascendancy id.
    pub ascendancy_id: u32,
    /// Item requirements for dynamic attribute legality.
    pub item_requirements: Vec<ItemRequirement>,
    /// Support tier and lineage flags.
    pub supports: Vec<(u16, bool)>,
    /// Product of support-gem mana cost multipliers.
    pub support_mana_multiplier: f64,
    /// Patch constants extracted from PoB2 data.
    pub patch: PatchConstantsIr,
    /// Persistent spirit reserved by weapon-set 1 bound skills.
    pub persistent_spirit_ws1: f64,
    /// Persistent spirit reserved by weapon-set 2 bound skills.
    pub persistent_spirit_ws2: f64,
    /// Spirit reserved by enabled `auxiliary_skills` (heralds, spirit buffs, etc.).
    pub auxiliary_spirit_reserved: f64,
    /// Sustained life recovery per second from active life flasks.
    pub active_life_flask_recovery_per_sec: f64,
    /// Equipped Mana Flask capacity / use cost / recovery / passive generation.
    pub mana_flask_max_charges: f64,
    pub mana_flask_charges_per_use: f64,
    pub mana_flask_recovery: f64,
    /// Duration of the equipped mana flask effect, in seconds.
    pub mana_flask_duration: f64,
    /// Fraction of mana-flask recovery applied instantly.
    pub mana_flask_instant_fraction: f64,
    pub flask_charges_per_s_base: f64,
    /// Active enemy curse/mark debuffs resolved from `auxiliary_skills`.
    pub enemy_debuffs: EnemyDebuffs,
    /// Whether `IgnoreNonNegativeEleRes` is active on critical strikes (`Invoker: Sunder my Enemies...`).
    pub ignore_non_neg_ele_res_on_crit: bool,
    /// Opt-in charge configuration for dynamic charge updates.
    pub earned_charges: ChargeOptInFlags,
    /// Interned tag indices for charges and `ExcessHitChance`.
    pub mult_ids: ChargeMultiplierIds,
    /// `(StatId::as_u16(), tag_strings_id)` pairs linking `Multiplier:<Name>` stats into `MultiplierTable`.
    pub multiplier_stat_links: Vec<(u16, u32)>,
    /// Product of damage `more` multipliers gated on full mana.
    pub mana_threshold_more: f64,
    /// Fraction of maximum mana the gate requires (0 = no gate).
    pub mana_threshold_fraction: f64,
    /// Violations that do not depend on the final stats.
    pub static_legality: LegalityReport,
    /// Attribute requirements of the equipped gems at their resolved levels.
    pub gem_attribute_reqs: Vec<GemAttributeReq>,
}

/// Mana pickup and cooldown of a remnant producer that requires an afflicted target.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ManaRemnants {
    pub mana: f64,
    pub cooldown_s: f64,
}

/// Ignite application parameters for simulation.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct IgniteApplication {
    pub chance: f64,
    pub duration_s: f64,
    pub active_dps: f64,
    pub sheet_dps: f64,
}

/// Final calculator output.
///
/// Field names match `pob_oracle::OracleOutput`; `legality` and `keystones`
/// carry the Phase 2A build-validation data.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct CalcOutput {
    /// Maximum life.
    pub life: f64,
    /// Maximum mana.
    pub mana: f64,
    /// Maximum energy shield.
    pub energy_shield: f64,
    /// Maximum spirit.
    pub spirit: f64,
    /// Life lost per second from degen effects (e.g. Demon Form stacks).
    pub life_degen: f64,
    /// Unreserved spirit.
    pub spirit_unreserved: f64,
    /// Strength.
    pub str: f64,
    /// Dexterity.
    pub dex: f64,
    /// Intelligence.
    pub int: f64,
    /// Armour.
    pub armour: f64,
    /// Evasion.
    pub evasion: f64,
    /// Block chance.
    pub block_chance: f64,
    /// Deflect chance.
    pub deflect_chance: f64,
    /// Deflection rating.
    pub deflection_rating: f64,
    /// Fire resistance.
    pub fire_res: f64,
    /// Cold resistance.
    pub cold_res: f64,
    /// Lightning resistance.
    pub lightning_res: f64,
    /// Chaos resistance.
    pub chaos_res: f64,
    /// Total effective health pool.
    pub total_ehp: f64,
    /// Maximum physical hit taken.
    pub phys_max_hit: f64,
    /// Maximum fire hit taken.
    pub fire_max_hit: f64,
    /// Maximum cold hit taken.
    pub cold_max_hit: f64,
    /// Maximum lightning hit taken.
    pub lightning_max_hit: f64,
    /// Maximum chaos hit taken.
    pub chaos_max_hit: f64,
    /// Continuous analytical EHP without integer hit-count discontinuities.
    pub smooth_ehp: f64,
    /// Continuous maximum physical hit taken.
    pub phys_max_hit_continuous: f64,
    /// Continuous maximum fire hit taken.
    pub fire_max_hit_continuous: f64,
    /// Continuous maximum cold hit taken.
    pub cold_max_hit_continuous: f64,
    /// Continuous maximum lightning hit taken.
    pub lightning_max_hit_continuous: f64,
    /// Continuous maximum chaos hit taken.
    pub chaos_max_hit_continuous: f64,
    /// Life, energy-shield, leech and recoup recovery per second.
    pub recovery_per_sec: f64,
    /// Persistent spirit reserved by weapon-set 1 bound skills.
    pub persistent_spirit_reserved_ws1: f64,
    /// Persistent spirit reserved by weapon-set 2 bound skills.
    pub persistent_spirit_reserved_ws2: f64,
    /// Spirit left after both weapon-set reservations are retained.
    pub shared_spirit_budget: f64,
    /// Chance to hit.
    pub hit_chance: f64,
    /// Critical strike chance.
    pub crit_chance: f64,
    /// Critical strike multiplier.
    pub crit_multiplier: f64,
    /// Attacks or casts per second.
    pub speed: f64,
    /// Effective hits per second after hit-time/channel multipliers (e.g. Snipe `1.33x`).
    pub hit_speed: f64,
    /// Average damage per hit after hit chance.
    pub average_damage: f64,
    /// Direct hit DPS.
    pub total_dps: f64,
    /// Hit + ailment + impale DPS.
    pub combined_dps: f64,
    /// Full DPS (alias of `combined_dps`).
    pub full_dps: f64,
    /// Poison DPS.
    pub poison_dps: f64,
    /// Bleed DPS.
    pub bleed_dps: f64,
    /// Impale DPS.
    pub impale_dps: f64,
    /// Ignite DPS (not yet modelled).
    pub ignite_dps: f64,
    /// Chance, duration, and damage of an ignite on the configured enemy.
    #[serde(default)]
    pub ignite: IgniteApplication,
    /// Pre-mitigation average hit damage at the current critical weighting.
    ///
    /// This is the value temporal simulators need to re-roll critical strikes
    /// and damage variance without double-applying enemy mitigation.
    pub pre_mitigation_hit: f64,
    /// Pre-mitigation all-type hit damage of a non-critical strike.
    pub pre_mitigation_non_crit_hit: f64,
    /// Pre-mitigation physical + chaos hit damage at the current critical weighting.
    pub poison_source_hit: f64,
    /// Pre-mitigation physical + chaos hit damage of a non-critical strike.
    pub poison_source_non_crit_hit: f64,
    /// Pre-mitigation physical hit damage of a non-critical strike (Impale storage).
    pub phys_non_crit_hit: f64,
    /// Poison application chance in percent.
    pub poison_chance: f64,
    /// Bleed application chance in percent.
    pub bleed_chance: f64,
    /// Impale application chance in percent.
    pub impale_chance: f64,
    /// Combined ailment magnitude multiplier.
    pub ailment_magnitude_mult: f64,
    /// Combined skill effect duration multiplier.
    pub duration_mult: f64,
    /// Mana cost.
    pub mana_cost: f64,
    /// Life cost.
    pub life_cost: f64,
    /// Net life recovery per second after degens (no ES regeneration).
    pub life_recovery: f64,
    /// Product of damage `more` multipliers gated on mana.
    pub mana_threshold_more: f64,
    /// Fraction of maximum mana required by the threshold gate (0 = none).
    pub mana_threshold_fraction: f64,
    /// Mana regeneration per second.
    pub mana_regen: f64,
    /// Whether the main skill (after supports) can inflict Freeze.
    pub can_inflict_freeze: bool,
    /// Whether the main skill (after supports) can inflict Electrocute.
    pub can_inflict_electrocute: bool,
    /// Whether the main skill (after supports) can inflict Pin.
    pub can_inflict_pin: bool,
    /// Whether the main skill (after supports) can inflict Shock.
    pub can_inflict_shock: bool,
    /// Current Power/Frenzy/Endurance charge counts used by the calculation.
    pub power_charges: f64,
    pub frenzy_charges: f64,
    pub endurance_charges: f64,
    /// Mana Flask charges consumed per main-skill cast (Concoctions; 0 otherwise).
    pub flask_charge_cost_per_cast: f64,
    /// Equipped Mana Flask maximum charges (scaled by build mods).
    pub mana_flask_max_charges: f64,
    /// Charges consumed per Mana Flask use.
    pub mana_flask_charges_per_use: f64,
    /// Mana restored per Mana Flask use.
    pub mana_flask_recovery: f64,
    /// Duration of the mana flask effect, in seconds.
    pub mana_flask_duration: f64,
    /// Fraction of mana-flask recovery applied instantly.
    pub mana_flask_instant_fraction: f64,
    /// Passive Mana Flask charge generation per second (scaled by build mods).
    pub flask_charges_per_s: f64,
    /// Legality report.
    pub legality: LegalityReport,
    /// Keystone state.
    pub keystones: KeystoneState,
}

/// The deterministic calculation engine.
#[derive(Debug, Clone, Copy, Default)]
pub struct CalcEngine;

impl CalcEngine {
    /// Create an engine.
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// Prepare a snapshot, then evaluate it with no delta.
    pub fn evaluate(
        &self,
        ir: &GameIr,
        input: &CalcBuildInput,
        scratch: &mut ScratchEval,
    ) -> CalcOutput {
        let snapshot = self.prepare_snapshot(ir, input);
        self.evaluate_tree_delta(ir, &snapshot, &[], &[], scratch)
    }

    /// Prepare the immutable static snapshot.
    pub fn prepare_snapshot(&self, ir: &GameIr, input: &CalcBuildInput) -> CalcSnapshot {
        let level = input.effective_level();
        let set = input.effective_weapon_set();
        let equipment = resolve_equipment_for_set(ir, &input.items, set);
        let mut weapon_set = if set == 2 {
            equipment.set2.clone()
        } else {
            equipment.set1.clone()
        };
        weapon_set.dual_wield_mode = input.main_skill.dual_wield_mode;
        let mut weapon_sets = [equipment.set1.clone(), equipment.set2.clone()];
        weapon_sets[(set as usize).saturating_sub(1)].dual_wield_mode =
            input.main_skill.dual_wield_mode;
        let skill_meta = resolve_skill(ir, &input.main_skill, input.main_skill.effective_level());
        let mut ctx = build_context(&skill_meta, &weapon_set, set);
        ctx.enemy_actor_id = ir
            .tag_strings
            .iter()
            .position(|s| s == "enemy")
            .and_then(|i| u32::try_from(i).ok())
            .unwrap_or(u32::MAX);
        ctx.enemy_distance = input.enemy_config.enemy_distance.max(0.0).round() as u32;
        let mut conditions = ConditionTable::new(ir.tag_strings.len());
        let mut enemy_conditions = ConditionTable::new(ir.tag_strings.len());
        conditions.set_name(ir, "Effective", true);
        conditions.set_name(ir, "MainHandAttack", true);
        conditions.set_name(ir, "Condition:MainHandAttack", true);
        conditions.set_name(ir, if set == 2 { "WeaponSet2" } else { "WeaponSet1" }, true);
        if input.enemy_config.enemy_is_unique {
            conditions.set_name(ir, "Unique", true);
            conditions.set_name(ir, "Condition:Unique", true);
            conditions.set_name(ir, "RareOrUnique", true);
            conditions.set_name(ir, "Condition:RareOrUnique", true);
            enemy_conditions.set_name(ir, "Unique", true);
            enemy_conditions.set_name(ir, "RareOrUnique", true);
            if input.enemy_config.enemy_distance <= 40.0 {
                conditions.set_name(ir, "EnemyInPresence", true);
                enemy_conditions.set_name(ir, "NearbyRareOrUniqueEnemy", true);
            }
        }
        populate_equipment_and_skill_conditions(
            ir,
            input,
            &weapon_set,
            &skill_meta,
            &mut conditions,
        );
        // PoB2 `CalcPerform.lua` marks the enemy Cursed/Marked for each active
        // curse/mark slot; many enemy-side modifiers gate on these.
        for aux in &input.auxiliary_skills {
            let Some(skill) = find_skill(ir, &aux.skill_id) else {
                continue;
            };
            if skill.skill_types.contains(&SKILL_TYPE_MARK) {
                enemy_conditions.set_name(ir, "Marked", true);
            }
            if skill.tags.iter().any(|tag| tag == "Curse") {
                enemy_conditions.set_name(ir, "Cursed", true);
            }
        }
        // PoB2 sets the `HollowPalm` condition when Hollow Palm Technique is
        // allocated and both hand slots are empty (CalcSetup.lua). The
        // keystone itself only emits `Condition:HaveHollowPalmTechnique`, so
        // detect it from the allocated nodes' IR mods rather than by name.
        let both_hands_empty = if set == 2 {
            input.items.weapon1_swap.is_none() && input.items.weapon2_swap.is_none()
        } else {
            input.items.weapon1.is_none() && input.items.weapon2.is_none()
        };
        if both_hands_empty {
            // The condition is data-driven: any allocated keystone whose
            // modifiers scale per armour-item Energy Shield / Evasion is the
            // Hollow Palm-style keystone PoB gates on `HollowPalm`.
            let mut has_hollow_palm = false;
            'nodes: for &node_id in &input.nodes_for_set(set) {
                if !ir
                    .passive_graph
                    .node(node_id)
                    .is_some_and(|node| node.node_type == pob_ir::PassiveNodeType::Keystone)
                {
                    continue;
                }
                let Some((mod_offset, mod_len)) =
                    ir.passive_graph
                        .node_mod_range(node_id, input.class_id, input.ascendancy_id)
                else {
                    continue;
                };
                let start = mod_offset as usize;
                let end = start.saturating_add(mod_len as usize);
                let Some(mods) = ir.mods.get(start..end) else {
                    continue;
                };
                for compiled in mods {
                    for tag in compiled.tags(&ir.tags) {
                        if let pob_ir::Tag::PerStat { stat, .. } = *tag
                            && matches!(
                                StatId::from_u16(stat),
                                StatId::EnergyShieldOnAllArmourItems
                                    | StatId::EvasionOnAllArmourItems
                            )
                        {
                            has_hollow_palm = true;
                            break 'nodes;
                        }
                    }
                }
            }
            if has_hollow_palm {
                conditions.set_name(ir, "HollowPalm", true);
            }
        }
        // Ascendancy/passive nodes grant active skills (`ExtraSkill` LIST
        // mods). PoB2 adds them as skill groups; their buffs apply while the
        // skill is active. The granted skill's own condition (e.g. DemonForm)
        // is what its modifiers gate on.
        let allocated_nodes = input.nodes_for_set(set);
        let granted_skills: Vec<(&SkillIr, u8)> = ir
            .granted_skills
            .iter()
            .filter(|granted| allocated_nodes.contains(&granted.node_id))
            .filter_map(|granted| {
                find_skill(ir, &granted.skill_id).map(|skill| (skill, granted.level))
            })
            .collect();
        for (skill, _) in &granted_skills {
            let compact = skill.name.replace(' ', "");
            for name in [
                compact.clone(),
                format!("Condition:{compact}"),
                format!("AffectedBy{compact}"),
            ] {
                conditions.set_name(ir, &name, true);
            }
        }
        // PoB2 auto-grants tree companion skills (Wild Protector) and defaults
        // "companion in your presence" on when a companion skill is available.
        let has_companion = {
            let node_grants_companion = |ids: &[u32]| {
                ids.iter().any(|&nid| {
                    ir.passive_graph
                        .node(nid)
                        .is_some_and(|n| n.name == "Wild Protector")
                })
            };
            let skill_is_companion = |skill_id: &str| {
                ir.skills.iter().any(|s| {
                    (s.id == skill_id || s.name == skill_id)
                        && s.tags.iter().any(|t| t == "Companion")
                })
            };
            node_grants_companion(&input.shared_nodes)
                || node_grants_companion(&input.ascendancy_nodes)
                || node_grants_companion(&input.disconnected_allocations.anoints)
                || skill_is_companion(&input.main_skill.skill_id)
                || input
                    .auxiliary_skills
                    .iter()
                    .any(|s| skill_is_companion(&s.skill_id))
        };
        if has_companion {
            conditions.set_name(ir, "HaveCompanion", true);
            conditions.set_name(ir, "CompanionInPresence", true);
        }
        // PoB2 CalcPerform auto-conditions for the main skill: a hitting
        // skill sets HitRecently (and HitSpellRecently for spells); totem /
        // mine / trap skills set their own recently conditions instead.
        // Supports can add the trap/mine/totem tags to the active skill.
        {
            let support_tags: Vec<String> = input
                .main_skill
                .supports
                .iter()
                .filter_map(|s| find_skill(ir, &s.skill_id))
                .flat_map(|s| s.tags.iter().map(|t| t.to_ascii_lowercase()))
                .collect();
            let has_support_tag = |name: &str| support_tags.iter().any(|t| t == name);
            let is_totem =
                skill_meta.keyword_flags.contains(KeywordFlags::Totem) || has_support_tag("totem");
            let is_trap = skill_meta.is_trap || has_support_tag("trap");
            let is_mine = skill_meta.is_mine || has_support_tag("mine");
            let set_cond = |conditions: &mut ConditionTable, name: &str| {
                conditions.set_name(ir, name, true);
                conditions.set_name(ir, &format!("Condition:{name}"), true);
            };
            if skill_meta.is_hit && !is_trap && !is_mine && !is_totem {
                set_cond(&mut conditions, "HitRecently");
                if skill_meta.is_spell {
                    set_cond(&mut conditions, "HitSpellRecently");
                }
            }
            if is_totem {
                set_cond(&mut conditions, "HaveTotem");
                set_cond(&mut conditions, "SummonedTotemRecently");
                if skill_meta.is_hit {
                    set_cond(&mut conditions, "TotemsHitRecently");
                    if skill_meta.is_spell {
                        set_cond(&mut conditions, "TotemsSpellHitRecently");
                    }
                }
            }
            if is_mine {
                set_cond(&mut conditions, "DetonatedMinesRecently");
            }
            if is_trap {
                set_cond(&mut conditions, "TriggeredTrapsRecently");
            }
        }
        // PoB2 CalcDefence: Chaos Inoculation sets Life = 1 (== max life), so
        // FullLife is always true for CI builds. Pre-scan allocated tree
        // nodes and gear for the CI flag so life-conditional mods (e.g.
        // Pain Attunement) classify correctly in this single pass.
        let has_ci = {
            let grants_ci = |m: &CompiledMod| {
                m.stat_id() == StatId::ChaosInoculation
                    && m.mod_type == ModType::Flag
                    && m.value != 0.0
            };
            let mut has_ci = equipment.global_mods.iter().any(grants_ci);
            if !has_ci {
                let mut node_ids = input.nodes_for_set(set);
                node_ids.extend(input.disconnected_allocations.iter());
                has_ci = node_ids.iter().any(|&node_id| {
                    let Some((off, len)) = ir.passive_graph.node_mod_range(
                        node_id,
                        input.class_id,
                        input.ascendancy_id,
                    ) else {
                        return false;
                    };
                    let start = off as usize;
                    let end = start.saturating_add(len as usize);
                    ir.mods
                        .get(start..end)
                        .is_some_and(|mods| mods.iter().any(grants_ci))
                });
            }
            if has_ci {
                conditions.set_name(ir, "FullLife", true);
                conditions.set_name(ir, "Condition:FullLife", true);
            }
            has_ci
        };
        // PoB2 CalcPerform marks every equipped, enabled flask as in use while
        // it processes flask effects, which drives `during any Flask Effect`
        // modifiers (and the per-kind conditions).
        for flask in input.flasks.iter().filter(|flask| flask.active) {
            for name in [
                "UsingFlask",
                match flask.kind {
                    FlaskKind::Life => "UsingLifeFlask",
                    FlaskKind::Mana => "UsingManaFlask",
                },
            ] {
                conditions.set_name(ir, name, true);
                conditions.set_name(ir, &format!("Condition:{name}"), true);
            }
        }
        for condition in &input.earned_conditions.conditions {
            conditions.set_name(ir, condition, true);
            if let Some(stripped) = condition.strip_prefix("Condition:") {
                conditions.set_name(ir, stripped, true);
            }
        }
        if input.earned_conditions.use_power_charges {
            conditions.set_name(ir, "UsePowerCharges", true);
            conditions.set_name(ir, "Condition:UsePowerCharges", true);
        }
        if input.earned_conditions.use_frenzy_charges {
            conditions.set_name(ir, "UseFrenzyCharges", true);
            conditions.set_name(ir, "Condition:UseFrenzyCharges", true);
        }
        if input.earned_conditions.use_endurance_charges {
            conditions.set_name(ir, "UseEnduranceCharges", true);
            conditions.set_name(ir, "Condition:UseEnduranceCharges", true);
        }
        if input.earned_conditions.infusion_consumed_recently {
            conditions.set_name(ir, "InfusionConsumedRecently", true);
            conditions.set_name(ir, "Condition:InfusionConsumedRecently", true);
        }

        let mut multipliers = MultiplierTable::new(ir.tag_strings.len());
        multipliers.set_name(ir, "Level", f64::from(level as u16));
        multipliers.set_name(
            ir,
            "enemyDistance",
            f64::from(input.enemy_config.enemy_distance),
        );
        if let Some(stacks) = input.earned_conditions.wind_dancer_stacks {
            multipliers.set_name(ir, "WindDancerStacks", f64::from(stacks));
        }

        // `cfg.skillStats` fallback used by `StatThreshold` tags (e.g. Mana
        // Tempest's Empowered gate checks `ManaCost >= 1`).
        if skill_meta.mana_cost > 0.0 {
            multipliers.set_stat(StatId::ManaCost as u16, skill_meta.mana_cost);
        }

        let mut db = ModDb::new();
        add_base_character(&mut db, ir, input, level);
        add_quest_rewards(&mut db, input.quest_rewards);
        let slots_armour: f64 = equipment.defences.slots.iter().map(|s| s.armour).sum();
        let slots_evasion: f64 = equipment.defences.slots.iter().map(|s| s.evasion).sum();
        let slots_es: f64 = equipment
            .defences
            .slots
            .iter()
            .map(|s| s.energy_shield)
            .sum();
        let slots_ward: f64 = equipment.defences.slots.iter().map(|s| s.ward).sum();
        db.arrays
            .add_base(StatId::Armour, equipment.defences.armour - slots_armour);
        db.arrays
            .add_base(StatId::Evasion, equipment.defences.evasion - slots_evasion);
        db.arrays.add_base(
            StatId::EnergyShield,
            equipment.defences.energy_shield - slots_es,
        );
        db.arrays
            .add_base(StatId::Ward, equipment.defences.ward - slots_ward);
        db.arrays
            .add_base(StatId::BlockChance, equipment.defences.block_chance);
        db.arrays.add_base(
            StatId::ArmourOnBodyArmour,
            equipment.defences.slots[1].armour,
        );
        db.arrays.add_base(
            StatId::EvasionOnBodyArmour,
            equipment.defences.slots[1].evasion,
        );
        db.arrays.add_base(
            StatId::EnergyShieldOnBodyArmour,
            equipment.defences.slots[1].energy_shield,
        );
        db.arrays
            .add_base(StatId::ArmourOnWeapon2, equipment.defences.slots[4].armour);
        db.arrays.add_base(
            StatId::EvasionOnWeapon2,
            equipment.defences.slots[4].evasion,
        );
        let active_ws = &weapon_sets[(set as usize).saturating_sub(1)];
        db.arrays
            .add_base(StatId::AccuracyOnWeapon1, active_ws.main_hand.accuracy);
        db.arrays
            .add_base(StatId::AccuracyOnWeapon2, active_ws.off_hand.accuracy);

        // Apply tree + ascendancy nodes before checking `CannotGainSpiritFromEquipment`.
        add_tree_nodes(
            ir,
            &mut db,
            input,
            set,
            ctx,
            &mut conditions,
            &enemy_conditions,
        );
        // PoB2 config defaults for granted ascendancy skills: Demon Form is
        // active with 10 Demonflame stacks and a maximum of 10
        // (`ConfigOptions.lua` `demonFormStacks` placeholder,
        // `CalcSetup.lua` DemonFlameMaximum). The maximum is a real stat so
        // the multiplier sync picks it up from the mod database.
        if granted_skills
            .iter()
            .any(|(skill, _)| skill.id == "DemonFormPlayer")
        {
            multipliers.set_name(ir, "DemonFlameStacks", 10.0);
            if let Some(maximum) = StatId::from_name("Multiplier:DemonFlameMaximum") {
                db.arrays.add_base(maximum, 10.0);
            }
        }
        let block_gear_spirit = db.flag(StatId::CannotGainSpiritFromEquipment);
        if !block_gear_spirit {
            db.arrays
                .add_base(StatId::Spirit, equipment.defences.spirit);
        }
        for compiled in &equipment.global_mods {
            if block_gear_spirit
                && compiled.stat_id() == StatId::Spirit
                && compiled.mod_type == ModType::Base
            {
                continue;
            }
            db.add_mod_with_enemy(ir, *compiled, ctx, &mut conditions, Some(&enemy_conditions));
        }
        // Socketed jewels: unconditional mods always apply; radius mods apply
        // once per allocated passive inside the jewel radius (snapshot-time
        // allocation; tree-delta evaluation keeps this fixed, matching the
        // optimizer's frozen-gear tree-SA contract for plain jewels). A jewel
        // socketed into a node that is not allocated grants nothing (PoB2
        // ignores it), so stale jewels left behind by tree changes are inert.
        for jewel in &input.jewels {
            if !allocated_nodes.contains(&jewel.node_id) {
                continue;
            }
            for compiled in &jewel.mods {
                db.add_mod_with_enemy(ir, *compiled, ctx, &mut conditions, Some(&enemy_conditions));
            }
            if jewel.radius > 0.0
                && (!jewel.radius_small_mods.is_empty() || !jewel.radius_notable_mods.is_empty())
                && let Some(socket) = ir.passive_graph.node(jewel.node_id)
            {
                let (sx, sy) = (f64::from(socket.x), f64::from(socket.y));
                for nid in input.nodes_for_set(set) {
                    if nid == jewel.node_id {
                        continue;
                    }
                    let Some(node) = ir.passive_graph.node(nid) else {
                        continue;
                    };
                    let dx = f64::from(node.x) - sx;
                    let dy = f64::from(node.y) - sy;
                    if (dx * dx + dy * dy).sqrt() > f64::from(jewel.radius) {
                        continue;
                    }
                    let mods = match node.node_type {
                        pob_ir::PassiveNodeType::Small => &jewel.radius_small_mods,
                        pob_ir::PassiveNodeType::Notable => &jewel.radius_notable_mods,
                        _ => continue,
                    };
                    for compiled in mods {
                        db.add_mod_with_enemy(
                            ir,
                            *compiled,
                            ctx,
                            &mut conditions,
                            Some(&enemy_conditions),
                        );
                    }
                }
            }
        }
        add_loadout_1_0_mods(
            ir,
            &mut db,
            input,
            set,
            ctx,
            &mut conditions,
            &enemy_conditions,
        );
        let db_before_skills = db.clone();
        let (eff_main_level, eff_main_quality) = resolve_effective_gem_level_and_quality(
            ir,
            &db,
            ctx,
            &conditions,
            &enemy_conditions,
            &input.main_skill,
            true,
        );
        let skill = resolve_skill(ir, &input.main_skill, eff_main_level);
        add_skill_mods(
            ir,
            &mut db,
            input,
            (eff_main_level, eff_main_quality),
            ctx,
            &mut conditions,
            &enemy_conditions,
        );
        let skill_damage_more = SKILL_DAMAGE_MORE_STATS.map(|stat| {
            let parent = db_before_skills.arrays.raw_more(stat);
            if parent == 0.0 {
                1.0
            } else {
                db.arrays.raw_more(stat) / parent
            }
        });
        let granted_aux: Vec<ActiveSkillInput> = granted_skills
            .iter()
            // PoB2 `ConfigOptions.lua`: you need at least 2 Life to enter
            // Demon Form, so Chaos Inoculation cannot sustain it.
            .filter(|(skill, _)| !(has_ci && skill.id == "DemonFormPlayer"))
            .map(|(skill, _)| {
                // PoB2 resolves the granted level from character level and
                // attributes (`getGrantedSkillLevel`) but never above the gem's
                // natural maximum (`naturalMaxLevel`, 20 for these gems).
                let requested = u16::try_from(level).unwrap_or(u16::MAX);
                ActiveSkillInput::new(&skill.id, requested.min(GRANTED_SKILL_MAX_LEVEL))
                    .with_source(GrantedSkillSource::AscendancyGranted)
            })
            .collect();
        let (auxiliary_spirit_reserved, enemy_debuffs, mana_remnants) = add_auxiliary_skills(
            ir,
            &db_before_skills,
            &mut db,
            input,
            &granted_aux,
            &weapon_set,
            set,
            ctx,
            &mut conditions,
            &enemy_conditions,
        );

        let mult_ids = ChargeMultiplierIds::from_ir(ir);
        let multiplier_stat_links = build_multiplier_stat_links(ir);
        let earned_charges = ChargeOptInFlags {
            use_power_charges: input.earned_conditions.use_power_charges,
            use_frenzy_charges: input.earned_conditions.use_frenzy_charges,
            use_endurance_charges: input.earned_conditions.use_endurance_charges,
            power_override: input.earned_conditions.power_charges_override,
            frenzy_override: input.earned_conditions.frenzy_charges_override,
            endurance_override: input.earned_conditions.endurance_charges_override,
        };
        sync_charges_and_stat_multipliers(
            &mut db.arrays,
            &conditions,
            &mut multipliers,
            earned_charges,
            mult_ids,
            &multiplier_stat_links,
        );

        // PoB defaults multistage skills to one stage in calc mode
        // (`CalcActiveSkill.lua`: `skillStageCountCalcs or skillStageCount or 1`,
        // clamped by `Multiplier:<Name>MaxStages`). The `<Name>Stage`
        // multiplier is config/runtime state rather than an IR stat, so set
        // the synced multiplier directly when a present skill reports
        // max stages but no stage count was configured. The stage variable
        // name is derived from the actual `MaxStages` stat name (case in
        // skill display names does not match the stat spelling).
        for skill_input in std::iter::once(&input.main_skill).chain(&input.auxiliary_skills) {
            let Some(skill_ir) = find_skill(ir, &skill_input.skill_id) else {
                continue;
            };
            let compact: String = skill_ir
                .name
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            let Some((max_stat_name, stage_var)) =
                pob_ir::stat_ids::STAT_NAMES.iter().find_map(|name| {
                    let rest = name.strip_prefix("Multiplier:")?;
                    let stem = rest.strip_suffix("MaxStages")?;
                    stem.eq_ignore_ascii_case(&compact)
                        .then(|| (*name, format!("{stem}Stage")))
                })
            else {
                continue;
            };
            let Some(max_stat) = StatId::from_name(max_stat_name) else {
                continue;
            };
            if db.arrays.base(max_stat) <= 0.0 {
                continue;
            }
            if let Some(var_id) = tag_string_id(ir, &stage_var)
                && multipliers.get(var_id) == 0.0
            {
                multipliers.set(var_id, 1.0);
            }
        }

        apply_arcane_surge_buff(ir, &mut db, ctx, &mut conditions);

        // Mirror `CalcOffence.lua`'s seal handling: a DamageSeal support
        // (Unleash) synthesizes a `DPS` MORE modifier from seal timing —
        // full-seal value when waiting for max seals, otherwise scaled by
        // the ratio of seal gain rate to (cast speed x 1.1).
        if db.arrays.flag(StatId::DamageSeal) {
            let seal_max = db.arrays.base(StatId::SealCount);
            let no_repeat =
                tag_string_id(ir, "NoRepeatBonuses").is_some_and(|id| conditions.get(id));
            if seal_max > 0.0 && !no_repeat && skill.cast_time > 0.0 {
                let use_max =
                    tag_string_id(ir, "UseMaxUnleash").is_some_and(|id| conditions.get(id));
                let penalty_mod = (1.0 + db.arrays.inc(StatId::SealRepeatPenalty) / 100.0)
                    * combined_more(&db.arrays, &[StatId::SealRepeatPenalty]);
                let dps_more_value = if use_max {
                    seal_max * penalty_mod * 100.0
                } else {
                    let freq_mod = (1.0 + db.arrays.inc(StatId::SealGainFrequency) / 100.0)
                        * combined_more(&db.arrays, &[StatId::SealGainFrequency]);
                    let seal_cooldown = skill.cast_time * db.arrays.base(StatId::SealGainFrequency)
                        / freq_mod
                        / 100.0;
                    let speed_mod = (1.0 + db.arrays.inc(StatId::Speed) / 100.0)
                        * combined_more(&db.arrays, &[StatId::Speed]);
                    let total_cast_speed = (1.0 / skill.cast_time) * speed_mod;
                    if seal_cooldown > 0.0 && total_cast_speed > 0.0 {
                        lua_round_dec(
                            1.0 / seal_cooldown / (total_cast_speed * 1.1) * penalty_mod * 100.0,
                            2,
                        )
                    } else {
                        0.0
                    }
                };
                if dps_more_value != 0.0 {
                    db.add_mod(
                        ir,
                        CompiledMod {
                            stat: StatId::DPS.as_u16(),
                            mod_type: ModType::More,
                            value: dps_more_value as f32,
                            flags: 0,
                            keyword_flags: 0,
                            tag_offset: 0,
                            tag_len: 0,
                        },
                        ctx,
                        &mut conditions,
                    );
                }
            }
        }

        let mut crit_conditions = conditions.clone();
        crit_conditions.set_name(ir, "CriticalStrike", true);
        let ignore_non_neg_ele_res_on_crit = db.flag(StatId::IgnoreNonNegativeEleRes)
            || DenseSnapshot {
                id: 0,
                arrays: db.arrays.clone(),
                dynamic: Vec::new(),
                conditional: db.conditional.clone(),
                conditions: crit_conditions.clone(),
                multipliers: multipliers.clone(),
            }
            .flag_filtered(ir, StatId::IgnoreNonNegativeEleRes, ctx, &crit_conditions);

        let persistent_spirit_ws1: f64 = input
            .persistent_spirit_skills
            .iter()
            .filter(|skill| skill.active_in_ws1)
            .map(|skill| skill.spirit_cost.max(0.0))
            .sum();
        let persistent_spirit_ws2: f64 = input
            .persistent_spirit_skills
            .iter()
            .filter(|skill| skill.active_in_ws2)
            .map(|skill| skill.spirit_cost.max(0.0))
            .sum();
        let active_life_flask_recovery_per_sec: f64 = input
            .flasks
            .iter()
            .filter(|flask| flask.kind == FlaskKind::Life && flask.active)
            .map(crate::input::FlaskInput::recovery_per_sec)
            .sum();
        let mana_flask_max_charges: f64 = input
            .flasks
            .iter()
            .filter(|flask| flask.kind == FlaskKind::Mana)
            .map(|flask| flask.max_charges.max(0.0))
            .fold(0.0_f64, f64::max);
        let mana_flask_charges_per_use: f64 = input
            .flasks
            .iter()
            .filter(|flask| flask.kind == FlaskKind::Mana)
            .map(|flask| flask.charges_per_use.max(0.0))
            .fold(0.0_f64, f64::max);
        let mana_flask_recovery: f64 = input
            .flasks
            .iter()
            .filter(|flask| flask.kind == FlaskKind::Mana && flask.active)
            .map(|flask| flask.recovery_amount.max(0.0))
            .sum();
        let mana_flask_duration: f64 = input
            .flasks
            .iter()
            .filter(|flask| flask.kind == FlaskKind::Mana && flask.active)
            .map(|flask| flask.duration_s.max(0.0))
            .fold(0.0_f64, f64::max);
        let mana_flask_instant_fraction: f64 = input
            .flasks
            .iter()
            .filter(|flask| flask.kind == FlaskKind::Mana && flask.active)
            .map(|flask| flask.instant_fraction.clamp(0.0, 1.0))
            .fold(0.0_f64, f64::max);
        let flask_charges_per_s_base: f64 = input
            .flasks
            .iter()
            .filter(|flask| flask.kind == FlaskKind::Mana)
            .map(|flask| flask.charges_per_s.max(0.0))
            .sum();

        // Conversion/gain tables are built from dense base sums, but
        // threshold/multiplier-gated gain mods (e.g. Mana Tempest's Empowered
        // `DamageGainAsLightning`) live in the dynamic buffer and only
        // resolve against the synced multipliers. Fold their evaluated bases
        // in so the snapshot tables match PoB's `skillModList` sums.
        let mut gain_arrays = db.arrays.clone();
        let gain_pools = compute_resource_pools(&equipment.defences, &db.arrays);
        for dynamic_mod in &db.dynamic {
            if dynamic_mod.mod_type != ModType::Base {
                continue;
            }
            let stat = StatId::from_u16(dynamic_mod.stat);
            let name = stat.as_str();
            if !(name.contains("GainAs") || name.contains("ConvertTo") || name.contains("DamageAs"))
            {
                continue;
            }
            if let Some(value) = dynamic_mod.evaluate(&db.arrays, &multipliers, &gain_pools) {
                gain_arrays.add_base(stat, value);
            }
        }

        let conversion = build_conversion(ir, &gain_arrays);
        let gain = build_gain(ir, &gain_arrays);
        let mut resolved_skill = skill;
        resolved_skill.conversion = conversion;
        resolved_skill.gain = gain;
        for support in &input.main_skill.supports {
            let Some(sup_ir) = find_skill(ir, &support.skill_id) else {
                continue;
            };
            if let Some(ss) = sup_ir.stat_sets.first()
                && ss.cooldown > 0.0
                && resolved_skill.cooldown <= 0.0
            {
                resolved_skill.cooldown = f64::from(ss.cooldown);
                resolved_skill.stored_uses = ss.stored_uses;
            }
        }

        // Threshold-gated support multipliers (e.g. Zenith II's 30% more
        // while above 90% maximum mana). PoB models FullMana as a config
        // condition; the simulator evaluates it per cast from live mana.
        let full_mana_id = tag_string_id(ir, "FullMana");
        let mut mana_threshold_more = 1.0_f64;
        if full_mana_id.is_some_and(|id| !conditions.get(id)) {
            let mut scan_threshold = |mods: &[CompiledMod]| {
                for compiled in mods {
                    if compiled.mod_type != ModType::More {
                        continue;
                    }
                    if compiled.tags(&ir.tags).iter().any(|tag| {
                        matches!(tag, pob_ir::Tag::Condition { var_id, .. } if Some(*var_id) == full_mana_id)
                    }) {
                        mana_threshold_more *= 1.0 + f64::from(compiled.value) / 100.0;
                    }
                }
            };
            if let Some(main) = find_skill(ir, &input.main_skill.skill_id) {
                let start = main.mod_offset as usize;
                let end = start.saturating_add(main.mod_len as usize);
                scan_threshold(ir.mods.get(start..end).unwrap_or(&[]));
            }
            for support in &input.main_skill.supports {
                let Some(sup) = find_skill(ir, &support.skill_id) else {
                    continue;
                };
                let start = sup.mod_offset as usize;
                let end = start.saturating_add(sup.mod_len as usize);
                scan_threshold(ir.mods.get(start..end).unwrap_or(&[]));
                if let Some(ss) = sup.stat_sets.first() {
                    let ss_start = ss.mod_offset as usize;
                    let ss_end = ss_start.saturating_add(ss.mod_len as usize);
                    scan_threshold(ir.mods.get(ss_start..ss_end).unwrap_or(&[]));
                    if let Some(lvl) = find_level(ss, support.level) {
                        let lv_start = lvl.mod_offset as usize;
                        let lv_end = lv_start.saturating_add(lvl.mod_len as usize);
                        scan_threshold(ir.mods.get(lv_start..lv_end).unwrap_or(&[]));
                    }
                }
            }
        }
        let (mana_threshold_more, mana_threshold_fraction) = if mana_threshold_more > 1.0 {
            (mana_threshold_more, 0.9)
        } else {
            (1.0, 0.0)
        };
        let item_requirements = collect_item_requirements(ir, &input.items, set);
        let supports: Vec<(u16, bool)> = input
            .main_skill
            .supports
            .iter()
            .filter_map(|support| find_skill(ir, &support.skill_id))
            .map(|skill| (skill.support_tier, skill.is_lineage))
            .collect();
        let mut support_mana_multiplier = 1.0_f64;
        for support in &input.main_skill.supports {
            let Some(skill) = find_skill(ir, &support.skill_id) else {
                continue;
            };
            let Some(stat_set) = skill.stat_sets.first() else {
                continue;
            };
            let Some(level) = find_level(stat_set, support.level) else {
                continue;
            };
            if level.mana_multiplier != 0.0 {
                support_mana_multiplier *= 1.0 + f64::from(level.mana_multiplier) / 100.0;
            }
        }
        // PoB2 floors SupportManaMultiplier at 4 decimal places (`floor(..., 4)`).
        let support_mana_multiplier = (support_mana_multiplier * 10_000.0).floor() / 10_000.0;
        let mut static_legality = LegalityReport::new();
        validate_affix_counts(&input.items, &mut static_legality);
        validate_charms(input.charms.len(), &mut static_legality);
        validate_item_loadout(&input.items, &mut static_legality);
        if !input.attribute_pool.is_within_capacity() {
            static_legality.push(LegalityViolation::AttributePoolOverflow {
                assigned: input.attribute_pool.assigned(),
                available: u32::try_from(input.attribute_pool.available_nodes.len())
                    .unwrap_or(u32::MAX),
            });
        }
        for requirement in &item_requirements {
            if requirement.required_level > level as u16 {
                static_legality.push(LegalityViolation::ItemLevelRequirement {
                    slot: requirement.slot,
                    required: requirement.required_level,
                });
            }
        }
        // Level requirement applies to the socketed gem level, not the
        // gear/tree-boosted effective level.
        validate_skills(level, skill_meta.req_level, &supports, &mut static_legality);

        // Gem attribute requirements at the resolved gem level (`reqLevel` is
        // the SkillLevelIr.req_level, not the gem level).
        let mut gem_attribute_reqs: Vec<GemAttributeReq> = Vec::new();
        let mut collect_gem_reqs = |skill: &SkillIr, gem_level: u16| {
            let Some(stat_set) = skill.stat_sets.first() else {
                return;
            };
            let Some(gem_level_ir) = find_level(stat_set, gem_level) else {
                return;
            };
            for (attribute, multi) in [
                (0_u8, skill.req_str),
                (1, skill.req_dex),
                (2, skill.req_int),
            ] {
                let required =
                    get_gem_stat_requirement(gem_level_ir.req_level, multi, skill.is_support);
                if required > 0 {
                    gem_attribute_reqs.push(GemAttributeReq {
                        attribute,
                        required,
                    });
                }
            }
        };
        if let Some(skill) = find_skill(ir, &input.main_skill.skill_id) {
            collect_gem_reqs(skill, skill_meta.level);
        }
        for support in &input.main_skill.supports {
            if let Some(skill) = find_skill(ir, &support.skill_id) {
                collect_gem_reqs(skill, support.level);
            }
        }
        for aux in &input.auxiliary_skills {
            if let Some(skill) = find_skill(ir, &aux.skill_id) {
                collect_gem_reqs(skill, aux.level);
            }
        }

        CalcSnapshot {
            dense: DenseSnapshot {
                id: next_snapshot_id(),
                arrays: db.arrays,
                dynamic: db.dynamic,
                conditional: db.conditional,
                conditions,
                multipliers,
            },
            enemy_conditions,
            ctx,
            enemy: input.enemy_config,
            mana_remnants,
            enemy_ailment_threshold: ir
                .ailment_thresholds
                .get(input.enemy_config.enemy_level.saturating_sub(1) as usize)
                .or_else(|| ir.ailment_thresholds.last())
                .copied()
                .unwrap_or(f64::INFINITY),
            weapons: weapon_sets,
            gear: equipment.defences,
            skill: resolved_skill,
            skill_damage_more,
            level,
            class_id: input.class_id,
            ascendancy_id: input.ascendancy_id,
            item_requirements,
            supports,
            support_mana_multiplier,
            patch: ir.patch_constants,
            persistent_spirit_ws1,
            persistent_spirit_ws2,
            auxiliary_spirit_reserved,
            active_life_flask_recovery_per_sec,
            mana_flask_max_charges,
            mana_flask_charges_per_use,
            mana_flask_recovery,
            mana_flask_duration,
            mana_flask_instant_fraction,
            flask_charges_per_s_base,
            enemy_debuffs,
            ignore_non_neg_ele_res_on_crit,
            earned_charges,
            mult_ids,
            multiplier_stat_links,
            mana_threshold_more,
            mana_threshold_fraction,
            static_legality,
            gem_attribute_reqs,
        }
    }

    /// Evaluate a tree delta against a prepared snapshot.
    ///
    /// This function performs no heap allocation. The scratch workspace is
    /// reset incrementally, the delta is applied, and the resulting dense
    /// arrays are evaluated in the PoB2 pass order.
    pub fn evaluate_tree_delta(
        &self,
        ir: &GameIr,
        snapshot: &CalcSnapshot,
        added_mods: &[CompiledMod],
        removed_mods: &[CompiledMod],
        scratch: &mut ScratchEval,
    ) -> CalcOutput {
        scratch.reset_from_snapshot(&snapshot.dense);
        let applier = ModApplier::new(snapshot.ctx, &snapshot.dense.conditions)
            .with_enemy_conditions(&snapshot.enemy_conditions);
        let mut delta_dynamic = [DynamicMod::default(); MAX_DELTA_DYNAMIC];
        let mut delta_dynamic_len = 0_usize;

        for compiled in added_mods {
            match applier.classify(ir, *compiled) {
                ModDisposition::Apply(modifier) => scratch.apply_compiled(modifier),
                ModDisposition::SlotLocal {
                    compiled: modifier,
                    slot_mask,
                } => scratch.apply_slot_local(modifier, slot_mask),
                ModDisposition::AilmentMag {
                    compiled: modifier,
                    ailment_mask,
                } => scratch.apply_ailment_mag(
                    modifier.mod_type,
                    f64::from(modifier.value),
                    ailment_mask,
                ),
                ModDisposition::Dynamic(dynamic) => {
                    if delta_dynamic_len < MAX_DELTA_DYNAMIC {
                        delta_dynamic[delta_dynamic_len] = dynamic;
                        delta_dynamic_len += 1;
                    }
                }
                ModDisposition::Skip => {}
            }
        }
        for compiled in removed_mods {
            match applier.classify(ir, *compiled) {
                ModDisposition::Apply(modifier) => scratch.remove_compiled(modifier),
                ModDisposition::SlotLocal {
                    compiled: modifier,
                    slot_mask,
                } => scratch.remove_slot_local(modifier, slot_mask),
                ModDisposition::AilmentMag {
                    compiled: modifier,
                    ailment_mask,
                } => scratch.remove_ailment_mag(
                    modifier.mod_type,
                    f64::from(modifier.value),
                    ailment_mask,
                ),
                ModDisposition::Dynamic(_) | ModDisposition::Skip => {}
            }
        }

        resolve_dynamic_mods_fixpoint(snapshot, &delta_dynamic[..delta_dynamic_len], scratch);

        evaluate_all(snapshot, scratch)
    }

    /// Evaluate an already-prepared workspace without applying a delta.
    ///
    /// Exposed for allocation audits and benchmarks.
    #[must_use]
    pub fn evaluate_prepared(snapshot: &CalcSnapshot, scratch: &ScratchEval) -> CalcOutput {
        evaluate_all(snapshot, scratch)
    }
}

fn next_snapshot_id() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn add_base_character(db: &mut ModDb, ir: &GameIr, input: &CalcBuildInput, level: u32) {
    let class = ir
        .passive_graph
        .classes
        .iter()
        .find(|class| class.class_id == input.class_id);
    let (base_str, base_dex, base_int) = class.map_or((7, 7, 7), |class| {
        (class.base_str, class.base_dex, class.base_int)
    });
    db.arrays.add_base(StatId::Str, f64::from(base_str));
    db.arrays.add_base(StatId::Dex, f64::from(base_dex));
    db.arrays.add_base(StatId::Int, f64::from(base_int));

    let level_f = f64::from(level);
    db.arrays
        .add_base(StatId::Life, LIFE_PER_LEVEL * level_f + LIFE_LEVEL_OFFSET);
    db.arrays
        .add_base(StatId::Mana, MANA_PER_LEVEL * level_f + MANA_LEVEL_OFFSET);
    db.arrays
        .add_base(StatId::Accuracy, ACCURACY_PER_LEVEL * (level_f - 1.0));
    db.arrays.add_base(StatId::Evasion, BASE_EVASION);
    db.arrays
        .add_base(StatId::CritMultiplier, BASE_CRIT_MULTIPLIER);
    db.arrays.add_base(StatId::FireResist, RESIST_PENALTY);
    db.arrays.add_base(StatId::ColdResist, RESIST_PENALTY);
    db.arrays.add_base(StatId::LightningResist, RESIST_PENALTY);
    db.arrays.add_base(StatId::ChaosResist, 0.0);
    // Base maximum resistances (`base_maximum_all_resistances_%`).
    db.arrays.add_base(StatId::FireResistMax, 75.0);
    db.arrays.add_base(StatId::ColdResistMax, 75.0);
    db.arrays.add_base(StatId::LightningResistMax, 75.0);
    db.arrays.add_base(StatId::ChaosResistMax, 75.0);
    db.arrays.add_base(StatId::Spirit, 0.0);
    db.arrays
        .add_base(StatId::PowerChargesMax, BASE_MAX_CHARGES);
    db.arrays
        .add_base(StatId::FrenzyChargesMax, BASE_MAX_CHARGES);
    db.arrays
        .add_base(StatId::EnduranceChargesMax, BASE_MAX_CHARGES);
    db.arrays.add_base(StatId::EnemyCurseLimit, 1.0);
}

/// Apply PoB2's default fixed campaign quest rewards.
///
/// Values come from `Data/QuestRewards.lua`: Candlemass grants +20 maximum
/// Life, the Molten Shrine grants 5% increased maximum Life, the Silent Hall
/// grants 5% increased maximum Mana, the three Spirit encounters grant 30, 30,
/// and 40 Spirit, and Beira/Blackjaw/Sisters of Garukhan each grant +10% to one
/// elemental resistance. Optional side-quest choices default to "Nothing" in
/// PoB2 and are not applied here.
fn add_quest_rewards(db: &mut ModDb, rewards: QuestRewards) {
    if !rewards.campaign {
        return;
    }
    db.arrays.add_base(StatId::Life, 20.0);
    db.arrays.add_inc(StatId::Life, 5.0);
    db.arrays.add_inc(StatId::Mana, 5.0);
    db.arrays.add_base(StatId::Spirit, 100.0);
    db.arrays.add_base(StatId::FireResist, 10.0);
    db.arrays.add_base(StatId::ColdResist, 10.0);
    db.arrays.add_base(StatId::LightningResist, 10.0);
}

fn weapon_condition_info(item_type: &str) -> Option<(&'static str, bool, bool)> {
    match item_type.to_ascii_lowercase().as_str() {
        "claw" => Some(("UsingClaw", true, true)),
        "dagger" => Some(("UsingDagger", true, true)),
        "wand" => Some(("UsingWand", false, true)),
        "one hand sword" | "sword" | "thrusting one hand sword" => Some(("UsingSword", true, true)),
        "one hand axe" | "axe" => Some(("UsingAxe", true, true)),
        "one hand mace" | "mace" => Some(("UsingMace", true, true)),
        "sceptre" => Some(("UsingSceptre", false, true)),
        "spear" => Some(("UsingSpear", true, true)),
        "flail" => Some(("UsingFlail", true, true)),
        "bow" => Some(("UsingBow", false, false)),
        "crossbow" => Some(("UsingCrossbow", false, false)),
        "staff" | "quarterstaff" => Some(("UsingStaff", true, false)),
        "warstaff" => Some(("UsingWarstaff", true, false)),
        "two hand sword" => Some(("UsingSword", true, false)),
        "two hand axe" => Some(("UsingAxe", true, false)),
        "two hand mace" => Some(("UsingMace", true, false)),
        "talisman" => Some(("UsingTalisman", true, false)),
        _ => None,
    }
}

fn populate_equipment_and_skill_conditions(
    ir: &GameIr,
    input: &CalcBuildInput,
    weapon_set: &WeaponSetResolution,
    skill: &SkillSnapshot,
    conditions: &mut ConditionTable,
) {
    let set = input.effective_weapon_set();
    let (main_item, off_item) = if set == 2 {
        (&input.items.weapon1_swap, &input.items.weapon2_swap)
    } else {
        (&input.items.weapon1, &input.items.weapon2)
    };
    if let Some(off) = off_item {
        let off_type = off.item_type.to_ascii_lowercase();
        let resolved_type = if off_type.is_empty() {
            find_base(ir, off)
                .map(|b| b.item_type.to_ascii_lowercase())
                .unwrap_or_default()
        } else {
            off_type
        };
        if resolved_type == "shield" || resolved_type == "buckler" {
            conditions.set_name(ir, "UsingShield", true);
        } else if resolved_type == "focus" {
            conditions.set_name(ir, "UsingFocus", true);
        }
    } else {
        conditions.set_name(ir, "OffHandIsEmpty", true);
    }

    if !weapon_set.main_hand.present || skill.is_unarmed_only {
        conditions.set_name(ir, "Unarmed", true);
        if off_item.is_none() && input.items.gloves.is_none() {
            conditions.set_name(ir, "Unencumbered", true);
        }
    } else if let Some((flag_name, melee, one_hand)) =
        weapon_condition_info(&weapon_set.main_hand.item_type)
    {
        conditions.set_name(ir, flag_name, true);
        if melee {
            conditions.set_name(ir, "UsingMeleeWeapon", true);
        }
        if one_hand {
            conditions.set_name(ir, "UsingOneHandedWeapon", true);
        } else {
            conditions.set_name(ir, "UsingTwoHandedWeapon", true);
        }
        let is_martial = |item: Option<&crate::weapon::ParsedItem>| {
            item.is_some_and(|it| {
                it.base_weapon.is_some()
                    || find_base(ir, it).is_some_and(|b| b.phys_max > 0.0 || b.aps_base > 0.0)
            })
        };
        if is_martial(main_item.as_ref()) || is_martial(off_item.as_ref()) {
            conditions.set_name(ir, "UsingMartialWeapon", true);
        }
    }

    if weapon_set.dual_wield && !skill.is_unarmed_only {
        conditions.set_name(ir, "DualWielding", true);
        if let Some((flag_name, melee, one_hand)) =
            weapon_condition_info(&weapon_set.off_hand.item_type)
        {
            conditions.set_name(ir, flag_name, true);
            if melee {
                conditions.set_name(ir, "UsingMeleeWeapon", true);
            }
            if one_hand {
                conditions.set_name(ir, "UsingOneHandedWeapon", true);
            } else {
                conditions.set_name(ir, "UsingTwoHandedWeapon", true);
            }
        }
    }

    if input.items.helmet.is_some() {
        conditions.set_name(ir, "UsingHelmet", true);
    }
    if input.items.body_armour.is_some() {
        conditions.set_name(ir, "UsingBody Armour", true);
    }
    if input.items.gloves.is_some() {
        conditions.set_name(ir, "UsingGloves", true);
    }
    if input.items.boots.is_some() {
        conditions.set_name(ir, "UsingBoots", true);
    }

    if !skill.is_triggered && !skill.is_trap && !skill.is_mine {
        if skill.is_attack {
            conditions.set_name(ir, "AttackedRecently", true);
        } else if skill.is_spell {
            conditions.set_name(ir, "CastSpellRecently", true);
        }
        if skill.skill_types.contains(&34) {
            conditions.set_name(ir, "UsedMovementSkillRecently", true);
        }
        if skill.skill_types.contains(&48) {
            conditions.set_name(ir, "Channelling", true);
        }
    }
}

fn add_tree_nodes(
    ir: &GameIr,
    db: &mut ModDb,
    input: &CalcBuildInput,
    set: u8,
    ctx: EvalContext,
    conditions: &mut ConditionTable,
    enemy_conditions: &ConditionTable,
) {
    let mut nodes = input.shared_nodes.to_vec();
    if set == 2 {
        nodes.extend_from_slice(&input.weapon_set2_nodes);
    } else {
        nodes.extend_from_slice(&input.weapon_set1_nodes);
    }
    for &node_id in &input.ascendancy_nodes {
        if !nodes.contains(&node_id) {
            nodes.push(node_id);
        }
    }
    for node_id in input.disconnected_allocations.iter() {
        if !nodes.contains(&node_id) {
            nodes.push(node_id);
        }
    }
    for node_id in nodes {
        let Some((mod_offset, mod_len)) =
            ir.passive_graph
                .node_mod_range(node_id, input.class_id, input.ascendancy_id)
        else {
            continue;
        };
        let start = mod_offset as usize;
        let end = start.saturating_add(mod_len as usize);
        let Some(mods) = ir.mods.get(start..end) else {
            continue;
        };
        for compiled in mods {
            db.add_mod_with_enemy(ir, *compiled, ctx, conditions, Some(enemy_conditions));
        }
    }
    // Flexible +5 STR/DEX/INT highway attribute pool assignments.
    if input.attribute_pool.str_count > 0 {
        db.arrays
            .add_base(StatId::Str, 5.0 * f64::from(input.attribute_pool.str_count));
    }
    if input.attribute_pool.dex_count > 0 {
        db.arrays
            .add_base(StatId::Dex, 5.0 * f64::from(input.attribute_pool.dex_count));
    }
    if input.attribute_pool.int_count > 0 {
        db.arrays
            .add_base(StatId::Int, 5.0 * f64::from(input.attribute_pool.int_count));
    }
}

fn add_loadout_1_0_mods(
    ir: &GameIr,
    db: &mut ModDb,
    input: &CalcBuildInput,
    set: u8,
    ctx: EvalContext,
    conditions: &mut ConditionTable,
    enemy_conditions: &ConditionTable,
) {
    for charm in input.charms.iter().take(crate::input::MAX_CHARMS) {
        if !charm.active {
            continue;
        }
        for compiled in &charm.mods {
            db.add_mod_with_enemy(ir, *compiled, ctx, conditions, Some(enemy_conditions));
        }
    }
    for flask in &input.flasks {
        if !flask.active {
            continue;
        }
        for compiled in &flask.mods {
            db.add_mod_with_enemy(ir, *compiled, ctx, conditions, Some(enemy_conditions));
        }
    }
    for skill in &input.persistent_spirit_skills {
        let enabled = if set == 2 {
            skill.active_in_ws2
        } else {
            skill.active_in_ws1
        };
        if !enabled {
            continue;
        }
        for compiled in &skill.mods {
            db.add_mod_with_enemy(ir, *compiled, ctx, conditions, Some(enemy_conditions));
        }
    }
}

fn build_multiplier_stat_links(ir: &GameIr) -> Vec<(u16, u32)> {
    let mut links = Vec::new();
    for (idx, name) in pob_ir::stat_ids::STAT_NAMES.iter().enumerate() {
        if let Some(var_name) = name.strip_prefix("Multiplier:")
            && let Some(var_id) = tag_string_id(ir, var_name)
            && let Ok(stat_u16) = u16::try_from(idx)
        {
            links.push((stat_u16, var_id));
        }
    }
    links
}

fn sync_charges_and_stat_multipliers(
    arrays: &mut ModDbArrays,
    conditions: &ConditionTable,
    multipliers: &mut MultiplierTable,
    earned_charges: ChargeOptInFlags,
    mult_ids: ChargeMultiplierIds,
    multiplier_stat_links: &[(u16, u32)],
) -> bool {
    let mut mutated = false;
    let mut set_mult = |id: u32, val: f64| {
        if id != u32::MAX && (multipliers.get(id) - val).abs() > 1e-12 {
            multipliers.set(id, val);
            mutated = true;
        }
    };

    for &(stat_u16, var_id) in multiplier_stat_links {
        let val = arrays.total_index(stat_u16 as usize);
        set_mult(var_id, val);
    }

    let power_min = arrays.base(StatId::PowerChargesMin).max(0.0);
    let power_max = arrays
        .override_value(StatId::PowerChargesMax)
        .unwrap_or_else(|| arrays.base(StatId::PowerChargesMax).max(0.0))
        .max(0.0);
    let frenzy_min = arrays.base(StatId::FrenzyChargesMin).max(0.0);
    let frenzy_max = arrays
        .override_value(StatId::FrenzyChargesMax)
        .unwrap_or_else(|| arrays.base(StatId::FrenzyChargesMax).max(0.0))
        .max(0.0);
    let endurance_min = arrays.base(StatId::EnduranceChargesMin).max(0.0);
    let endurance_max = arrays
        .override_value(StatId::EnduranceChargesMax)
        .unwrap_or_else(|| arrays.base(StatId::EnduranceChargesMax).max(0.0))
        .max(0.0);

    let use_power = earned_charges.use_power_charges
        || (mult_ids.use_power_cond != u32::MAX && conditions.get(mult_ids.use_power_cond));
    let use_frenzy = earned_charges.use_frenzy_charges
        || (mult_ids.use_frenzy_cond != u32::MAX && conditions.get(mult_ids.use_frenzy_cond));
    let use_endurance = earned_charges.use_endurance_charges
        || (mult_ids.use_endurance_cond != u32::MAX && conditions.get(mult_ids.use_endurance_cond));

    let mut power = if use_power {
        earned_charges
            .power_override
            .map(f64::from)
            .or_else(|| arrays.override_value(StatId::PowerCharges))
            .unwrap_or(power_max)
    } else {
        0.0
    };
    power = power.max(power_min.min(power_max));
    let removable_power = (power - power_min).max(0.0);
    let extra_power = if removable_power > 0.0 {
        arrays.base(StatId::MultiplierExtraConsumablePowerCharges)
    } else {
        0.0
    };

    let mut frenzy = if use_frenzy {
        earned_charges
            .frenzy_override
            .map(f64::from)
            .or_else(|| arrays.override_value(StatId::FrenzyCharges))
            .unwrap_or(frenzy_max)
    } else {
        0.0
    };
    frenzy = frenzy.max(frenzy_min.min(frenzy_max));
    let removable_frenzy = (frenzy - frenzy_min).max(0.0);

    let mut endurance = if use_endurance {
        earned_charges
            .endurance_override
            .map(f64::from)
            .or_else(|| arrays.override_value(StatId::EnduranceCharges))
            .unwrap_or(endurance_max)
    } else {
        0.0
    };
    endurance = endurance.max(endurance_min.min(endurance_max));
    let removable_endurance = (endurance - endurance_min).max(0.0);

    if power > 0.0 {
        arrays.set_override(StatId::PowerCharges, power);
    }
    if frenzy > 0.0 {
        arrays.set_override(StatId::FrenzyCharges, frenzy);
    }
    if endurance > 0.0 {
        arrays.set_override(StatId::EnduranceCharges, endurance);
    }

    set_mult(mult_ids.power, power);
    set_mult(mult_ids.power_max, power_max);
    set_mult(mult_ids.removable_power, removable_power + extra_power);
    set_mult(mult_ids.frenzy, frenzy);
    set_mult(mult_ids.removable_frenzy, removable_frenzy);
    set_mult(mult_ids.endurance, endurance);
    set_mult(mult_ids.removable_endurance, removable_endurance);
    set_mult(mult_ids.total, power + frenzy + endurance);
    set_mult(
        mult_ids.removable_total,
        removable_power + extra_power + removable_frenzy + removable_endurance,
    );
    mutated
}

fn populate_gem_tag_conditions(ir: &GameIr, skill: &SkillIr, out: &mut ConditionTable) {
    out.set_name(ir, "GemTag:all", true);
    let mut has_fire = false;
    let mut has_cold = false;
    let mut has_lightning = false;
    let mut has_area = false;
    let mut has_trap = false;
    let mut has_mine = false;
    let mut has_vaal = false;
    for tag in &skill.tags {
        let lower = tag.to_ascii_lowercase();
        if lower == "fire" {
            has_fire = true;
        } else if lower == "cold" {
            has_cold = true;
        } else if lower == "lightning" {
            has_lightning = true;
        } else if lower == "area" {
            has_area = true;
        } else if lower == "trap" {
            has_trap = true;
        } else if lower == "mine" {
            has_mine = true;
        } else if lower == "vaal" {
            has_vaal = true;
        }
        out.set_name(ir, &format!("GemTag:{lower}"), true);
    }
    if !skill.is_support {
        out.set_name(ir, "GemTag:grants_active_skill", true);
        out.set_name(ir, "GemTag:active skill", true);
        out.set_name(ir, "GemTag:skill", true);
    }
    if has_fire || has_cold || has_lightning {
        out.set_name(ir, "GemTag:elemental", true);
    }
    if has_area {
        out.set_name(ir, "GemTag:aoe", true);
    }
    if has_trap || has_mine {
        out.set_name(ir, "GemTag:trap or mine", true);
    }
    if !has_vaal {
        out.set_name(ir, "GemTag:non-vaal", true);
    }
    if !skill.name.is_empty() {
        out.set_name(
            ir,
            &format!("GemTag:{}", skill.name.to_ascii_lowercase()),
            true,
        );
    }
}

fn resolve_effective_gem_level_and_quality(
    ir: &GameIr,
    db: &ModDb,
    ctx: EvalContext,
    base_conditions: &ConditionTable,
    enemy_conditions: &ConditionTable,
    skill_input: &crate::input::ActiveSkillInput,
    apply_gem_bonuses: bool,
) -> (u16, u8) {
    let base_level = skill_input.effective_level();
    let Some(skill) = find_skill(ir, &skill_input.skill_id) else {
        return (base_level, skill_input.quality);
    };
    if !apply_gem_bonuses
        && !skill
            .tags
            .iter()
            .any(|tag| tag.eq_ignore_ascii_case("spell"))
    {
        // Item gem-level/quality bonuses are spell-scoped in practice, and
        // PoB2 keeps non-spell auxiliary groups (marks, buffs) at their
        // socketed gem level.
        return (base_level, skill_input.quality);
    }
    let mut gem_conds = base_conditions.clone();
    populate_gem_tag_conditions(ir, skill, &mut gem_conds);

    let applier = ModApplier::new(ctx, &gem_conds).with_enemy_conditions(enemy_conditions);
    let mut level_bonus = db.arrays.base(StatId::GemLevelBonus);
    let mut quality_bonus = db.arrays.base(StatId::GemQualityBonus);
    for compiled in &db.conditional {
        let stat = compiled.stat_id();
        if !matches!(stat, StatId::GemLevelBonus | StatId::GemQualityBonus)
            || compiled.mod_type != ModType::Base
        {
            continue;
        }
        if let ModDisposition::Apply(m) = applier.classify(ir, *compiled) {
            match stat {
                StatId::GemLevelBonus => level_bonus += f64::from(m.value),
                StatId::GemQualityBonus => quality_bonus += f64::from(m.value),
                _ => {}
            }
        }
    }

    let supported_qual_stat = StatId::from_name("SupportedGemQualityBonus");
    for support in &skill_input.supports {
        let Some(support_skill) = find_skill(ir, &support.skill_id) else {
            continue;
        };
        let check_slice = |offset: u32, len: u16, lvl: &mut f64, qual: &mut f64| {
            let start = offset as usize;
            let end = start.saturating_add(len as usize);
            for compiled in ir.mods.get(start..end).unwrap_or(&[]) {
                let stat = compiled.stat_id();
                if stat != StatId::SupportedGemLevelBonus && supported_qual_stat != Some(stat) {
                    continue;
                }
                if let ModDisposition::Apply(m) = applier.classify(ir, *compiled) {
                    if stat == StatId::SupportedGemLevelBonus {
                        *lvl += f64::from(m.value);
                    } else if supported_qual_stat == Some(stat) {
                        *qual += f64::from(m.value);
                    }
                }
            }
        };
        check_slice(
            support_skill.mod_offset,
            support_skill.mod_len,
            &mut level_bonus,
            &mut quality_bonus,
        );
        if let Some(stat_set) = support_skill.stat_sets.first() {
            check_slice(
                stat_set.mod_offset,
                stat_set.mod_len,
                &mut level_bonus,
                &mut quality_bonus,
            );
            if let Some(lvl_ir) = find_level(stat_set, support.level) {
                check_slice(
                    lvl_ir.mod_offset,
                    lvl_ir.mod_len,
                    &mut level_bonus,
                    &mut quality_bonus,
                );
            }
        }
    }

    let eff_level = if matches!(skill_input.source, GrantedSkillSource::UncutGem) {
        let raw = i32::from(base_level) + level_bonus.round() as i32;
        raw.clamp(1, 40) as u16
    } else {
        base_level
    };
    let eff_quality =
        (i32::from(skill_input.quality) + quality_bonus.round() as i32).clamp(0, 100) as u8;
    (eff_level, eff_quality)
}

#[allow(clippy::too_many_arguments)]
fn apply_quality_stats_for_skill(
    ir: &GameIr,
    db: &mut ModDb,
    stat_set: &StatSetIr,
    level: u16,
    quality: u8,
    ctx: EvalContext,
    conditions: &mut ConditionTable,
    enemy_conditions: &ConditionTable,
    global_effect_ids: Option<[u32; 4]>,
) {
    if quality == 0 || stat_set.quality_stats.is_empty() {
        return;
    }
    let level_idx = stat_set
        .levels
        .iter()
        .position(|l| l.level == level)
        .unwrap_or_else(|| stat_set.levels.len().saturating_sub(1));
    for q_stat in &stat_set.quality_stats {
        let delta = (f64::from(q_stat.per_quality) * f64::from(quality)).trunc();
        if delta == 0.0 {
            continue;
        }
        let start = q_stat.mod_offset as usize;
        let end = start.saturating_add(q_stat.mod_len as usize);
        for compiled in ir.mods.get(start..end).unwrap_or(&[]) {
            let mut scaled = *compiled;
            if compiled.mod_type == ModType::More && !q_stat.base_stat_values.is_empty() {
                let b = q_stat
                    .base_stat_values
                    .get(level_idx)
                    .copied()
                    .or_else(|| q_stat.base_stat_values.last().copied())
                    .map(f64::from)
                    .unwrap_or(0.0);
                let denom: f64 = 1.0 + b / 100.0;
                if denom.abs() > f64::EPSILON {
                    let extra_more = ((1.0 + (b + delta) / 100.0) / denom - 1.0) * 100.0;
                    scaled.value = (f64::from(compiled.value) * extra_more) as f32;
                } else {
                    continue;
                }
            } else {
                scaled.value = (f64::from(compiled.value) * delta) as f32;
            }
            if let Some(ids) = global_effect_ids {
                db.add_mod_with_global_effects(
                    ir,
                    scaled,
                    ctx,
                    conditions,
                    Some(enemy_conditions),
                    ids,
                );
            } else {
                db.add_mod_with_enemy(ir, scaled, ctx, conditions, Some(enemy_conditions));
            }
        }
    }
}

fn add_skill_mods(
    ir: &GameIr,
    db: &mut ModDb,
    input: &CalcBuildInput,
    (eff_level, eff_quality): (u16, u8),
    ctx: EvalContext,
    conditions: &mut ConditionTable,
    enemy_conditions: &ConditionTable,
) {
    let Some(skill) = find_skill(ir, &input.main_skill.skill_id) else {
        return;
    };
    for compiled in ir
        .mods
        .iter()
        .take(skill.mod_offset as usize + skill.mod_len as usize)
        .skip(skill.mod_offset as usize)
    {
        db.add_mod_with_enemy(ir, *compiled, ctx, conditions, Some(enemy_conditions));
    }
    if let Some(stat_set) = skill.stat_sets.get(input.main_skill.stat_set_idx) {
        for compiled in ir
            .mods
            .iter()
            .take(stat_set.mod_offset as usize + stat_set.mod_len as usize)
            .skip(stat_set.mod_offset as usize)
        {
            db.add_mod_with_enemy(ir, *compiled, ctx, conditions, Some(enemy_conditions));
        }
        if let Some(level) = find_level(stat_set, eff_level) {
            for compiled in ir
                .mods
                .iter()
                .take(level.mod_offset as usize + level.mod_len as usize)
                .skip(level.mod_offset as usize)
            {
                db.add_mod_with_enemy(ir, *compiled, ctx, conditions, Some(enemy_conditions));
            }
        }
        apply_quality_stats_for_skill(
            ir,
            db,
            stat_set,
            eff_level,
            eff_quality,
            ctx,
            conditions,
            enemy_conditions,
            None,
        );
    }
    for support in &input.main_skill.supports {
        let Some(support_skill) = find_skill(ir, &support.skill_id) else {
            continue;
        };
        for compiled in ir
            .mods
            .iter()
            .take(support_skill.mod_offset as usize + support_skill.mod_len as usize)
            .skip(support_skill.mod_offset as usize)
        {
            db.add_mod_with_enemy(ir, *compiled, ctx, conditions, Some(enemy_conditions));
        }
        if let Some(stat_set) = support_skill.stat_sets.first() {
            for compiled in ir
                .mods
                .iter()
                .take(stat_set.mod_offset as usize + stat_set.mod_len as usize)
                .skip(stat_set.mod_offset as usize)
            {
                db.add_mod_with_enemy(ir, *compiled, ctx, conditions, Some(enemy_conditions));
            }
            if let Some(level) = find_level(stat_set, support.level) {
                for compiled in ir
                    .mods
                    .iter()
                    .take(level.mod_offset as usize + level.mod_len as usize)
                    .skip(level.mod_offset as usize)
                {
                    db.add_mod_with_enemy(ir, *compiled, ctx, conditions, Some(enemy_conditions));
                }
            }
            apply_quality_stats_for_skill(
                ir,
                db,
                stat_set,
                support.level,
                support.quality,
                ctx,
                conditions,
                enemy_conditions,
                None,
            );
        }
    }
}

fn scale_buff_value(val: f64, scale: f64, round_to_nearest: bool) -> f64 {
    if (scale - 1.0).abs() < 1e-12 {
        return val;
    }
    if val.floor() != val {
        // Fractional highPrecision scalar: PoB2 floors at 2 decimals.
        (val * scale * 100.0).floor() / 100.0
    } else if round_to_nearest {
        (val * scale).round()
    } else {
        lua_trunc(lua_round_dec_f64(val * scale, 2))
    }
}

fn apply_scaled_enemy_curse_mod(
    debuffs: &mut EnemyDebuffs,
    stat: StatId,
    mod_type: ModType,
    val: f64,
) {
    match (stat, mod_type) {
        (StatId::ChaosResist, ModType::Base) => debuffs.res_delta[DamageType::Chaos.index()] += val,
        (StatId::FireResist, ModType::Base) => debuffs.res_delta[DamageType::Fire.index()] += val,
        (StatId::ColdResist, ModType::Base) => debuffs.res_delta[DamageType::Cold.index()] += val,
        (StatId::LightningResist, ModType::Base) => {
            debuffs.res_delta[DamageType::Lightning.index()] += val;
        }
        (StatId::ElementalResist, ModType::Base) => {
            debuffs.res_delta[DamageType::Fire.index()] += val;
            debuffs.res_delta[DamageType::Cold.index()] += val;
            debuffs.res_delta[DamageType::Lightning.index()] += val;
        }
        (StatId::IgnoreArmour, ModType::Base) => debuffs.ignore_armour += val,
        // Exposure mods carry the magnitude as a positive base value; in PoB
        // they subtract from the corresponding enemy resistance.
        (StatId::FireExposure, ModType::Base) => {
            debuffs.res_delta[DamageType::Fire.index()] -= val;
        }
        (StatId::ColdExposure, ModType::Base) => {
            debuffs.res_delta[DamageType::Cold.index()] -= val;
        }
        (StatId::LightningExposure, ModType::Base) => {
            debuffs.res_delta[DamageType::Lightning.index()] -= val;
        }
        (StatId::SelfCritMultiplier, ModType::Base) => debuffs.self_crit_mult_base += val,
        (StatId::SelfCritMultiplier, ModType::Inc) => debuffs.self_crit_mult_inc += val,
        (StatId::DamageTaken, ModType::Inc) => {
            for slot in &mut debuffs.damage_taken_inc {
                *slot += val;
            }
        }
        (StatId::DamageTaken, ModType::More) => {
            for slot in &mut debuffs.damage_taken_more {
                *slot *= 1.0 + val / 100.0;
            }
        }
        (StatId::ElementalDamageTaken, ModType::Inc) => {
            for dt in [DamageType::Fire, DamageType::Cold, DamageType::Lightning] {
                debuffs.damage_taken_inc[dt.index()] += val;
            }
        }
        (StatId::ElementalDamageTaken, ModType::More) => {
            for dt in [DamageType::Fire, DamageType::Cold, DamageType::Lightning] {
                debuffs.damage_taken_more[dt.index()] *= 1.0 + val / 100.0;
            }
        }
        (StatId::PhysicalDamageTaken, ModType::Inc) => {
            debuffs.damage_taken_inc[DamageType::Physical.index()] += val;
        }
        (StatId::PhysicalDamageTaken, ModType::More) => {
            debuffs.damage_taken_more[DamageType::Physical.index()] *= 1.0 + val / 100.0;
        }
        (StatId::FireDamageTaken, ModType::Inc) => {
            debuffs.damage_taken_inc[DamageType::Fire.index()] += val;
        }
        (StatId::FireDamageTaken, ModType::More) => {
            debuffs.damage_taken_more[DamageType::Fire.index()] *= 1.0 + val / 100.0;
        }
        (StatId::ColdDamageTaken, ModType::Inc) => {
            debuffs.damage_taken_inc[DamageType::Cold.index()] += val;
        }
        (StatId::ColdDamageTaken, ModType::More) => {
            debuffs.damage_taken_more[DamageType::Cold.index()] *= 1.0 + val / 100.0;
        }
        (StatId::LightningDamageTaken, ModType::Inc) => {
            debuffs.damage_taken_inc[DamageType::Lightning.index()] += val;
        }
        (StatId::LightningDamageTaken, ModType::More) => {
            debuffs.damage_taken_more[DamageType::Lightning.index()] *= 1.0 + val / 100.0;
        }
        (StatId::ChaosDamageTaken, ModType::Inc) => {
            debuffs.damage_taken_inc[DamageType::Chaos.index()] += val;
        }
        (StatId::ChaosDamageTaken, ModType::More) => {
            debuffs.damage_taken_more[DamageType::Chaos.index()] *= 1.0 + val / 100.0;
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn add_auxiliary_skills(
    ir: &GameIr,
    base_db: &ModDb,
    main_db: &mut ModDb,
    input: &CalcBuildInput,
    granted_aux: &[ActiveSkillInput],
    weapon_set: &WeaponSetResolution,
    set: u8,
    main_ctx: EvalContext,
    conditions: &mut ConditionTable,
    enemy_conditions: &ConditionTable,
) -> (f64, EnemyDebuffs, Option<ManaRemnants>) {
    let mut total_spirit_reserved = 0.0_f64;
    let mut debuffs = EnemyDebuffs::default();
    let mut mana_remnants: Option<ManaRemnants> = None;
    if input.auxiliary_skills.is_empty() && granted_aux.is_empty() {
        return (total_spirit_reserved, debuffs, mana_remnants);
    }

    let buff_id = tag_string_id(ir, "Buff").unwrap_or(u32::MAX);
    let aura_id = tag_string_id(ir, "Aura").unwrap_or(u32::MAX);
    let curse_id = tag_string_id(ir, "Curse").unwrap_or(u32::MAX);
    let debuff_id = tag_string_id(ir, "Debuff").unwrap_or(u32::MAX);

    let curse_limit = main_db.arrays.base(StatId::EnemyCurseLimit).max(1.0) as usize;
    let mark_limit = StatId::from_name("EnemyMarkLimit")
        .map_or(1.0, |s| main_db.arrays.base(s))
        .max(1.0) as usize;
    let mut curses_applied = 0_usize;
    let mut marks_applied = 0_usize;

    for aux in input.auxiliary_skills.iter().chain(granted_aux) {
        let Some(skill) = find_skill(ir, &aux.skill_id) else {
            continue;
        };
        let (eff_level, mut eff_quality) = resolve_effective_gem_level_and_quality(
            ir,
            base_db,
            main_ctx,
            conditions,
            enemy_conditions,
            aux,
            false,
        );
        // Tree-granted skills are not socketed gems: PoB2 keeps their
        // quality at zero regardless of gear gem-quality bonuses.
        if matches!(aux.source, GrantedSkillSource::AscendancyGranted) {
            eff_quality = 0;
        }
        let aux_snap = resolve_skill(ir, aux, eff_level);
        let aux_ctx = build_context(&aux_snap, weapon_set, set);
        let mut aux_db = base_db.clone();
        let mut aux_conds = conditions.clone();
        let mut global_mods_buffer: Vec<(CompiledMod, u32)> = Vec::new();

        let collect_mods = |offset: u32,
                            len: u16,
                            target_db: &mut ModDb,
                            conds: &mut ConditionTable,
                            globals: &mut Vec<(CompiledMod, u32)>| {
            let start = offset as usize;
            let end = start.saturating_add(len as usize);
            for compiled in ir.mods.get(start..end).unwrap_or(&[]) {
                let ge = compiled.tags(&ir.tags).iter().find_map(|t| match *t {
                    pob_ir::Tag::GlobalEffect { effect_type_id } => Some(effect_type_id),
                    _ => None,
                });
                if let Some(effect_id) = ge {
                    globals.push((*compiled, effect_id));
                } else {
                    target_db.add_mod_with_enemy(
                        ir,
                        *compiled,
                        aux_ctx,
                        conds,
                        Some(enemy_conditions),
                    );
                }
            }
        };

        collect_mods(
            skill.mod_offset,
            skill.mod_len,
            &mut aux_db,
            &mut aux_conds,
            &mut global_mods_buffer,
        );
        let stat_set = skill.stat_sets.get(aux.stat_set_idx);
        let mut base_flat_spirit = 0.0_f64;
        let mut res_mult = 1.0_f64;
        if let Some(ss) = stat_set {
            collect_mods(
                ss.mod_offset,
                ss.mod_len,
                &mut aux_db,
                &mut aux_conds,
                &mut global_mods_buffer,
            );
            if let Some(lvl_ir) = find_level(ss, eff_level) {
                base_flat_spirit = f64::from(lvl_ir.spirit_cost);
                if lvl_ir.reservation_multiplier != 0.0 {
                    res_mult *= 1.0 + f64::from(lvl_ir.reservation_multiplier) / 100.0;
                }
                collect_mods(
                    lvl_ir.mod_offset,
                    lvl_ir.mod_len,
                    &mut aux_db,
                    &mut aux_conds,
                    &mut global_mods_buffer,
                );
            } else {
                base_flat_spirit = f64::from(ss.spirit_cost);
            }
            if eff_quality > 0 && !ss.quality_stats.is_empty() {
                let level_idx = ss
                    .levels
                    .iter()
                    .position(|l| l.level == eff_level)
                    .unwrap_or_else(|| ss.levels.len().saturating_sub(1));
                for q_stat in &ss.quality_stats {
                    // PoB2 `calcLib.buildSkillInstanceStats` truncates each
                    // quality contribution (`math.modf(perQuality * quality)`).
                    let delta = (f64::from(q_stat.per_quality) * f64::from(eff_quality)).trunc();
                    if delta == 0.0 {
                        continue;
                    }
                    let start = q_stat.mod_offset as usize;
                    let end = start.saturating_add(q_stat.mod_len as usize);
                    for compiled in ir.mods.get(start..end).unwrap_or(&[]) {
                        let mut scaled = *compiled;
                        if compiled.mod_type == ModType::More && !q_stat.base_stat_values.is_empty()
                        {
                            let b = q_stat
                                .base_stat_values
                                .get(level_idx)
                                .copied()
                                .or_else(|| q_stat.base_stat_values.last().copied())
                                .map(f64::from)
                                .unwrap_or(0.0);
                            let denom: f64 = 1.0 + b / 100.0;
                            if denom.abs() > f64::EPSILON {
                                let extra_more =
                                    ((1.0 + (b + delta) / 100.0) / denom - 1.0) * 100.0;
                                scaled.value = (f64::from(compiled.value) * extra_more) as f32;
                            } else {
                                continue;
                            }
                        } else {
                            scaled.value = (f64::from(compiled.value) * delta) as f32;
                        }
                        if let Some(effect_id) =
                            compiled.tags(&ir.tags).iter().find_map(|t| match *t {
                                pob_ir::Tag::GlobalEffect { effect_type_id } => {
                                    Some(effect_type_id)
                                }
                                _ => None,
                            })
                        {
                            global_mods_buffer.push((scaled, effect_id));
                        } else {
                            aux_db.add_mod_with_enemy(
                                ir,
                                scaled,
                                aux_ctx,
                                &mut aux_conds,
                                Some(enemy_conditions),
                            );
                        }
                    }
                }
            }
        }
        for support in &aux.supports {
            let Some(sup_skill) = find_skill(ir, &support.skill_id) else {
                continue;
            };
            collect_mods(
                sup_skill.mod_offset,
                sup_skill.mod_len,
                &mut aux_db,
                &mut aux_conds,
                &mut global_mods_buffer,
            );
            if let Some(sup_ss) = sup_skill.stat_sets.first() {
                collect_mods(
                    sup_ss.mod_offset,
                    sup_ss.mod_len,
                    &mut aux_db,
                    &mut aux_conds,
                    &mut global_mods_buffer,
                );
                if let Some(sup_lvl) = find_level(sup_ss, support.level) {
                    if sup_lvl.spirit_cost > 0.0 {
                        aux_db
                            .arrays
                            .add_base(StatId::ExtraSpirit, f64::from(sup_lvl.spirit_cost));
                    }
                    if sup_lvl.reservation_multiplier != 0.0 {
                        res_mult *= 1.0 + f64::from(sup_lvl.reservation_multiplier) / 100.0;
                    }
                    collect_mods(
                        sup_lvl.mod_offset,
                        sup_lvl.mod_len,
                        &mut aux_db,
                        &mut aux_conds,
                        &mut global_mods_buffer,
                    );
                }
                apply_quality_stats_for_skill(
                    ir,
                    &mut aux_db,
                    sup_ss,
                    support.level,
                    support.quality,
                    aux_ctx,
                    &mut aux_conds,
                    enemy_conditions,
                    None,
                );
            }
        }

        // Compute Spirit reservation matching `CalcDefence.lua:203-281`.
        let has_reservation = aux_ctx.skill_types.contains(SKILL_TYPE_HAS_RESERVATION)
            && !aux_ctx
                .skill_types
                .contains(SKILL_TYPE_RESERVATION_BECOMES_COST);
        if has_reservation {
            base_flat_spirit += aux_db.arrays.base(StatId::ExtraSpirit);
            if let Some(rm_stat) = StatId::from_name("ReservationMultiplier") {
                res_mult *= aux_db.arrays.raw_more(rm_stat);
            }
            let res_mult_floored = (res_mult * 10_000.0).floor() / 10_000.0;
            let base_flat_val = base_flat_spirit * res_mult_floored;
            let inc =
                aux_db.arrays.inc(StatId::SpiritReserved) + aux_db.arrays.inc(StatId::Reserved);
            let more = lua_round_dec(
                aux_db.arrays.raw_more(StatId::SpiritReserved)
                    * aux_db.arrays.raw_more(StatId::Reserved),
                2,
            );
            let efficiency = (aux_db.arrays.inc(StatId::SpiritReservationEfficiency)
                + aux_db.arrays.inc(StatId::ReservationEfficiency))
            .max(-100.0);
            let eff_more = lua_round_dec(
                aux_db.arrays.raw_more(StatId::SpiritReservationEfficiency)
                    * aux_db.arrays.raw_more(StatId::ReservationEfficiency),
                2,
            );
            if more > 0.0 && inc > -100.0 && base_flat_val != 0.0 && eff_more > 0.0 {
                let reserved = lua_round_f64(
                    base_flat_val * (100.0 + inc) / 100.0 * more
                        / (1.0 + efficiency / 100.0)
                        / eff_more,
                )
                .max(0.0);
                total_spirit_reserved += reserved;
            }
        }

        let cooldown_ms = aux_db
            .arrays
            .base(StatId::ManaRemnantsSpawnRemnantOnCritVsElementalAilmentEnemyEveryXMs);
        if cooldown_ms > 0.0 {
            let remnant_effect = (1.0 + aux_db.arrays.inc(StatId::RemnantEffect) / 100.0)
                * combined_more(&aux_db.arrays, &[StatId::RemnantEffect]);
            let mana = (aux_db.arrays.base(StatId::ManaGainPerRemnant) * remnant_effect).floor();
            if mana > 0.0 && mana_remnants.is_none_or(|current| mana > current.mana) {
                mana_remnants = Some(ManaRemnants {
                    mana,
                    cooldown_s: cooldown_ms / 1000.0,
                });
            }
        }

        let is_aura = aux_ctx.skill_types.contains(SKILL_TYPE_AURA);
        let is_mark = aux_ctx.skill_types.contains(SKILL_TYPE_MARK);
        let has_player_buff = global_mods_buffer
            .iter()
            .any(|&(_, eid)| eid == buff_id || eid == aura_id);
        let has_curse_effect = global_mods_buffer.iter().any(|&(_, eid)| eid == curse_id);
        let has_debuff_effect = global_mods_buffer.iter().any(|&(_, eid)| eid == debuff_id);

        if has_player_buff {
            let short_name = skill.name.replace(' ', "");
            conditions.set_name(ir, &format!("AffectedBy{short_name}"), true);
            if skill.id == "ChargeRegulationPlayer" {
                conditions.set_name(ir, "AffectedByChargeInfusion", true);
            }
            if is_aura {
                conditions.set_name(ir, "AffectedByAura", true);
            }
        }

        let aura_on_self_stat = StatId::from_name("AuraEffectOnSelf");
        let buff_scale = {
            let inc = if is_aura {
                aux_db.arrays.inc(StatId::AuraEffect)
                    + aux_db.arrays.inc(StatId::BuffEffect)
                    + aux_db.arrays.inc(StatId::BuffEffectOnSelf)
                    + aura_on_self_stat.map_or(0.0, |s| aux_db.arrays.inc(s))
            } else {
                aux_db.arrays.inc(StatId::BuffEffect) + aux_db.arrays.inc(StatId::BuffEffectOnSelf)
            };
            let more = if is_aura {
                lua_round_dec(
                    aux_db.arrays.raw_more(StatId::AuraEffect)
                        * aux_db.arrays.raw_more(StatId::BuffEffect)
                        * aux_db.arrays.raw_more(StatId::BuffEffectOnSelf)
                        * aura_on_self_stat.map_or(1.0, |s| aux_db.arrays.raw_more(s)),
                    2,
                )
            } else {
                lua_round_dec(
                    aux_db.arrays.raw_more(StatId::BuffEffect)
                        * aux_db.arrays.raw_more(StatId::BuffEffectOnSelf),
                    2,
                )
            };
            (1.0 + inc / 100.0) * more
        };

        // Curses and marks are limit-bound; exposure-style debuffs are not
        // curses in PoB and must not consume the curse slot.
        let curse_effect_allowed = if has_curse_effect {
            if is_mark {
                if marks_applied < mark_limit {
                    marks_applied += 1;
                    true
                } else {
                    false
                }
            } else if curses_applied < curse_limit {
                curses_applied += 1;
                true
            } else {
                false
            }
        } else {
            false
        };
        let curse_allowed = curse_effect_allowed || has_debuff_effect;

        let curse_scale = if curse_allowed {
            let mut inc = aux_db.arrays.inc(StatId::CurseEffect);
            if is_aura {
                inc += aux_db.arrays.inc(StatId::AuraEffect);
            }
            // PoB also folds the generic `Magnitude` modifier into curse
            // scaling (`CalcPerform.lua`: `More(CurseEffect) * mod(Magnitude)`).
            let magnitude_mod = (1.0 + aux_db.arrays.inc(StatId::Magnitude) / 100.0)
                * lua_round_dec(aux_db.arrays.raw_more(StatId::Magnitude), 2);
            let mut more =
                lua_round_dec(aux_db.arrays.raw_more(StatId::CurseEffect), 2) * magnitude_mod;
            if !is_mark && input.enemy_config.enemy_is_unique {
                more *= 0.5;
            }
            (1.0 + inc / 100.0) * more
        } else {
            0.0
        };

        // Debuffs (exposure, etc.) scale by DebuffEffect x Magnitude in PoB,
        // with no curse limit and no unique-enemy curse halving.
        let debuff_scale = {
            let mod_of = |name: &str| -> f64 {
                StatId::from_name(name).map_or(1.0, |stat| {
                    (1.0 + aux_db.arrays.inc(stat) / 100.0)
                        * lua_round_dec(aux_db.arrays.raw_more(stat), 2)
                })
            };
            let compact_name: String = skill.name.chars().filter(|c| !c.is_whitespace()).collect();
            mod_of("DebuffEffect")
                * mod_of("Magnitude")
                * mod_of(&format!("{compact_name}Magnitude"))
        };

        let player_ids = [buff_id, aura_id, u32::MAX, u32::MAX];
        for (mut compiled, effect_id) in global_mods_buffer {
            if effect_id == buff_id || effect_id == aura_id {
                if compiled.mod_type != ModType::Flag {
                    compiled.value =
                        scale_buff_value(f64::from(compiled.value), buff_scale, false) as f32;
                }
                main_db.add_mod_with_global_effects(
                    ir,
                    compiled,
                    main_ctx,
                    conditions,
                    Some(enemy_conditions),
                    player_ids,
                );
            } else if (effect_id == curse_id && curse_effect_allowed)
                || (effect_id == debuff_id && has_debuff_effect)
            {
                let applier = ModApplier::new(main_ctx, conditions)
                    .with_enemy_conditions(enemy_conditions)
                    .with_global_effect_ids([curse_id, debuff_id, u32::MAX, u32::MAX]);
                if let ModDisposition::Apply(m) = applier.classify(ir, compiled) {
                    let scale = if effect_id == debuff_id {
                        debuff_scale
                    } else {
                        curse_scale
                    };
                    let stat_name = m.stat_id().as_str();
                    let scaled_val = if let Some(element) = stat_name.strip_suffix("Exposure") {
                        // PoB2 `CalcPerform.lua` exposure pass: raw magnitude
                        // plus flat extra exposure, scaled by exposure effect,
                        // then halved against Unique enemies
                        // (`ExposureEffectOnSelf`).
                        let element_effect = StatId::from_name(&format!("{element}ExposureEffect"));
                        let inc = StatId::from_name("ExposureEffect")
                            .map_or(0.0, |s| aux_db.arrays.inc(s))
                            + element_effect.map_or(0.0, |s| aux_db.arrays.inc(s));
                        let more = StatId::from_name("ExposureEffect")
                            .map_or(1.0, |s| aux_db.arrays.raw_more(s))
                            * element_effect.map_or(1.0, |s| aux_db.arrays.raw_more(s));
                        let extra = StatId::from_name("ExtraExposure")
                            .map_or(0.0, |s| aux_db.arrays.base(s))
                            + StatId::from_name(&format!("Extra{element}Exposure"))
                                .map_or(0.0, |s| aux_db.arrays.base(s));
                        let mut magnitude =
                            ((f64::from(m.value) + extra) * (1.0 + inc / 100.0) * more).floor();
                        if input.enemy_config.enemy_is_unique {
                            magnitude = (magnitude * 0.5).floor();
                        }
                        magnitude
                    } else {
                        scale_buff_value(f64::from(m.value), scale, true)
                    };
                    apply_scaled_enemy_curse_mod(&mut debuffs, m.stat_id(), m.mod_type, scaled_val);
                }
            }
        }
    }

    (total_spirit_reserved, debuffs, mana_remnants)
}

/// Mirror `CalcDefence.lua`'s Arcane Surge handling: when the character has
/// Arcane Surge (tree/item flag or an earned condition), PoB synthesizes the
/// buff itself — cast speed, regeneration and optional spell damage MORE —
/// scaled by Arcane Surge effect.
fn apply_arcane_surge_buff(
    ir: &GameIr,
    db: &mut ModDb,
    ctx: EvalContext,
    conditions: &mut ConditionTable,
) {
    let has_arcane_surge = db.arrays.flag(StatId::ConditionArcaneSurge)
        || [
            "ArcaneSurge",
            "Condition:ArcaneSurge",
            "AffectedByArcaneSurge",
        ]
        .iter()
        .any(|name| tag_string_id(ir, name).is_some_and(|id| conditions.get(id)));
    if !has_arcane_surge {
        return;
    }
    conditions.set_name(ir, "AffectedByArcaneSurge", true);
    let effect = 1.0
        + (db.arrays.inc(StatId::ArcaneSurgeEffect) + db.arrays.inc(StatId::BuffEffectOnSelf))
            / 100.0;
    let max_or = |arrays: &ModDbArrays, name: &str, default: f64| -> f64 {
        StatId::from_name(name)
            .and_then(|s| arrays.max(s))
            .unwrap_or(default)
    };
    let regen_more = max_or(&db.arrays, "ArcaneSurgeManaRegen", 20.0) * effect;
    let cast_speed_inc = max_or(&db.arrays, "ArcaneSurgeCastSpeed", 15.0) * effect;
    let surge_damage = max_or(&db.arrays, "ArcaneSurgeDamage", 0.0) * effect;
    let life_regen_variant = db.arrays.flag(StatId::ArcaneSurgeLifeRegen);
    let add = |db: &mut ModDb,
               conditions: &mut ConditionTable,
               stat: StatId,
               mod_type: ModType,
               value: f64,
               flags: ModFlags| {
        db.add_mod(
            ir,
            CompiledMod {
                stat: stat.as_u16(),
                mod_type,
                value: value as f32,
                flags: flags.bits(),
                keyword_flags: 0,
                tag_offset: 0,
                tag_len: 0,
            },
            ctx,
            conditions,
        );
    };
    if life_regen_variant {
        add(
            db,
            conditions,
            StatId::LifeRegen,
            ModType::More,
            regen_more,
            ModFlags::empty(),
        );
    } else {
        add(
            db,
            conditions,
            StatId::ManaRegen,
            ModType::More,
            regen_more,
            ModFlags::empty(),
        );
    }
    add(
        db,
        conditions,
        StatId::Speed,
        ModType::Inc,
        cast_speed_inc,
        ModFlags::Cast,
    );
    if surge_damage != 0.0 {
        add(
            db,
            conditions,
            StatId::Damage,
            ModType::More,
            surge_damage,
            ModFlags::Spell,
        );
    }
}

fn find_skill<'a>(ir: &'a GameIr, id: &str) -> Option<&'a SkillIr> {
    ir.skills.iter().find(|skill| {
        skill.id.eq_ignore_ascii_case(id)
            || skill.name.eq_ignore_ascii_case(id)
            || skill.gem_id.eq_ignore_ascii_case(id)
    })
}

fn find_level(stat_set: &StatSetIr, level: u16) -> Option<&SkillLevelIr> {
    stat_set
        .levels
        .iter()
        .find(|entry| entry.level == level)
        .or_else(|| stat_set.levels.last())
}

fn resolve_skill(
    ir: &GameIr,
    input: &crate::input::ActiveSkillInput,
    effective_level: u16,
) -> SkillSnapshot {
    let Some(skill) = find_skill(ir, &input.skill_id) else {
        return SkillSnapshot::default();
    };
    let stat_set = skill.stat_sets.get(input.stat_set_idx);
    let level = stat_set.and_then(|set| find_level(set, effective_level));
    let tags_lower: Vec<String> = skill
        .tags
        .iter()
        .map(|tag| tag.to_ascii_lowercase())
        .collect();
    let has_tag = |name: &str| tags_lower.iter().any(|tag| tag == name);
    let is_attack = has_tag("attack") || has_tag("attack_skill");
    let is_spell = has_tag("spell");
    let is_melee = has_tag("melee");
    let is_projectile = has_tag("projectile");
    let is_trap = has_tag("trap");
    let is_hit = !has_tag("aura") && !has_tag("aura_skill");
    let mut keyword_flags = KeywordFlags::Hit;
    for tag in &tags_lower {
        match tag.as_str() {
            "attack" => keyword_flags |= KeywordFlags::Attack,
            "spell" => keyword_flags |= KeywordFlags::Spell,
            "trap" => keyword_flags |= KeywordFlags::Trap,
            "mine" => keyword_flags |= KeywordFlags::Mine,
            "totem" => keyword_flags |= KeywordFlags::Totem,
            "minion" => keyword_flags |= KeywordFlags::Minion,
            "physical" => keyword_flags |= KeywordFlags::Physical,
            "fire" => keyword_flags |= KeywordFlags::Fire,
            "cold" => keyword_flags |= KeywordFlags::Cold,
            "lightning" => keyword_flags |= KeywordFlags::Lightning,
            "chaos" => keyword_flags |= KeywordFlags::Chaos,
            "poison" => keyword_flags |= KeywordFlags::Poison,
            "bleed" => keyword_flags |= KeywordFlags::Bleed,
            "ignite" => keyword_flags |= KeywordFlags::Ignite,
            "aura" => keyword_flags |= KeywordFlags::Aura,
            "curse" => keyword_flags |= KeywordFlags::Curse,
            _ => {}
        }
    }

    let mut base_min = [0.0_f64; 5];
    let mut base_max = [0.0_f64; 5];
    if let Some(level) = level {
        base_min[DamageType::Physical.index()] = f64::from(level.flat_phys_min);
        base_max[DamageType::Physical.index()] = f64::from(level.flat_phys_max);
        base_min[DamageType::Lightning.index()] = f64::from(level.flat_lightning_min);
        base_max[DamageType::Lightning.index()] = f64::from(level.flat_lightning_max);
        base_min[DamageType::Cold.index()] = f64::from(level.flat_cold_min);
        base_max[DamageType::Cold.index()] = f64::from(level.flat_cold_max);
        base_min[DamageType::Fire.index()] = f64::from(level.flat_fire_min);
        base_max[DamageType::Fire.index()] = f64::from(level.flat_fire_max);
        base_min[DamageType::Chaos.index()] = f64::from(level.flat_chaos_min);
        base_max[DamageType::Chaos.index()] = f64::from(level.flat_chaos_max);
        // The extractor also preserves PoB's mapped level modifiers. When a
        // flat damage stat has a mapping, that modifier is already inserted
        // into the skill ModDb; the flat field is only a fallback for stats
        // that have no such mapping.
        let start = level.mod_offset as usize;
        let end = start.saturating_add(level.mod_len as usize);
        let level_mods = ir.mods.get(start..end).unwrap_or(&[]);
        for damage_type in DamageType::ALL {
            let index = damage_type.index();
            for (value, stat) in [
                (&mut base_min[index], damage_min_stat(damage_type)),
                (&mut base_max[index], damage_max_stat(damage_type)),
            ] {
                if *value != 0.0
                    && level_mods.iter().any(|m| {
                        m.stat_id() == stat
                            && m.mod_type == ModType::Base
                            && m.tag_len == 0
                            && f64::from(m.value) == *value
                    })
                {
                    *value = 0.0;
                }
            }
        }
    }

    let base_crit = f64::from(level.map_or_else(
        || stat_set.map_or(0.0, |set| set.crit_chance),
        |level| {
            if level.crit_chance > 0.0 {
                level.crit_chance
            } else {
                stat_set.map_or(0.0, |set| set.crit_chance)
            }
        },
    ));
    let damage_multiplier = level
        .map(|level| {
            if level.damage_multiplier > 0.0 {
                level.damage_multiplier
            } else {
                1.0
            }
        })
        .unwrap_or(1.0);
    let cast_time = stat_set.map_or(1.0, |set| f64::from(set.cast_time.max(0.0)));
    let mana_cost = level.map_or_else(
        || stat_set.map_or(0.0, |set| f64::from(set.mana_cost)),
        |level| {
            if level.mana_cost > 0.0 {
                f64::from(level.mana_cost)
            } else {
                stat_set.map_or(0.0, |set| f64::from(set.mana_cost))
            }
        },
    );
    let spirit_cost = stat_set.map_or(0.0, |set| f64::from(set.spirit_cost));
    let req_level = level.map_or(0, |level| level.req_level);
    let is_unarmed_only =
        !skill.weapon_types.is_empty() && skill.weapon_types.iter().all(|w| w == "None");
    let is_triggered = skill.is_trigger || has_tag("triggered");
    let is_mine = has_tag("mine");

    SkillSnapshot {
        is_area: stat_set.is_some_and(|set| set.is_area),
        name: skill.name.clone(),
        base_crit,
        attack_speed_multiplier: stat_set.map_or(0.0, |set| f64::from(set.attack_speed_multiplier)),
        damage_multiplier,
        cast_time,
        mana_cost,
        spirit_cost,
        level: effective_level,
        req_level,
        base_min,
        base_max,
        conversion: [[0.0; 5]; 5],
        gain: [[0.0; 5]; 5],
        is_attack,
        is_melee,
        is_projectile,
        is_spell,
        is_trap,
        is_hit,
        cannot_be_evaded: stat_set.is_some_and(|set| set.cannot_be_evaded),
        can_cull: stat_set.is_some_and(|set| set.can_cull),
        show_average: stat_set.is_some_and(|set| set.show_average),
        cooldown: stat_set.map_or(0.0, |set| f64::from(set.cooldown.max(0.0))),
        stored_uses: stat_set.map_or(0, |set| set.stored_uses),
        hit_time_multiplier: stat_set
            .map_or(0.0, |set| f64::from(set.hit_time_multiplier.max(0.0))),
        min_channel_time: stat_set.map_or(0.0, |set| f64::from(set.min_channel_time.max(0.0))),
        is_unarmed_only,
        is_triggered,
        is_mine,
        skill_types: skill.skill_types.clone(),
        keyword_flags,
    }
}

/// Post-support ailment capability of a build's main skill.
///
/// Mirrors the calculator's effective flags without a full evaluation:
/// support mods such as Elemental Focus (`CannotFreeze`) block the supported
/// skill even when the base skill deals Cold damage or gear grants freeze
/// chance. Used by the optimizer/exporter to gate ailment-earned buffs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AilmentCapability {
    pub can_freeze: bool,
    pub can_electrocute: bool,
    pub can_pin: bool,
}

impl AilmentCapability {
    #[must_use]
    pub const fn any(self) -> bool {
        self.can_freeze || self.can_electrocute || self.can_pin
    }
}

/// Scan skill/support/gear/tree mods for post-support ailment capability.
#[must_use]
pub fn main_skill_ailment_capability(ir: &GameIr, input: &CalcBuildInput) -> AilmentCapability {
    let mut cannot_freeze = false;
    let mut cannot_electrocute = false;
    let mut cannot_pin = false;
    let mut cold_damage = false;
    let mut lightning_damage = false;
    let mut phys_damage = false;
    let mut freeze_trigger = false;
    let mut electrocute_trigger = false;
    let mut pin_trigger = false;

    let scan = |mods: &[CompiledMod],
                cannot_freeze: &mut bool,
                cannot_electrocute: &mut bool,
                cannot_pin: &mut bool,
                cold_damage: &mut bool,
                lightning_damage: &mut bool,
                phys_damage: &mut bool,
                freeze_trigger: &mut bool,
                electrocute_trigger: &mut bool,
                pin_trigger: &mut bool| {
        for m in mods {
            if m.value <= 0.0 && m.mod_type != ModType::Flag {
                continue;
            }
            match m.stat_id() {
                StatId::CannotFreeze | StatId::ColdCannotFreeze => *cannot_freeze = true,
                StatId::CannotElectrocute => *cannot_electrocute = true,
                StatId::CannotPin => *cannot_pin = true,
                StatId::ColdMin | StatId::ColdMax => *cold_damage = true,
                StatId::LightningMin | StatId::LightningMax => *lightning_damage = true,
                StatId::PhysicalMin | StatId::PhysicalMax => *phys_damage = true,
                StatId::FreezeChance => *freeze_trigger = true,
                StatId::ElectrocuteBuildup => *electrocute_trigger = true,
                StatId::AggravateBleedingOnPinChance => *pin_trigger = true,
                _ => {}
            }
        }
    };
    let slice = |offset: u32, len: u16| -> &[CompiledMod] {
        let start = offset as usize;
        ir.mods
            .get(start..start.saturating_add(len as usize))
            .unwrap_or(&[])
    };

    if let Some(skill) = find_skill(ir, &input.main_skill.skill_id) {
        scan(
            slice(skill.mod_offset, skill.mod_len),
            &mut cannot_freeze,
            &mut cannot_electrocute,
            &mut cannot_pin,
            &mut cold_damage,
            &mut lightning_damage,
            &mut phys_damage,
            &mut freeze_trigger,
            &mut electrocute_trigger,
            &mut pin_trigger,
        );
        if let Some(ss) = skill.stat_sets.get(input.main_skill.stat_set_idx) {
            scan(
                slice(ss.mod_offset, ss.mod_len),
                &mut cannot_freeze,
                &mut cannot_electrocute,
                &mut cannot_pin,
                &mut cold_damage,
                &mut lightning_damage,
                &mut phys_damage,
                &mut freeze_trigger,
                &mut electrocute_trigger,
                &mut pin_trigger,
            );
            if let Some(level) = find_level(ss, input.main_skill.level) {
                cold_damage |= level.flat_cold_max > 0.0;
                lightning_damage |= level.flat_lightning_max > 0.0;
                phys_damage |= level.flat_phys_max > 0.0;
                scan(
                    slice(level.mod_offset, level.mod_len),
                    &mut cannot_freeze,
                    &mut cannot_electrocute,
                    &mut cannot_pin,
                    &mut cold_damage,
                    &mut lightning_damage,
                    &mut phys_damage,
                    &mut freeze_trigger,
                    &mut electrocute_trigger,
                    &mut pin_trigger,
                );
            }
        }
    }
    // Supports (post-support effective flags live here).
    for support in &input.main_skill.supports {
        let Some(sup) = find_skill(ir, &support.skill_id) else {
            continue;
        };
        scan(
            slice(sup.mod_offset, sup.mod_len),
            &mut cannot_freeze,
            &mut cannot_electrocute,
            &mut cannot_pin,
            &mut cold_damage,
            &mut lightning_damage,
            &mut phys_damage,
            &mut freeze_trigger,
            &mut electrocute_trigger,
            &mut pin_trigger,
        );
        if let Some(ss) = sup.stat_sets.first() {
            scan(
                slice(ss.mod_offset, ss.mod_len),
                &mut cannot_freeze,
                &mut cannot_electrocute,
                &mut cannot_pin,
                &mut cold_damage,
                &mut lightning_damage,
                &mut phys_damage,
                &mut freeze_trigger,
                &mut electrocute_trigger,
                &mut pin_trigger,
            );
            if let Some(level) = find_level(ss, support.level) {
                scan(
                    slice(level.mod_offset, level.mod_len),
                    &mut cannot_freeze,
                    &mut cannot_electrocute,
                    &mut cannot_pin,
                    &mut cold_damage,
                    &mut lightning_damage,
                    &mut phys_damage,
                    &mut freeze_trigger,
                    &mut electrocute_trigger,
                    &mut pin_trigger,
                );
            }
        }
    }
    // Gear/tree trigger chances (forced ailment rolls) — still subject to the
    // support blocks above.
    for (_, item) in input.items.iter() {
        for mods in [&item.local_mods, &item.global_mods] {
            for m in mods.iter() {
                if m.value > 0.0 {
                    match m.stat_id() {
                        StatId::FreezeChance => freeze_trigger = true,
                        StatId::ElectrocuteBuildup => electrocute_trigger = true,
                        StatId::AggravateBleedingOnPinChance => pin_trigger = true,
                        _ => {}
                    }
                }
            }
        }
    }
    for nid in input.nodes_for_set(input.effective_weapon_set()) {
        if let Some((offset, len)) =
            ir.passive_graph
                .node_mod_range(nid, input.class_id, input.ascendancy_id)
        {
            for m in slice(offset, len) {
                if m.value > 0.0 {
                    match m.stat_id() {
                        StatId::FreezeChance => freeze_trigger = true,
                        StatId::ElectrocuteBuildup => electrocute_trigger = true,
                        StatId::AggravateBleedingOnPinChance => pin_trigger = true,
                        _ => {}
                    }
                }
            }
        }
    }

    AilmentCapability {
        can_freeze: !cannot_freeze && (cold_damage || freeze_trigger),
        can_electrocute: !cannot_electrocute && (lightning_damage || electrocute_trigger),
        can_pin: !cannot_pin && phys_damage && pin_trigger,
    }
}

fn build_context(skill: &SkillSnapshot, weapons: &WeaponSetResolution, set: u8) -> EvalContext {
    let mut flags = ModFlags::Hit | weapons.main_hand.flags | weapons.off_hand.flags;
    let mut keywords = skill.keyword_flags;
    let mut skill_types = SkillTypes::default();
    for id in &skill.skill_types {
        skill_types.insert(*id);
    }
    if skill.is_attack {
        flags |= ModFlags::Attack;
        keywords |= KeywordFlags::Attack;
        if weapons.main_hand.flags.contains(ModFlags::Bow) {
            keywords |= KeywordFlags::Bow;
        }
    } else {
        // PoB grants `ModFlag.Cast` to every non-attack skill
        // (`CalcActiveSkill.lua` skillModFlags construction); without it all
        // cast-speed (`Speed` with Cast flag) modifiers are dropped.
        flags |= ModFlags::Cast;
        if skill.is_spell {
            flags |= ModFlags::Spell;
            keywords |= KeywordFlags::Spell;
        }
    }
    if skill.is_melee {
        flags |= ModFlags::Melee | ModFlags::MeleeHit;
        keywords |= KeywordFlags::Physical;
    }
    if skill.is_projectile {
        flags |= ModFlags::Projectile;
    }
    if skill.is_area {
        flags |= ModFlags::Area;
    }
    if skill.is_trap {
        keywords |= KeywordFlags::Trap;
    }
    EvalContext {
        mod_flags: flags,
        keyword_flags: keywords,
        skill_types,
        weapon_set: set,
        is_attack: skill.is_attack,
        is_melee: skill.is_melee,
        is_projectile: skill.is_projectile,
        is_spell: skill.is_spell,
        is_trap: skill.is_trap,
        is_hit: skill.is_hit,
        enemy_actor_id: u32::MAX,
        enemy_distance: 15,
    }
}

static CONVERSION_STATS: std::sync::OnceLock<[[Vec<StatId>; 5]; 5]> = std::sync::OnceLock::new();
static GAIN_STATS: std::sync::OnceLock<[[Vec<StatId>; 5]; 5]> = std::sync::OnceLock::new();

fn build_conversion(_ir: &GameIr, arrays: &ModDbArrays) -> [[f64; 5]; 5] {
    let table = CONVERSION_STATS.get_or_init(|| {
        std::array::from_fn(|from_i| {
            let from = DamageType::ALL[from_i];
            let from_name = from.stat_prefix();
            std::array::from_fn(|to_i| {
                let to = DamageType::ALL[to_i];
                let to_name = to.stat_prefix();
                let mut candidates = vec![
                    format!("DamageConvertTo{to_name}"),
                    format!("{from_name}DamageConvertTo{to_name}"),
                    format!("SkillDamageConvertTo{to_name}"),
                    format!("Skill{from_name}DamageConvertTo{to_name}"),
                ];
                if from.is_elemental() {
                    candidates.push(format!("ElementalDamageConvertTo{to_name}"));
                    candidates.push(format!("SkillElementalDamageConvertTo{to_name}"));
                }
                if from != DamageType::Chaos {
                    candidates.push(format!("NonChaosDamageConvertTo{to_name}"));
                    candidates.push(format!("SkillNonChaosDamageConvertTo{to_name}"));
                }
                candidates
                    .into_iter()
                    .filter_map(|name| StatId::from_name(&name))
                    .collect()
            })
        })
    });
    let mut conversion = [[0.0_f64; 5]; 5];
    for from in DamageType::ALL {
        for to in DamageType::ALL {
            let total: f64 = table[from.index()][to.index()]
                .iter()
                .map(|&stat| arrays.base(stat))
                .sum();
            conversion[from.index()][to.index()] = total.max(0.0);
        }
        let total: f64 = conversion[from.index()].iter().sum();
        if total > 100.0 {
            let factor = 100.0 / total;
            for value in &mut conversion[from.index()] {
                *value *= factor;
            }
        }
    }
    conversion
}

fn build_gain(_ir: &GameIr, arrays: &ModDbArrays) -> [[f64; 5]; 5] {
    let table = GAIN_STATS.get_or_init(|| {
        std::array::from_fn(|from_i| {
            let from = DamageType::ALL[from_i];
            let from_name = from.stat_prefix();
            std::array::from_fn(|to_i| {
                let to = DamageType::ALL[to_i];
                let to_name = to.stat_prefix();
                let mut candidates = vec![
                    format!("DamageGainAs{to_name}"),
                    format!("{from_name}DamageGainAs{to_name}"),
                    format!("SkillDamageGainAs{to_name}"),
                    format!("Skill{from_name}DamageGainAs{to_name}"),
                ];
                if from.is_elemental() {
                    candidates.push(format!("ElementalDamageGainAs{to_name}"));
                    candidates.push(format!("SkillElementalDamageGainAs{to_name}"));
                }
                if from != DamageType::Chaos {
                    candidates.push(format!("NonChaosDamageGainAs{to_name}"));
                    candidates.push(format!("SkillNonChaosDamageGainAs{to_name}"));
                }
                candidates
                    .into_iter()
                    .filter_map(|name| StatId::from_name(&name))
                    .collect()
            })
        })
    });
    let mut gain = [[0.0_f64; 5]; 5];
    for from in DamageType::ALL {
        for to in DamageType::ALL {
            let total: f64 = table[from.index()][to.index()]
                .iter()
                .map(|&stat| arrays.base(stat))
                .sum();
            gain[from.index()][to.index()] = total.max(0.0);
        }
    }
    gain
}

fn collect_item_requirements(
    ir: &GameIr,
    equipment: &EquipmentSet,
    set: u8,
) -> Vec<ItemRequirement> {
    let mut requirements = Vec::new();
    for (slot, item) in equipment.iter() {
        if (set == 1 && matches!(slot, ItemSlot::Weapon1Swap | ItemSlot::Weapon2Swap))
            || (set == 2 && matches!(slot, ItemSlot::Weapon1 | ItemSlot::Weapon2))
        {
            continue;
        }
        let base = find_base(ir, item);
        let required_level = if item.required_level > 0 {
            item.required_level
        } else {
            base.map_or(0, |base| base.req_level)
        };
        let req_strength = if item.req_strength > 0 {
            item.req_strength
        } else {
            base.map_or(0, |base| base.req_str)
        };
        let req_dexterity = if item.req_dexterity > 0 {
            item.req_dexterity
        } else {
            base.map_or(0, |base| base.req_dex)
        };
        let req_intelligence = if item.req_intelligence > 0 {
            item.req_intelligence
        } else {
            base.map_or(0, |base| base.req_int)
        };
        requirements.push(ItemRequirement {
            slot,
            required_level,
            req_strength,
            req_dexterity,
            req_intelligence,
        });
    }
    requirements
}

fn find_base<'a>(
    ir: &'a GameIr,
    item: &crate::weapon::ParsedItem,
) -> Option<&'a pob_ir::schema::BaseItemIr> {
    let name = if !item.base_name.is_empty() {
        item.base_name.as_str()
    } else {
        ir.uniques
            .iter()
            .find(|unique| unique.name.eq_ignore_ascii_case(&item.unique_name))
            .map_or("", |unique| unique.base_name.as_str())
    };
    ir.bases
        .iter()
        .find(|base| base.name.eq_ignore_ascii_case(name))
}

/// Compute accuracy, accuracy vs enemy, capped hit chance, and excess hit chance (`Condition:HitChanceCanExceed100`).
fn compute_accuracy_and_hit(
    arrays: &ModDbArrays,
    enemy: EnemyConfig,
    skill: &SkillSnapshot,
    dexterity: f64,
) -> (f64, f64) {
    if skill.cannot_be_evaded || !skill.is_attack {
        return (100.0, 0.0);
    }
    let accuracy_base = arrays.base(StatId::Accuracy) + dexterity * ACCURACY_PER_DEX;
    let accuracy = (accuracy_base
        * (1.0 + arrays.inc(StatId::Accuracy) / 100.0)
        * lua_round_dec(arrays.raw_more(StatId::Accuracy), 2))
    .floor()
    .max(0.0);
    let distance = f64::from(enemy.enemy_distance) / 10.0;
    let distance_capped = (distance * 10.0).clamp(20.0, 90.0);
    let accuracy_penalty_mod = (1.0 + arrays.inc(StatId::AccuracyPenalty) / 100.0)
        * lua_round_dec(arrays.raw_more(StatId::AccuracyPenalty), 2);
    let max_penalty = (90.0 * accuracy_penalty_mod).floor();
    let accuracy_penalty = 1.0 - ((distance_capped - 20.0) / (90.0 - 20.0)) * max_penalty / 100.0;
    let accuracy_vs_enemy = (accuracy * accuracy_penalty).floor().max(0.0);
    let enemy_eva = f64::from(enemy.enemy_evasion);
    let capped = hit_chance(enemy_eva, accuracy_vs_enemy);
    let excess = if arrays.flag(StatId::ConditionHitChanceCanExceed100)
        && hit_chance(enemy_eva, accuracy) >= 100.0
    {
        let raw_uncapped = ((accuracy_vs_enemy * 1.25) / (accuracy_vs_enemy + enemy_eva * 0.3)
            * 100.0)
            .round()
            .max(5.0);
        if raw_uncapped > 100.0 {
            lua_round_dec_f64(raw_uncapped - 100.0, 2)
        } else {
            0.0
        }
    } else {
        0.0
    };
    (capped, excess)
}

fn sync_fixpoint_multipliers(snapshot: &CalcSnapshot, scratch: &mut ScratchEval) {
    let mut mutated = sync_charges_and_stat_multipliers(
        &mut scratch.arrays,
        &scratch.conditions,
        &mut scratch.multipliers,
        snapshot.earned_charges,
        snapshot.mult_ids,
        &snapshot.multiplier_stat_links,
    );
    if snapshot.mult_ids.excess_hit_chance != u32::MAX
        && scratch.arrays.flag(StatId::ConditionHitChanceCanExceed100)
        && snapshot.skill.is_attack
        && !snapshot.skill.cannot_be_evaded
    {
        let dex = lua_round(scratch.arrays.total(StatId::Dex)).max(0.0);
        let (_, excess) =
            compute_accuracy_and_hit(&scratch.arrays, snapshot.enemy, &snapshot.skill, dex);
        let id = snapshot.mult_ids.excess_hit_chance;
        if (scratch.multipliers.get(id) - excess).abs() > 1e-12 {
            scratch.multipliers.set(id, excess);
            mutated = true;
        }
    }
    if mutated {
        scratch.multipliers_dirty = true;
    }
}

/// Evaluate dynamic (`PerStat`, `Multiplier`, `Threshold`) modifiers with a
/// bounded 2-pass fixpoint check so coupled chains (e.g. Int -> Str -> Life)
/// converge with zero heap allocations.
fn resolve_dynamic_mods_fixpoint(
    snapshot: &CalcSnapshot,
    delta_dynamic: &[DynamicMod],
    scratch: &mut ScratchEval,
) {
    let total_dynamic = snapshot.dense.dynamic.len() + delta_dynamic.len();
    if total_dynamic == 0 {
        return;
    }
    sync_fixpoint_multipliers(snapshot, scratch);
    scratch.dynamic_values.clear();
    // `PerStat`/`PercentStat` tags read PoB's final actor output, so resolve
    // them against the derived resource pools rather than the raw dense
    // totals (which lack item-slot flats and attribute bonuses).
    let pools = compute_resource_pools(&snapshot.gear, &scratch.arrays);

    // Pass 1: evaluate and apply dynamic modifiers while recording their values.
    for dynamic in snapshot.dense.dynamic.iter().chain(delta_dynamic.iter()) {
        if let Some(value) = dynamic.evaluate(&scratch.arrays, &scratch.multipliers, &pools) {
            if scratch.dynamic_values.len() < scratch.dynamic_values.capacity() {
                scratch.dynamic_values.push(value);
            }
            scratch.apply_dynamic_mod_tracked(dynamic, value);
        } else if scratch.dynamic_values.len() < scratch.dynamic_values.capacity() {
            scratch.dynamic_values.push(f64::NAN);
        }
    }

    sync_fixpoint_multipliers(snapshot, scratch);
    let next_pools = compute_resource_pools(&snapshot.gear, &scratch.arrays);
    let pools_changed = (next_pools.life - pools.life).abs() > 1e-9
        || (next_pools.mana - pools.mana).abs() > 1e-9
        || (next_pools.energy_shield - pools.energy_shield).abs() > 1e-9;

    // Check whether any dynamic modifier changed after Pass 1.
    scratch.dynamic_values_next.clear();
    let mut changed = false;
    for (idx, dynamic) in snapshot
        .dense
        .dynamic
        .iter()
        .chain(delta_dynamic.iter())
        .enumerate()
    {
        let next = dynamic
            .evaluate(&scratch.arrays, &scratch.multipliers, &next_pools)
            .unwrap_or(f64::NAN);
        if scratch.dynamic_values_next.len() < scratch.dynamic_values_next.capacity() {
            scratch.dynamic_values_next.push(next);
        }
        if let Some(&prev) = scratch.dynamic_values.get(idx) {
            let differed = match (prev.is_nan(), next.is_nan()) {
                (true, true) => false,
                (false, false) => (next - prev).abs() > 1e-9,
                _ => true,
            };
            if differed {
                changed = true;
            }
        }
    }

    if !changed && !pools_changed {
        return;
    }

    // Pass 2 (bounded): roll back Pass 1 and apply the converged Pass 2 values.
    scratch.rollback_dynamic();
    for (idx, dynamic) in snapshot
        .dense
        .dynamic
        .iter()
        .chain(delta_dynamic.iter())
        .enumerate()
    {
        if let Some(&value) = scratch.dynamic_values_next.get(idx)
            && !value.is_nan()
        {
            scratch.apply_dynamic_mod_tracked(dynamic, value);
        }
    }
}

/// Normalize outgoing defence conversion rates from a single source pool so
/// their sum never exceeds 100%.
///
/// Resource index order: `[Armour, Evasion, EnergyShield, Life, Mana, Ward]`.
/// When multiple targets from the same source exceed 100% total conversion,
/// every target rate is scaled proportionally by `100.0 / total`.
#[must_use]
pub fn normalize_defence_conversion_row(rates: [f64; 6]) -> ([f64; 6], f64) {
    let mut out = rates.map(|rate| rate.clamp(0.0, 100.0));
    let total: f64 = out.iter().sum();
    if total > 100.0 {
        let factor = 100.0 / total;
        for value in &mut out {
            *value *= factor;
        }
        (out, 100.0)
    } else {
        (out, total)
    }
}

/// Apply multi-target defence/pool conversions and gains to `[Armour, Evasion,
/// EnergyShield, Life, Mana, Ward]` base values, normalizing any source row
/// whose outgoing conversion sum exceeds 100%.
fn apply_defence_conversions(arrays: &ModDbArrays, bases: [f64; 6]) -> [f64; 6] {
    // Indices: 0=Armour, 1=Evasion, 2=EnergyShield, 3=Life, 4=Mana, 5=Ward.
    let ar_to_ev = arrays.base(StatId::ArmourConvertToEvasion);
    let ev_to_ar = arrays.base(StatId::EvasionConvertToArmour);
    let ev_gain_ar = arrays.base(StatId::EvasionGainAsArmour);
    let es_to_mana = if arrays.flag(StatId::EnergyShieldCannotBeConverted) {
        0.0
    } else {
        arrays.base(StatId::EnergyShieldConvertToMana)
    };
    let life_to_ar = arrays.base(StatId::LifeConvertToArmour);
    let life_to_es = arrays.base(StatId::LifeConvertToEnergyShield);
    let life_gain_ar = arrays.base(StatId::LifeGainAsArmour);
    let life_gain_es = arrays.base(StatId::LifeGainAsEnergyShield);
    let life_gain_ward = arrays.base(StatId::LifeGainAsWard);
    let mana_gain_ar = arrays.base(StatId::ManaGainAsArmour);
    let mana_gain_es = arrays.base(StatId::ManaGainAsEnergyShield);

    // Zero-cost fast path when no defence conversion or gain mods are present.
    if ar_to_ev == 0.0
        && ev_to_ar == 0.0
        && ev_gain_ar == 0.0
        && es_to_mana == 0.0
        && life_to_ar == 0.0
        && life_to_es == 0.0
        && life_gain_ar == 0.0
        && life_gain_es == 0.0
        && life_gain_ward == 0.0
        && mana_gain_ar == 0.0
        && mana_gain_es == 0.0
    {
        return bases;
    }

    let raw_conv: [[f64; 6]; 6] = [
        [0.0, ar_to_ev, 0.0, 0.0, 0.0, 0.0],
        [ev_to_ar, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, es_to_mana, 0.0],
        [life_to_ar, 0.0, life_to_es, 0.0, 0.0, 0.0],
        [0.0; 6],
        [0.0; 6],
    ];
    let gains: [[f64; 6]; 6] = [
        [0.0; 6],
        [ev_gain_ar.max(0.0), 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0; 6],
        [
            life_gain_ar.max(0.0),
            0.0,
            life_gain_es.max(0.0),
            0.0,
            0.0,
            life_gain_ward.max(0.0),
        ],
        [
            mana_gain_ar.max(0.0),
            0.0,
            mana_gain_es.max(0.0),
            0.0,
            0.0,
            0.0,
        ],
        [0.0; 6],
    ];

    let mut result = bases;
    for source in 0..6 {
        let (conv_row, total_conv) = normalize_defence_conversion_row(raw_conv[source]);
        let src_base = bases[source];
        if src_base <= 0.0 {
            continue;
        }
        for target in 0..6 {
            if source == target {
                continue;
            }
            let rate = conv_row[target] + gains[source][target];
            if rate > 0.0 {
                let converted = src_base * rate / 100.0;
                // PoB rounds gains from resource pools before applying the
                // target defence's increases; equipment defence stays fractional.
                result[target] += match source {
                    3 | 4 => lua_round_f64(converted),
                    _ => converted,
                };
            }
        }
        if total_conv > 0.0 {
            result[source] = src_base * (100.0 - total_conv) / 100.0;
        }
    }
    result
}

fn combined_more(arrays: &ModDbArrays, stats: &[StatId]) -> f64 {
    let mut product = 1.0_f64;
    for stat in stats {
        product *= arrays.raw_more(*stat);
    }
    lua_round_dec(product, 2)
}

fn damage_inc(arrays: &ModDbArrays, damage_type: DamageType) -> f64 {
    let mut inc = arrays.inc(StatId::Damage);
    inc += match damage_type {
        DamageType::Physical => arrays.inc(StatId::PhysicalDamage),
        DamageType::Lightning => arrays.inc(StatId::LightningDamage),
        DamageType::Cold => arrays.inc(StatId::ColdDamage),
        DamageType::Fire => arrays.inc(StatId::FireDamage),
        DamageType::Chaos => arrays.inc(StatId::ChaosDamage),
    };
    if damage_type.is_elemental() {
        inc += arrays.inc(StatId::ElementalDamage);
    }
    1.0 + inc / 100.0
}

fn damage_min_stat(damage_type: DamageType) -> StatId {
    match damage_type {
        DamageType::Physical => StatId::PhysicalMin,
        DamageType::Lightning => StatId::LightningMin,
        DamageType::Cold => StatId::ColdMin,
        DamageType::Fire => StatId::FireMin,
        DamageType::Chaos => StatId::ChaosMin,
    }
}

fn damage_max_stat(damage_type: DamageType) -> StatId {
    match damage_type {
        DamageType::Physical => StatId::PhysicalMax,
        DamageType::Lightning => StatId::LightningMax,
        DamageType::Cold => StatId::ColdMax,
        DamageType::Fire => StatId::FireMax,
        DamageType::Chaos => StatId::ChaosMax,
    }
}

/// PoB2 scales flat added damage by `Added<Type>Damage` / `AddedDamage`
/// modifiers. The vendored 0_5 data exposes no such stat names (verified
/// against `ir.rktv`), so the multiplier is always `1.0` today.
fn added_damage_multiplier(_arrays: &ModDbArrays, _damage_type: DamageType) -> f64 {
    1.0
}

fn damage_more(snapshot: &CalcSnapshot, arrays: &ModDbArrays, damage_type: DamageType) -> f64 {
    let mut stats = [StatId::Damage; 3];
    stats[1] = match damage_type {
        DamageType::Physical => StatId::PhysicalDamage,
        DamageType::Lightning => StatId::LightningDamage,
        DamageType::Cold => StatId::ColdDamage,
        DamageType::Fire => StatId::FireDamage,
        DamageType::Chaos => StatId::ChaosDamage,
    };
    if !damage_type.is_elemental() {
        stats[2] = StatId::Damage;
    } else {
        stats[2] = StatId::ElementalDamage;
    }
    let count = if damage_type.is_elemental() { 3 } else { 2 };
    // PoB2 rounds each modifier group's `More` product separately and then
    // multiplies the groups. Modelling that per stat avoids rounding the
    // combined product a second time (e.g. 0.5 x 0.25 must stay 0.125).
    let mut product = 1.0_f64;
    for stat in &stats[..count] {
        let skill_index = SKILL_DAMAGE_MORE_STATS
            .iter()
            .position(|s| s == stat)
            .unwrap();
        let skill = snapshot.skill_damage_more[skill_index];
        if skill == 0.0 {
            return 0.0;
        }
        product *= lua_round_dec(skill, 2) * lua_round_dec(arrays.raw_more(*stat) / skill, 2);
    }
    product
}

fn hit_chance(evasion: f64, accuracy: f64) -> f64 {
    if accuracy < 0.0 {
        return 5.0;
    }
    let raw = (accuracy * 1.25) / (accuracy + evasion * 0.3) * 100.0;
    raw.round().clamp(5.0, 100.0)
}

fn monster_hit_chance(evasion: f64, accuracy: f64) -> f64 {
    if accuracy < 0.0 {
        return 5.0;
    }
    let raw = (1.0 - (0.95 * evasion) / (evasion + 4.0 * accuracy)) * 100.0;
    raw.round().clamp(5.0, 100.0)
}

fn deflect_chance(deflection: f64, accuracy: f64) -> f64 {
    if deflection < 1.0 {
        return 0.0;
    }
    let chance_to_not_deflect = accuracy / (accuracy + deflection * 0.12) * 150.0 - 50.0;
    (100.0 - chance_to_not_deflect.round()).clamp(0.0, DEFLECT_CHANCE_CAP)
}

fn armour_reduction_f(armour: f64, raw: f64) -> f64 {
    if armour == 0.0 && raw == 0.0 {
        0.0
    } else if armour < 0.0 {
        let armour = -armour;
        -((armour / (armour + raw * ARMOUR_RATIO)) * 100.0)
    } else {
        (armour / (armour + raw * ARMOUR_RATIO)) * 100.0
    }
}

fn armour_reduction_f64(armour: f64, raw: f64) -> f64 {
    if armour == 0.0 && raw == 0.0 {
        0.0
    } else if armour < 0.0 {
        -((-armour / (-armour + raw * ARMOUR_RATIO)) * 100.0)
    } else {
        (armour / (armour + raw * ARMOUR_RATIO)) * 100.0
    }
}

/// PoB2 `calcPenResist`: penetration cannot push resistance below the minimum.
fn calc_pen_resist_f64(resist: f64, min_pen: f64, pen: f64) -> f64 {
    if resist > min_pen {
        (resist - pen).max(min_pen)
    } else {
        resist
    }
}

/// Effective hit multiplier from enemy armour and resistances, matching
/// `CalcOffence.lua`'s `env.mode_effective` block.
fn hit_mitigation(
    snapshot: &CalcSnapshot,
    arrays: &ModDbArrays,
    enemy: EnemyConfig,
    damage_type: DamageType,
    hit_avg: f64,
    is_crit: bool,
) -> f64 {
    let debuffs = &snapshot.enemy_debuffs;
    let idx = damage_type.index();
    let effective = match damage_type {
        DamageType::Physical => {
            let eff_armour = (f64::from(enemy.enemy_armour) - debuffs.ignore_armour).max(0.0);
            let armour_reduction = armour_reduction_f64(eff_armour, hit_avg.max(0.0));
            let ignore_armour =
                (arrays.base(StatId::ChanceToIgnoreEnemyArmour) / 100.0).clamp(0.0, 1.0);
            let mut reduction = arrays.base(StatId::EnemyPhysicalDamageReduction)
                + armour_reduction * (1.0 - ignore_armour);
            reduction = reduction.clamp(-NEG_ARMOUR_DAMAGE_BONUS_CAP, ENEMY_PHYS_REDUCTION_CAP);
            let ignore_pdr = arrays
                .base(StatId::ChanceToIgnoreEnemyPhysicalDamageReduction)
                .clamp(0.0, 100.0)
                / 100.0;
            if reduction > 0.0 && ignore_pdr > 0.0 {
                reduction *= 1.0 - ignore_pdr;
            }
            reduction
        }
        DamageType::Fire => {
            let res = f64::from(enemy.enemy_fire_res) + debuffs.res_delta[idx];
            if is_crit && snapshot.ignore_non_neg_ele_res_on_crit && res >= 0.0 {
                0.0
            } else {
                let pen = arrays.base(StatId::FirePenetration)
                    + arrays.base(StatId::ElementalPenetration);
                let min_pen = arrays.base(StatId::ElementalPenetrationMinimum);
                calc_pen_resist_f64(res, min_pen, pen)
            }
        }
        DamageType::Cold => {
            let res = f64::from(enemy.enemy_cold_res) + debuffs.res_delta[idx];
            if is_crit && snapshot.ignore_non_neg_ele_res_on_crit && res >= 0.0 {
                0.0
            } else {
                let pen = arrays.base(StatId::ColdPenetration)
                    + arrays.base(StatId::ElementalPenetration);
                let min_pen = arrays.base(StatId::ElementalPenetrationMinimum);
                calc_pen_resist_f64(res, min_pen, pen)
            }
        }
        DamageType::Lightning => {
            let res = f64::from(enemy.enemy_lightning_res) + debuffs.res_delta[idx];
            if is_crit && snapshot.ignore_non_neg_ele_res_on_crit && res >= 0.0 {
                0.0
            } else {
                let pen = arrays.base(StatId::LightningPenetration)
                    + arrays.base(StatId::ElementalPenetration);
                let min_pen = arrays.base(StatId::ElementalPenetrationMinimum);
                calc_pen_resist_f64(res, min_pen, pen)
            }
        }
        DamageType::Chaos => calc_pen_resist_f64(
            f64::from(enemy.enemy_chaos_res) + debuffs.res_delta[idx],
            0.0,
            arrays.base(StatId::ChaosPenetration),
        ),
    };
    let taken_mult = (1.0 + debuffs.damage_taken_inc[idx] / 100.0)
        * lua_round_dec(debuffs.damage_taken_more[idx], 2);
    (1.0 - effective / 100.0).max(0.0) * taken_mult.max(0.0)
}

/// Uncapped resistance total and over-cap amount (PoB2 `ResistTotal` /
/// `ResistOverCap`).
fn resist_total_overcap(
    arrays: &ModDbArrays,
    resist: StatId,
    max_resist: StatId,
    element: bool,
) -> (f64, f64) {
    let base = arrays.base(resist)
        + if element {
            arrays.base(StatId::ElementalResist)
        } else {
            0.0
        };
    let inc = arrays.inc(resist)
        + if element {
            arrays.inc(StatId::ElementalResist)
        } else {
            0.0
        };
    let mut more = arrays.raw_more(resist);
    if element {
        more *= arrays.raw_more(StatId::ElementalResist);
    }
    let modifier = ((1.0 + inc / 100.0) * lua_round_dec(more, 2)).max(0.0);
    let total = lua_trunc(base * modifier);
    let mut max = arrays.base(max_resist)
        + if element {
            arrays.base(StatId::ElementalResistMax)
        } else {
            0.0
        };
    max = max.min(MAX_RESIST);
    (total, (total - max).max(0.0))
}

fn resistance(arrays: &ModDbArrays, resist: StatId, max_resist: StatId, element: bool) -> f64 {
    let (total, _) = resist_total_overcap(arrays, resist, max_resist, element);
    let mut max = arrays.base(max_resist)
        + if element {
            arrays.base(StatId::ElementalResistMax)
        } else {
            0.0
        };
    max = max.min(MAX_RESIST);
    total.clamp(RESIST_FLOOR, max)
}

/// Resist-scaled defence INC from PoB2 flag mods
/// (`ArmourIncreasedByUncappedFireRes`, `EvasionRatingIncreasedByOvercappedColdRes`,
/// ...): returns extra INC for [Armour, Evasion, EnergyShield, Ward].
fn resist_scaled_defence_inc(arrays: &ModDbArrays) -> [f64; 4] {
    let (fire_total, fire_over) =
        resist_total_overcap(arrays, StatId::FireResist, StatId::FireResistMax, true);
    let (cold_total, cold_over) =
        resist_total_overcap(arrays, StatId::ColdResist, StatId::ColdResistMax, true);
    let (lightning_total, lightning_over) = resist_total_overcap(
        arrays,
        StatId::LightningResist,
        StatId::LightningResistMax,
        true,
    );
    let flag = |name: &str| StatId::from_name(name).is_some_and(|s| arrays.flag(s));
    let mut extra = [0.0_f64; 4];
    if flag("ArmourIncreasedByUncappedFireRes") {
        extra[0] += fire_total;
    }
    if flag("ArmourIncreasedByOvercappedFireRes") {
        extra[0] += fire_over;
    }
    if flag("EvasionRatingIncreasedByUncappedColdRes") {
        extra[1] += cold_total;
    }
    if flag("EvasionRatingIncreasedByOvercappedColdRes") {
        extra[1] += cold_over;
    }
    if flag("EvasionRatingIncreasedByUncappedLightningRes") {
        extra[1] += lightning_total;
    }
    if flag("EvasionRatingIncreasedByOvercappedLightningRes") {
        extra[1] += lightning_over;
    }
    if flag("EnergyShieldIncreasedByUncappedColdRes") {
        extra[2] += cold_total;
    }
    if flag("EnergyShieldIncreasedByOvercappedColdRes") {
        extra[2] += cold_over;
    }
    extra
}

/// Round like PoB2's Lua `round` (doubles), avoiding f32 artifacts at .5.
fn lua_round_f64(value: f64) -> f64 {
    (value + 0.5).floor()
}

/// Round to `decimals` like PoB2's Lua `round(value, decimals)` in doubles.
fn lua_round_dec_f64(value: f64, decimals: i32) -> f64 {
    let power = 10.0_f64.powi(decimals);
    (value * power + 0.5).floor() / power
}

fn unarmed_phys_min_max(class_id: u32) -> (f64, f64) {
    match class_id {
        0 | 9 | 11 => (2.0, 6.0), // Scion, Mercenary, Druid
        6 => (2.0, 8.0),          // Warrior
        _ => (2.0, 5.0),          // Witch(1), Ranger(2), Sorceress(7), Huntress(8), Monk(10)
    }
}

/// Evaluate global + per-slot `[Armour, Evasion, EnergyShield, Ward]` and any
/// `extra_life`/`extra_mana` produced by slot conversions (`CalcDefence.lua`).
fn evaluate_defences_per_slot(
    gear: &GearDefences,
    arrays: &ModDbArrays,
    global_conv: [f64; 6],
) -> (f64, f64, f64, f64, f64, f64) {
    // Global inc/more per defence index: 0=Armour, 1=Evasion, 2=EnergyShield, 3=Ward.
    // PoB2's resource lists include the shared `Defences` stat for every
    // defence, plus resist-scaled INC from flag mods.
    let resistive = resist_scaled_defence_inc(arrays);
    let def_stat = StatId::from_name("Defences");
    let def_inc = def_stat.map_or(0.0, |s| arrays.inc(s));
    let def_more = def_stat.map_or(1.0, |s| arrays.raw_more(s));
    let g_inc = [
        arrays.inc(StatId::Armour) + arrays.inc(StatId::ArmourAndEvasion) + def_inc + resistive[0],
        arrays.inc(StatId::Evasion) + arrays.inc(StatId::ArmourAndEvasion) + def_inc + resistive[1],
        arrays.inc(StatId::EnergyShield) + def_inc + resistive[2],
        arrays.inc(StatId::Ward) + def_inc + resistive[3],
    ];
    let g_more = [
        arrays.raw_more(StatId::Armour) * arrays.raw_more(StatId::ArmourAndEvasion) * def_more,
        arrays.raw_more(StatId::Evasion) * arrays.raw_more(StatId::ArmourAndEvasion) * def_more,
        arrays.raw_more(StatId::EnergyShield) * def_more,
        arrays.raw_more(StatId::Ward) * def_more,
    ];

    let global_defences = [
        global_conv[0] * (1.0 + g_inc[0] / 100.0) * lua_round_dec(g_more[0], 2),
        global_conv[1] * (1.0 + g_inc[1] / 100.0) * lua_round_dec(g_more[1], 2),
        global_conv[2] * (1.0 + g_inc[2] / 100.0) * lua_round_dec(g_more[2], 2)
            + arrays.base(StatId::EnergyShieldTotal),
        global_conv[5] * (1.0 + g_inc[3] / 100.0) * lua_round_dec(g_more[3], 2),
    ];
    let mut totals = [0.0; 4];
    let mut extra_life = 0.0_f64;
    let mut extra_mana = 0.0_f64;

    // PoB accumulates Helmet, Gloves, Boots, Body Armour, then offhand
    // before adding global defences. Preserve that order at half-point ties.
    for slot_idx in [0, 2, 3, 1, 4] {
        let slot = &gear.slots[slot_idx];
        if slot.armour == 0.0
            && slot.evasion == 0.0
            && slot.energy_shield == 0.0
            && slot.ward == 0.0
        {
            continue;
        }
        let conv = apply_defence_conversions(
            arrays,
            [
                slot.armour,
                slot.evasion,
                slot.energy_shield,
                0.0,
                0.0,
                slot.ward,
            ],
        );
        extra_life += conv[3];
        extra_mana += conv[4];
        let slot_bases = [conv[0], conv[1], conv[2], conv[5]];
        for def_idx in 0..4 {
            let base = slot_bases[def_idx];
            if base == 0.0 {
                continue;
            }
            let inc = g_inc[def_idx] + arrays.slot_inc[slot_idx][def_idx];
            let more = lua_round_dec(g_more[def_idx] * arrays.slot_more[slot_idx][def_idx], 2);
            totals[def_idx] += base * (1.0 + inc / 100.0) * more;
        }
    }
    for (total, global) in totals.iter_mut().zip(global_defences) {
        *total += global;
    }

    let armour = arrays
        .override_value(StatId::Armour)
        .unwrap_or_else(|| lua_round_f64(totals[0]).max(0.0));
    let evasion = arrays
        .override_value(StatId::Evasion)
        .unwrap_or_else(|| lua_round_f64(totals[1]).max(0.0));
    let energy_shield = if arrays.flag(StatId::CannotHaveES) {
        0.0
    } else {
        arrays
            .override_value(StatId::EnergyShield)
            .unwrap_or_else(|| lua_round_f64(totals[2]).max(0.0))
    };
    let ward = arrays
        .override_value(StatId::Ward)
        .unwrap_or_else(|| totals[3].max(0.0));

    (armour, evasion, energy_shield, ward, extra_life, extra_mana)
}

/// Final Life/Mana/Energy Shield pools, matching the values PoB2's
/// `GetStat` returns for `PerStat`/`PercentStat` tags.
fn compute_resource_pools(gear: &GearDefences, arrays: &ModDbArrays) -> ResourcePools {
    let strength = lua_round(arrays.total(StatId::Str)).max(0.0);
    let intelligence = lua_round(arrays.total(StatId::Int)).max(0.0);
    let raw_life_base = arrays.base(StatId::Life)
        + if arrays.flag(StatId::NoStrBonusToLife) {
            0.0
        } else if arrays.flag(StatId::HalvesLifeFromStrength) {
            strength
        } else {
            strength * 2.0
        };
    let raw_mana_base = arrays.base(StatId::Mana)
        + if arrays.flag(StatId::NoIntBonusToMana) {
            0.0
        } else {
            intelligence * 2.0
        };
    let global_conv = apply_defence_conversions(
        arrays,
        [
            arrays.base(StatId::Armour) + arrays.base(StatId::ArmourAndEvasion),
            arrays.base(StatId::Evasion) + arrays.base(StatId::ArmourAndEvasion),
            arrays.base(StatId::EnergyShield),
            raw_life_base,
            raw_mana_base,
            arrays.base(StatId::Ward),
        ],
    );
    let (_, _, energy_shield, _, slot_extra_life, slot_extra_mana) =
        evaluate_defences_per_slot(gear, arrays, global_conv);
    let life_base = global_conv[3] + slot_extra_life;
    let mana_base = global_conv[4] + slot_extra_mana;
    ResourcePools {
        life: lua_round_f64(
            life_base
                * (1.0 + arrays.inc(StatId::Life) / 100.0)
                * lua_round_dec(arrays.raw_more(StatId::Life), 2),
        )
        .max(1.0),
        mana: lua_round_f64(
            mana_base
                * (1.0 + arrays.inc(StatId::Mana) / 100.0)
                * lua_round_dec(arrays.raw_more(StatId::Mana), 2),
        )
        .max(1.0),
        energy_shield,
        armour_on_armour_items: gear.armour_on_armour_items,
        evasion_on_armour_items: gear.evasion_on_armour_items,
        energy_shield_on_armour_items: gear.energy_shield_on_armour_items,
    }
}

fn evaluate_all(snapshot: &CalcSnapshot, scratch: &ScratchEval) -> CalcOutput {
    let arrays = &scratch.arrays;
    let enemy = snapshot.enemy;

    // Attributes (PoB2 calculates them twice because of circular conditions;
    // the dense totals here do not depend on one another).
    let strength = lua_round(arrays.total(StatId::Str)).max(0.0);
    let dexterity = lua_round(arrays.total(StatId::Dex)).max(0.0);
    let intelligence = lua_round(arrays.total(StatId::Int)).max(0.0);

    // Pools (including normalized multi-target defence conversions).
    let raw_life_base = arrays.base(StatId::Life)
        + if arrays.flag(StatId::NoStrBonusToLife) {
            0.0
        } else if arrays.flag(StatId::HalvesLifeFromStrength) {
            strength
        } else {
            strength * 2.0
        };
    let raw_mana_base = arrays.base(StatId::Mana)
        + if arrays.flag(StatId::NoIntBonusToMana) {
            0.0
        } else {
            intelligence * 2.0
        };
    let global_conv = apply_defence_conversions(
        arrays,
        [
            arrays.base(StatId::Armour) + arrays.base(StatId::ArmourAndEvasion),
            arrays.base(StatId::Evasion) + arrays.base(StatId::ArmourAndEvasion),
            arrays.base(StatId::EnergyShield),
            raw_life_base,
            raw_mana_base,
            arrays.base(StatId::Ward),
        ],
    );
    let (armour, evasion, energy_shield, ward, slot_extra_life, slot_extra_mana) =
        evaluate_defences_per_slot(&snapshot.gear, arrays, global_conv);
    let life_base = global_conv[3] + slot_extra_life;
    let mana_base = global_conv[4] + slot_extra_mana;
    let life = lua_round_f64(
        life_base
            * (1.0 + arrays.inc(StatId::Life) / 100.0)
            * lua_round_dec(arrays.raw_more(StatId::Life), 2),
    )
    .max(1.0);
    let mana = lua_round_f64(
        mana_base
            * (1.0 + arrays.inc(StatId::Mana) / 100.0)
            * lua_round_dec(arrays.raw_more(StatId::Mana), 2),
    )
    .max(1.0);
    let spirit = arrays
        .override_value(StatId::Spirit)
        .map(|v| v.max(0.0))
        .unwrap_or_else(|| {
            lua_round_f64(
                arrays.base(StatId::Spirit)
                    * (1.0 + arrays.inc(StatId::Spirit) / 100.0)
                    * lua_round_dec(arrays.raw_more(StatId::Spirit), 2),
            )
            .max(1.0)
        });
    let active_persistent_spirit = if snapshot.ctx.weapon_set == 2 {
        snapshot.persistent_spirit_ws2
    } else {
        snapshot.persistent_spirit_ws1
    };
    let reserved_spirit = snapshot.skill.spirit_cost
        + arrays.base(StatId::Reservation)
        + active_persistent_spirit
        + snapshot.auxiliary_spirit_reserved;
    let spirit_unreserved = spirit - reserved_spirit;
    let shared_spirit_budget = spirit
        - (snapshot
            .persistent_spirit_ws1
            .max(snapshot.persistent_spirit_ws2)
            + snapshot.auxiliary_spirit_reserved);

    let chaos_inoculation = arrays.flag(StatId::ChaosInoculation);
    let life = if chaos_inoculation { 1.0 } else { life };
    let block_max = if arrays.base(StatId::BlockChanceMax) > 0.0 {
        arrays.base(StatId::BlockChanceMax).min(BLOCK_CAP)
    } else {
        BLOCK_CAP
    };
    let block_base = arrays.base(StatId::BlockChance);
    let block_chance = if arrays.flag(StatId::CannotBlockAttacks) {
        0.0
    } else {
        lua_round(
            block_base
                * (1.0 + arrays.inc(StatId::BlockChance) / 100.0)
                * lua_round_dec(arrays.raw_more(StatId::BlockChance), 2),
        )
        .min(block_max)
        .max(0.0)
    };

    let deflect_rating = {
        let modifier = (1.0 + arrays.inc(StatId::DeflectionRating) / 100.0)
            * lua_round_dec(arrays.raw_more(StatId::DeflectionRating), 2);
        arrays.base(StatId::DeflectionRating)
            + (evasion * arrays.base(StatId::EvasionGainAsDeflection) / 100.0
                + armour * arrays.base(StatId::ArmourGainAsDeflection) / 100.0)
                * modifier
    };
    let mut deflect = deflect_chance(deflect_rating, f64::from(enemy.enemy_accuracy));
    // PoB2 `CalcDefence.lua`: lucky deflect inverts the miss chance.
    if arrays.flag(StatId::DeflectIsLucky) {
        let not_deflect = 1.0 - deflect / 100.0;
        deflect = (1.0 - not_deflect * not_deflect) * 100.0;
    }
    let deflect_effect =
        (DEFLECT_EFFECT_BASE + arrays.base(StatId::DeflectEffect)).clamp(0.0, 100.0);

    let fire_res = resistance(arrays, StatId::FireResist, StatId::FireResistMax, true);
    let cold_res = resistance(arrays, StatId::ColdResist, StatId::ColdResistMax, true);
    let lightning_res = resistance(
        arrays,
        StatId::LightningResist,
        StatId::LightningResistMax,
        true,
    );
    let chaos_res = resistance(arrays, StatId::ChaosResist, StatId::ChaosResistMax, false);

    // Accuracy and hit chance.
    let (chance_to_hit, _) = compute_accuracy_and_hit(arrays, enemy, &snapshot.skill, dexterity);

    // Critical strikes.
    let crit = compute_crit(snapshot, arrays, chance_to_hit);

    // Mana regeneration.
    let mana_regen = lua_round_dec_f64(
        (mana * 0.04 + arrays.base(StatId::ManaRegen))
            * (1.0 + arrays.inc(StatId::ManaRegen) / 100.0)
            * lua_round_dec(arrays.raw_more(StatId::ManaRegen), 2),
        1,
    );
    // PoB2 applies support mana multipliers to the base cost first, floors it,
    // applies increased/more mana cost modifiers with per-step rounding, then
    // divides by cost efficiency and rounds to integer (`CalcOffence.lua:2311-2339`).
    let mana_base = ((snapshot.skill.mana_cost + arrays.base(StatId::ManaCostBase))
        * snapshot.support_mana_multiplier
        + arrays.base(StatId::ManaCostNoMult))
    .floor();
    let mana_inc = arrays.inc(StatId::ManaCost) + arrays.inc(StatId::Cost);
    let mana_type_more = lua_round_dec(arrays.raw_more(StatId::ManaCost), 2);
    let generic_cost_more = lua_round_dec(arrays.raw_more(StatId::Cost), 2);
    let cost_eff_inc = arrays.inc(StatId::ManaCostEfficiency) + arrays.inc(StatId::CostEfficiency);
    let cost_eff_more = lua_round_dec(
        arrays.raw_more(StatId::ManaCostEfficiency) * arrays.raw_more(StatId::CostEfficiency),
        2,
    );
    let cost_efficiency = (1.0 + cost_eff_inc / 100.0) * cost_eff_more;
    let mut mana_cost = if mana_inc < 0.0 {
        ((1.0 + mana_inc / 100.0) * mana_base).ceil().max(0.0)
    } else {
        ((1.0 + mana_inc / 100.0) * mana_base).floor().max(0.0)
    };
    mana_cost = if mana_type_more < 1.0 {
        (mana_type_more * mana_cost).ceil().max(0.0)
    } else {
        (mana_type_more * mana_cost).floor().max(0.0)
    };
    mana_cost = if generic_cost_more < 1.0 {
        (generic_cost_more * mana_cost).ceil().max(0.0)
    } else {
        (generic_cost_more * mana_cost).floor().max(0.0)
    };
    let mana_cost_pre_efficiency = mana_cost;
    if cost_efficiency > 0.0 && cost_efficiency != 1.0 {
        mana_cost = (mana_cost / cost_efficiency).max(0.0);
    }
    let flat_mana_cost = arrays.base(StatId::ManaCost) + arrays.base(StatId::Cost);
    let mana_cost = (lua_round_f64(mana_cost) + flat_mana_cost).max(0.0);

    // Life cost (`CalcOffence.lua` costs block): Sanguimancy and similar
    // effects convert part of the mana cost into an additional life cost.
    let additional_life_cost = arrays.base(StatId::BaseManaCostAsLifeCost) / 100.0;
    let hybrid_life_cost = arrays.base(StatId::HybridManaAndLifeCostLife).min(100.0) / 100.0;
    let mut life_cost = if additional_life_cost > 0.0 || hybrid_life_cost > 0.0 {
        let scaled = (mana_base * snapshot.support_mana_multiplier).floor();
        (scaled * additional_life_cost).round()
            + (mana_cost_pre_efficiency * hybrid_life_cost).round()
    } else {
        0.0
    };
    life_cost += arrays.base(StatId::LifeCostBase);
    life_cost = (life_cost
        * (1.0 + arrays.inc(StatId::LifeCost) / 100.0)
        * lua_round_dec(arrays.raw_more(StatId::LifeCost), 2))
    .floor()
    .max(0.0)
        + arrays.base(StatId::LifeCost);

    // Offence.
    let weapon_set = &snapshot.weapons[(snapshot.ctx.weapon_set as usize).saturating_sub(1)];
    let weapon = &weapon_set.main_hand;
    let use_unarmed = !weapon.present || snapshot.skill.is_unarmed_only;
    let (unarmed_min, unarmed_max) = unarmed_phys_min_max(snapshot.class_id);
    let mut base_min = [0.0_f64; 5];
    let mut base_max = [0.0_f64; 5];
    for damage_type in DamageType::ALL {
        let index = damage_type.index();
        let weapon_min = if snapshot.skill.is_attack {
            if use_unarmed {
                if damage_type == DamageType::Physical {
                    unarmed_min
                } else {
                    0.0
                }
            } else {
                weapon.min[index]
            }
        } else {
            0.0
        };
        let weapon_max = if snapshot.skill.is_attack {
            if use_unarmed {
                if damage_type == DamageType::Physical {
                    unarmed_max
                } else {
                    0.0
                }
            } else {
                weapon.max[index]
            }
        } else {
            0.0
        };
        let added_mult = added_damage_multiplier(arrays, damage_type);
        let added_min = arrays.base(damage_min_stat(damage_type)) + snapshot.skill.base_min[index];
        let added_max = arrays.base(damage_max_stat(damage_type)) + snapshot.skill.base_max[index];
        let multiplier = snapshot.skill.damage_multiplier;
        base_min[index] = (weapon_min + added_min * added_mult) * multiplier;
        base_max[index] = (weapon_max + added_max * added_mult) * multiplier;
    }

    let (summed_min, summed_max) = apply_conversion(&base_min, &base_max, &snapshot.skill);
    let can_deal_type = |damage_type: DamageType| -> bool {
        match damage_type {
            DamageType::Physical => !arrays.flag(StatId::DealNoPhysical),
            DamageType::Lightning => !arrays.flag(StatId::DealNoLightning),
            DamageType::Cold => !arrays.flag(StatId::DealNoCold),
            DamageType::Fire => !arrays.flag(StatId::DealNoFire),
            DamageType::Chaos => !arrays.flag(StatId::DealNoChaos),
        }
    };
    let mut stored_hit_min = [0.0_f64; 5];
    let mut stored_hit_max = [0.0_f64; 5];
    let mut stored_crit_min = [0.0_f64; 5];
    let mut stored_crit_max = [0.0_f64; 5];
    let mut stored_hit_avg = [0.0_f64; 5];
    let mut stored_crit_avg = [0.0_f64; 5];
    let mut total_hit_avg = 0.0_f64;
    let mut total_crit_avg = 0.0_f64;
    for damage_type in DamageType::ALL {
        let index = damage_type.index();
        if !can_deal_type(damage_type) || (summed_min[index] == 0.0 && summed_max[index] == 0.0) {
            continue;
        }
        let inc = damage_inc(arrays, damage_type);
        let more = damage_more(snapshot, arrays, damage_type);
        let (min_stat, max_stat) = match damage_type {
            DamageType::Physical => (
                Some(StatId::MinPhysicalDamage),
                Some(StatId::MaxPhysicalDamage),
            ),
            DamageType::Lightning => (None, Some(StatId::MaxLightningDamage)),
            _ => (None, None),
        };
        let more_min = min_stat.map_or(1.0, |s| lua_round_dec(arrays.raw_more(s), 2));
        let more_max = max_stat.map_or(1.0, |s| lua_round_dec(arrays.raw_more(s), 2));
        let hit_min = (summed_min[index] * inc * more * more_min + 0.5).floor();
        let hit_max = (summed_max[index] * inc * more * more_max + 0.5).floor();
        let non_crit_avg = (hit_min + hit_max) * 0.5;
        let crit_avg = non_crit_avg * crit.multiplier;
        stored_hit_min[index] = hit_min;
        stored_hit_max[index] = hit_max;
        stored_crit_min[index] = hit_min * crit.multiplier;
        stored_crit_max[index] = hit_max * crit.multiplier;
        stored_hit_avg[index] = non_crit_avg;
        stored_crit_avg[index] = crit_avg;
        // PoB2 evaluates the critical and non-critical passes separately because
        // enemy armour mitigation depends on the size of the hit. `Stored*`
        // above deliberately keeps the pre-mitigation values for ailments.
        total_hit_avg += non_crit_avg
            * hit_mitigation(snapshot, arrays, enemy, damage_type, non_crit_avg, false);
        total_crit_avg +=
            crit_avg * hit_mitigation(snapshot, arrays, enemy, damage_type, crit_avg, true);
    }
    let crit_fraction = crit.chance / 100.0;
    let average_hit = total_hit_avg * (1.0 - crit_fraction) + total_crit_avg * crit_fraction;
    let average_hit = if snapshot.skill.is_hit {
        average_hit
    } else {
        0.0
    };
    let average_damage = average_hit * chance_to_hit / 100.0;

    let (speed, hit_speed, effective_cooldown) =
        compute_speed_and_hit_speed(snapshot, arrays, weapon_set);
    // PoB scales total DPS by the `DPS` INC/MORE product (`DpsMultiplier`,
    // e.g. Unleash's seals) in addition to average damage and hit speed.
    let dps_multiplier =
        (1.0 + arrays.inc(StatId::DPS) / 100.0) * combined_more(arrays, &[StatId::DPS]);
    let total_dps = average_damage * hit_speed * dps_multiplier;
    let ailment_speed = match effective_cooldown {
        Some(cd) if cd > 0.0 && hit_speed > 0.0 => (1.0 / cd).min(hit_speed),
        _ => hit_speed,
    };
    let (poison_dps, bleed_dps) = compute_ailments(
        snapshot,
        arrays,
        &stored_hit_min,
        &stored_hit_max,
        &stored_crit_min,
        &stored_crit_max,
        crit.chance,
        chance_to_hit,
        ailment_speed,
    );
    let ignite = compute_ignite(
        snapshot,
        arrays,
        (&stored_hit_min, &stored_hit_max),
        (&stored_crit_min, &stored_crit_max),
        crit_fraction,
        chance_to_hit / 100.0 * hit_speed * dps_multiplier,
        chance_to_hit / 100.0 * ailment_speed * dps_multiplier,
    );
    let ignite_dps = ignite.sheet_dps;
    // PoB2's culling strike threshold against a unique enemy is 5%.
    let cull_multiplier = if snapshot.skill.can_cull || arrays.flag(StatId::CanCull) {
        100.0 / 95.0
    } else {
        1.0
    };
    let total_dot = poison_dps + bleed_dps + ignite_dps;
    let displayed_dps = if snapshot.skill.show_average {
        average_damage
    } else {
        total_dps + total_dot
    };
    let combined_dps = displayed_dps * cull_multiplier;
    let full_dps = (total_dps + total_dot) * cull_multiplier;

    // Maximum hits and EHP (both PoB2-exact discrete and smooth continuous).
    let pools = HitPools {
        life,
        energy_shield: if arrays.flag(StatId::ArmourESRecoveryCap) {
            energy_shield.min(armour)
        } else {
            energy_shield
        },
        ward,
        chaos_inoculation,
    };
    let applied_armour = effective_applied_armour_by_type(arrays, armour, evasion, energy_shield);
    let ele_pen = f64::from(enemy.enemy_ele_pen);
    let physical_shift = physical_hit_shift(arrays);
    let physical_resists = [
        1.0,
        (1.0 - incoming_resistance(lightning_res, ele_pen) / 100.0).max(0.0),
        (1.0 - incoming_resistance(cold_res, ele_pen) / 100.0).max(0.0),
        (1.0 - incoming_resistance(fire_res, ele_pen) / 100.0).max(0.0),
        if chaos_inoculation {
            0.0
        } else {
            (1.0 - incoming_resistance(chaos_res, f64::from(enemy.enemy_chaos_pen)) / 100.0)
                .max(0.0)
        },
    ];
    let es_bypass = [
        StatId::PhysicalEnergyShieldBypass,
        StatId::LightningEnergyShieldBypass,
        StatId::ColdEnergyShieldBypass,
        StatId::FireEnergyShieldBypass,
        StatId::ChaosEnergyShieldBypass,
    ]
    .map(|stat| {
        (arrays
            .override_value(stat)
            .unwrap_or_else(|| arrays.base(stat))
            / 100.0)
            .clamp(0.0, 1.0)
    });
    let hit_pool_by_type = std::array::from_fn(|i| {
        let shield = if i == DamageType::Chaos.index() {
            pools.energy_shield / 2.0
        } else {
            pools.energy_shield
        };
        let life_and_shield = if es_bypass[i] > 0.0 {
            (pools.life + shield).min(pools.life / es_bypass[i])
        } else {
            pools.life + shield
        };
        life_and_shield + pools.ward
    });
    let phys_max_hit_continuous = if physical_shift[0] == 1.0 {
        max_hit_physical_continuous(hit_pool_by_type[0], applied_armour[0], arrays)
    } else {
        max_hit_shifted_physical(
            pools,
            hit_pool_by_type,
            es_bypass,
            applied_armour,
            physical_shift,
            physical_resists,
            arrays,
        )
    };
    let phys_max_hit = if physical_shift[0] == 1.0 {
        phys_max_hit_continuous.floor()
    } else {
        phys_max_hit_continuous.round()
    };
    let fire_applied = applied_armour[DamageType::Fire.index()];
    let cold_applied = applied_armour[DamageType::Cold.index()];
    let lightning_applied = applied_armour[DamageType::Lightning.index()];
    let chaos_applied = applied_armour[DamageType::Chaos.index()];
    let fire_max_hit_continuous =
        max_hit_with_applied_armour(hit_pool_by_type[3], physical_resists[3], fire_applied, 0.0);
    let cold_max_hit_continuous =
        max_hit_with_applied_armour(hit_pool_by_type[2], physical_resists[2], cold_applied, 0.0);
    let lightning_max_hit_continuous = max_hit_with_applied_armour(
        hit_pool_by_type[1],
        physical_resists[1],
        lightning_applied,
        0.0,
    );
    let chaos_max_hit_continuous = if pools.chaos_inoculation {
        1.0e9
    } else {
        max_hit_with_applied_armour(hit_pool_by_type[4], physical_resists[4], chaos_applied, 0.0)
    };
    let fire_max_hit = if fire_applied > 0.0 {
        fire_max_hit_continuous.floor()
    } else {
        fire_max_hit_continuous.round()
    };
    let cold_max_hit = if cold_applied > 0.0 {
        cold_max_hit_continuous.floor()
    } else {
        cold_max_hit_continuous.round()
    };
    let lightning_max_hit = if lightning_applied > 0.0 {
        lightning_max_hit_continuous.floor()
    } else {
        lightning_max_hit_continuous.round()
    };
    let chaos_max_hit = if pools.chaos_inoculation {
        1.0e9
    } else if chaos_applied > 0.0 {
        chaos_max_hit_continuous.floor()
    } else {
        chaos_max_hit_continuous.round()
    };
    let mut evade_chance = (100.0 - monster_hit_chance(evasion, f64::from(enemy.enemy_accuracy)))
        .clamp(0.0, EVADE_CHANCE_CAP);
    // PoB2 `CalcDefence.lua`: unlucky evade squares the chance.
    if arrays.flag(StatId::UnluckyEvade) {
        evade_chance = evade_chance * evade_chance / 100.0;
    }
    let (total_ehp, smooth_ehp, taken_hit_total) = compute_ehp_and_smooth(
        pools,
        arrays,
        applied_armour,
        fire_res,
        cold_res,
        lightning_res,
        chaos_res,
        block_chance,
        100.0,
        deflect,
        deflect_effect,
        evade_chance,
        es_bypass,
        physical_shift,
        enemy,
    );

    // Legality.
    let life_degen = arrays.base(StatId::LifeDegen).max(0.0);
    let mut legality = snapshot.static_legality;
    validate_gem_attribute_requirements(
        &snapshot.gem_attribute_reqs,
        strength,
        dexterity,
        intelligence,
        &mut legality,
    );
    validate_attribute_requirements(
        &snapshot.item_requirements,
        strength,
        dexterity,
        intelligence,
        &mut legality,
    );
    validate_spirit(spirit_unreserved.min(shared_spirit_budget), &mut legality);

    let keystones = KeystoneState {
        dodge_roll_disabled: arrays.flag(StatId::ConditionHaveUnwaveringStance),
        life_flasks_disabled: arrays.flag(StatId::ConditionHaveVaalPact),
        life_is_one_chaos_immune: chaos_inoculation,
        blood_magic: arrays.flag(StatId::ConditionHaveBloodMagic),
        cannot_evade: arrays.flag(StatId::CannotEvade),
        cannot_block: arrays.flag(StatId::CannotBlockAttacks),
        cannot_crit: arrays.flag(StatId::NeverCrit),
        chaos_inoculation,
        unwavering_stance: arrays.flag(StatId::ConditionHaveUnwaveringStance),
        vaal_pact: arrays.flag(StatId::ConditionHaveVaalPact),
    };
    let (recovery_per_sec, life_recovery_per_sec) = compute_recovery_per_sec(
        snapshot,
        arrays,
        pools,
        total_dps,
        taken_hit_total,
        keystones.life_flasks_disabled,
    );
    if life_cost > 0.0 && life_cost >= life {
        legality.push(LegalityViolation::SkillLifeCostExceedsLife {
            cost: life_cost,
            life,
        });
    }
    if life_degen > 0.0 && life_recovery_per_sec < 0.0 {
        legality.push(LegalityViolation::UnsustainableLifeDegen {
            degen: life_degen,
            recovery: life_recovery_per_sec,
        });
    }
    if life_degen > 0.0 && life <= 1.0 {
        legality.push(LegalityViolation::LifeDegenWithOneLife { degen: life_degen });
    }

    // Pre-mitigation hit components used by the temporal simulator in
    // `pob-sim`. `stored_hit_avg` / `stored_crit_avg` are already scaled by
    // increased/more damage modifiers but deliberately exclude enemy armour
    // and resistance mitigation so that ailments and Impale can be re-rolled.
    let crit_fraction_f64 = crit.chance / 100.0;
    let blend_type = |index: usize| {
        stored_hit_avg[index] * (1.0 - crit_fraction_f64)
            + stored_crit_avg[index] * crit_fraction_f64
    };
    let pre_mitigation_hit: f64 = (0..DamageType::ALL.len()).map(blend_type).sum();
    let pre_mitigation_non_crit_hit: f64 = stored_hit_avg.iter().sum();
    let poison_source_hit =
        blend_type(DamageType::Physical.index()) + blend_type(DamageType::Chaos.index());
    let poison_source_non_crit_hit =
        stored_hit_avg[DamageType::Physical.index()] + stored_hit_avg[DamageType::Chaos.index()];
    let phys_non_crit_hit = stored_hit_avg[DamageType::Physical.index()];
    let poison_chance_pct = poison_chance(arrays);
    let bleed_chance_pct = arrays.base(StatId::BleedChance).clamp(0.0, 100.0);
    let ailment_magnitude_mult = (1.0 + arrays.inc(StatId::AilmentMagnitude) / 100.0)
        * lua_round_dec(arrays.raw_more(StatId::AilmentMagnitude), 2);
    let duration_mult = (1.0 + arrays.inc(StatId::Duration) / 100.0)
        * lua_round_dec(arrays.raw_more(StatId::Duration), 2);

    // Post-support ailment capability: support flags such as Elemental Focus
    // (`CannotFreeze` etc.) block the supported skill from inflicting the
    // ailment regardless of base tags or gear chance mods.
    let cannot_freeze = arrays.flag(StatId::CannotFreeze) || arrays.flag(StatId::ColdCannotFreeze);
    let cannot_electrocute = arrays.flag(StatId::CannotElectrocute);
    let cannot_pin = StatId::from_name("CannotPin").is_some_and(|s| arrays.flag(s));
    let cold_hit = stored_hit_avg[DamageType::Cold.index()];
    let lightning_hit = stored_hit_avg[DamageType::Lightning.index()];
    let can_inflict_freeze = !cannot_freeze
        && (cold_hit > 0.0
            || arrays.base(StatId::FreezeChance) > 0.0
            || arrays.inc(StatId::FreezeChance) > 0.0);
    let can_inflict_electrocute = !cannot_electrocute
        && (lightning_hit > 0.0 || arrays.base(StatId::ElectrocuteBuildup) > 0.0);
    let pin_buildup = arrays.base(StatId::AggravateBleedingOnPinChance)
        + StatId::from_name("PinChance").map_or(0.0, |s| arrays.base(s));
    let can_inflict_pin = !cannot_pin && phys_non_crit_hit > 0.0 && pin_buildup > 0.0;
    // Elemental Focus and similar supports set CannotShock; the simulator
    // must not grant shock uptime from marks or other earned sources.
    let can_inflict_shock =
        !arrays.flag(StatId::CannotShock) && !arrays.flag(StatId::LightningCannotShock);
    let power_charges = arrays.override_value(StatId::PowerCharges).unwrap_or(0.0);
    let frenzy_charges = arrays.override_value(StatId::FrenzyCharges).unwrap_or(0.0);
    let endurance_charges = arrays
        .override_value(StatId::EnduranceCharges)
        .unwrap_or(0.0);
    // Flask-charge economy (Concoction throws): per-cast charge cost comes
    // from the skill stat set (`flask_throw_base_charges_used`, supports may
    // add to it); generation scales with increased charges gained mods.
    let flask_charge_cost_per_cast: f64 =
        StatId::from_name("flask_throw_base_charges_used").map_or(0.0, |s| arrays.base(s).max(0.0));
    // PoB2 `CalcPerform`: flat generation is BASE charges/sec
    // (`FlaskChargesGenerated` + `ManaFlaskChargesGenerated`), scaled by
    // the "% increased Flask Charges gained" inc/more modifiers.
    let flask_gain_inc =
        arrays.inc(StatId::FlaskChargesGained) + arrays.inc(StatId::ManaFlaskChargesGained);
    let flask_generated_base =
        arrays.base(StatId::FlaskChargesGenerated) + arrays.base(StatId::ManaFlaskChargesGenerated);
    let flask_charges_per_s = (snapshot.flask_charges_per_s_base + flask_generated_base)
        * (1.0 + flask_gain_inc / 100.0)
        * lua_round_dec(
            arrays.raw_more(StatId::FlaskChargesGained)
                * arrays.raw_more(StatId::ManaFlaskChargesGained),
            2,
        )
        .max(0.0);
    let mana_flask_max_charges = snapshot.mana_flask_max_charges
        * (1.0
            + StatId::from_name("ManaFlaskMaxChargesPercent").map_or(0.0, |s| arrays.inc(s))
                / 100.0);

    CalcOutput {
        life,
        mana,
        energy_shield,
        spirit,
        spirit_unreserved,
        str: strength,
        dex: dexterity,
        int: intelligence,
        armour,
        evasion,
        block_chance,
        deflect_chance: deflect,
        deflection_rating: deflect_rating,
        fire_res,
        cold_res,
        lightning_res,
        chaos_res,
        total_ehp,
        phys_max_hit,
        fire_max_hit,
        cold_max_hit,
        lightning_max_hit,
        chaos_max_hit,
        smooth_ehp,
        phys_max_hit_continuous,
        fire_max_hit_continuous,
        cold_max_hit_continuous,
        lightning_max_hit_continuous,
        chaos_max_hit_continuous,
        recovery_per_sec,
        life_degen: arrays.base(StatId::LifeDegen),
        persistent_spirit_reserved_ws1: snapshot.persistent_spirit_ws1,
        persistent_spirit_reserved_ws2: snapshot.persistent_spirit_ws2,
        shared_spirit_budget,
        hit_chance: chance_to_hit,
        crit_chance: crit.chance,
        crit_multiplier: crit.multiplier,
        speed,
        hit_speed,
        average_damage,
        total_dps,
        combined_dps,
        full_dps,
        poison_dps,
        bleed_dps,
        // CalcOffence.lua disables the legacy PoE1 Impale calculation.
        impale_dps: 0.0,
        ignite_dps,
        ignite,
        pre_mitigation_hit,
        pre_mitigation_non_crit_hit,
        poison_source_hit,
        poison_source_non_crit_hit,
        phys_non_crit_hit,
        poison_chance: poison_chance_pct,
        bleed_chance: bleed_chance_pct,
        impale_chance: 0.0,
        ailment_magnitude_mult,
        duration_mult,
        mana_cost,
        life_cost,
        mana_threshold_more: snapshot.mana_threshold_more,
        mana_threshold_fraction: snapshot.mana_threshold_fraction,
        life_recovery: life_recovery_per_sec,
        mana_regen,
        can_inflict_freeze,
        can_inflict_electrocute,
        can_inflict_pin,
        can_inflict_shock,
        power_charges,
        frenzy_charges,
        endurance_charges,
        flask_charge_cost_per_cast,
        mana_flask_max_charges,
        mana_flask_charges_per_use: snapshot.mana_flask_charges_per_use,
        mana_flask_recovery: snapshot.mana_flask_recovery,
        mana_flask_duration: snapshot.mana_flask_duration,
        mana_flask_instant_fraction: snapshot.mana_flask_instant_fraction,
        flask_charges_per_s,
        legality,
        keystones,
    }
}

struct CritResult {
    chance: f64,
    multiplier: f64,
}

fn compute_crit(snapshot: &CalcSnapshot, arrays: &ModDbArrays, hit_chance: f64) -> CritResult {
    if arrays.flag(StatId::NeverCrit) {
        return CritResult {
            chance: 0.0,
            multiplier: 1.0,
        };
    }
    // `CritChanceBase` OVERRIDE (e.g. Blood Mage's Sunder the Flesh) replaces
    // the skill/weapon base before increased modifiers apply.
    let base_crit = if let Some(override_value) = arrays.override_value(StatId::CritChanceBase) {
        override_value
    } else if snapshot.skill.base_crit > 0.0 {
        snapshot.skill.base_crit
    } else if snapshot.skill.is_attack {
        let weapon =
            &snapshot.weapons[(snapshot.ctx.weapon_set as usize).saturating_sub(1)].main_hand;
        if !weapon.present || snapshot.skill.is_unarmed_only {
            UNARMED_CRIT_CHANCE
        } else {
            weapon.crit
        }
    } else {
        0.0
    };
    let raw = if let Some(override_value) = arrays.override_value(StatId::CritChance) {
        override_value
    } else {
        let base = base_crit + arrays.base(StatId::CritChance);
        let inc = arrays.inc(StatId::CritChance);
        let more = combined_more(arrays, &[StatId::CritChance]);
        lua_round_dec_f64(base * (1.0 + inc / 100.0) * more, 2)
    };
    let cap = arrays
        .override_value(StatId::CritChanceCap)
        .unwrap_or_else(|| {
            let value = arrays.base(StatId::CritChanceCap);
            if value > 0.0 { value } else { 100.0 }
        });
    let mut chance = raw.min(cap).max(0.0);
    chance *= hit_chance / 100.0;

    let pre_bifurcate = chance;
    if arrays.flag(StatId::BifurcateCrit) {
        chance =
            bifurcated_crit_chance_with_cap(chance / 100.0, snapshot.patch.bifurcated_crit_cap)
                * 100.0;
    }

    let mut extra = if let Some(override_value) = arrays.override_value(StatId::CritMultiplier) {
        override_value / 100.0
    } else {
        let mut extra = arrays.base(StatId::CritMultiplier) / 100.0;
        extra *= 1.0 + arrays.inc(StatId::CritMultiplier) / 100.0;
        extra *= combined_more(arrays, &[StatId::CritMultiplier]);
        extra
    };

    let inevitable = arrays.flag(StatId::InevitableCriticalHits) && chance > 0.0;
    if inevitable {
        let bonus = pob2_inevitable_bonus_with_penalty(
            chance / 100.0,
            snapshot.patch.inevitable_crit_miss_penalty,
        );
        let less_crit_bonus = lua_round_f64((1.0 - bonus) * -100.0);
        extra *= 1.0 + less_crit_bonus / 100.0;
        chance = 100.0;
    } else if arrays.flag(StatId::BifurcateCrit) {
        let double_fraction = pob2_bifurcated_double_crit_fraction(pre_bifurcate / 100.0);
        extra *= 1.0 + double_fraction;
    }
    extra = (extra + snapshot.enemy_debuffs.self_crit_mult_base / 100.0)
        * (1.0 + snapshot.enemy_debuffs.self_crit_mult_inc / 100.0);
    extra = lua_round_dec_f64(extra, 2);
    if arrays.flag(StatId::NoCritMultiplier) {
        return CritResult {
            chance,
            multiplier: 1.0,
        };
    }
    CritResult {
        chance,
        multiplier: 1.0 + extra.max(0.0),
    }
}

fn apply_conversion(
    base_min: &[f64; 5],
    base_max: &[f64; 5],
    skill: &SkillSnapshot,
) -> ([f64; 5], [f64; 5]) {
    let mut remaining_min = [0.0_f64; 5];
    let mut remaining_max = [0.0_f64; 5];
    let mut converted_min = [0.0_f64; 5];
    let mut converted_max = [0.0_f64; 5];
    for from in DamageType::ALL {
        let from_index = from.index();
        let mut total: f64 = skill.conversion[from_index].iter().copied().sum();
        let factor = if total > 100.0 {
            let factor = 100.0 / total;
            total = 100.0;
            factor
        } else {
            1.0
        };
        let keep = 1.0 - total / 100.0;
        remaining_min[from_index] = base_min[from_index] * keep;
        remaining_max[from_index] = base_max[from_index] * keep;
        for to in DamageType::ALL {
            let to_index = to.index();
            let conv_frac = skill.conversion[from_index][to_index] * factor / 100.0;
            converted_min[to_index] += base_min[from_index] * conv_frac;
            converted_max[to_index] += base_max[from_index] * conv_frac;
        }
    }
    let mut gained_min = [0.0_f64; 5];
    let mut gained_max = [0.0_f64; 5];
    for from in DamageType::ALL {
        let from_index = from.index();
        let available_min = remaining_min[from_index] + converted_min[from_index];
        let available_max = remaining_max[from_index] + converted_max[from_index];
        for to in DamageType::ALL {
            let to_index = to.index();
            let gain_frac = skill.gain[from_index][to_index] / 100.0;
            gained_min[to_index] += available_min * gain_frac;
            gained_max[to_index] += available_max * gain_frac;
        }
    }
    let mut summed_min = [0.0_f64; 5];
    let mut summed_max = [0.0_f64; 5];
    for damage_type in DamageType::ALL {
        let index = damage_type.index();
        summed_min[index] = remaining_min[index] + converted_min[index] + gained_min[index];
        summed_max[index] = remaining_max[index] + converted_max[index] + gained_max[index];
    }
    (summed_min, summed_max)
}

fn compute_speed_and_hit_speed(
    snapshot: &CalcSnapshot,
    arrays: &ModDbArrays,
    weapon_set: &WeaponSetResolution,
) -> (f64, f64, Option<f64>) {
    let added_cd = arrays.base(StatId::CooldownRecovery);
    let cd_base = snapshot.skill.cooldown + added_cd;
    let effective_cooldown = if let Some(ov) = arrays.override_value(StatId::CooldownRecovery) {
        Some(ov.max(0.0))
    } else if cd_base > 0.0 {
        let cd_mod = ((1.0 + arrays.inc(StatId::CooldownRecovery) / 100.0)
            * lua_round_dec(arrays.raw_more(StatId::CooldownRecovery), 2))
        .max(0.0);
        let mut cd = if cd_mod > 0.0 {
            cd_base / cd_mod
        } else {
            cd_base
        };
        if snapshot.skill.stored_uses <= 1 {
            cd = (cd * SERVER_TICK_RATE).ceil() / SERVER_TICK_RATE;
        }
        Some(cd.max(0.0))
    } else {
        None
    };

    let inc = arrays.inc(StatId::Speed);
    let more = combined_more(arrays, &[StatId::Speed]);
    let mut speed = if snapshot.skill.is_trap {
        let base_speed = 1.0 / snapshot.skill.cast_time.max(0.01);
        let trap_mod = (1.0 + arrays.inc(StatId::TrapThrowingSpeed) / 100.0)
            * lua_round_dec(arrays.raw_more(StatId::TrapThrowingSpeed), 2);
        (base_speed * trap_mod).max(0.0)
    } else {
        let base_time = if snapshot.skill.is_attack {
            let asm = 1.0 + snapshot.skill.attack_speed_multiplier / 100.0;
            let attack_rate = if snapshot.skill.is_unarmed_only || !weapon_set.main_hand.present {
                UNARMED_ATTACK_RATE * asm
            } else if weapon_set.dual_wield {
                let main = weapon_set.main_hand.aps * asm;
                let off = weapon_set.off_hand.aps * asm;
                if main > 0.0 && off > 0.0 {
                    2.0 / (1.0 / main + 1.0 / off)
                } else {
                    main.max(off)
                }
            } else {
                weapon_set.main_hand.aps * asm
            };
            let attack_rate = if attack_rate > 0.0 { attack_rate } else { 1.0 };
            1.0 / attack_rate + arrays.base(StatId::Speed)
        } else {
            snapshot.skill.cast_time.max(0.0) + arrays.base(StatId::Speed)
        };
        if base_time <= 0.0 {
            0.0
        } else {
            let modifier = lua_round_dec((1.0 + inc / 100.0) * more, 2);
            if modifier <= 0.0 {
                0.0
            } else {
                (1.0 / (base_time / modifier
                    + arrays.base(StatId::TotalAttackTime)
                    + arrays.base(StatId::TotalCastTime)))
                .max(0.0)
            }
        }
    };

    if let Some(cd) = effective_cooldown.filter(|&c| c > 0.0) {
        speed = speed.min(1.0 / cd);
    }
    if !snapshot.skill.skill_types.contains(&48) {
        speed = speed.min(SERVER_TICK_RATE);
    }

    let hit_speed = if snapshot.skill.hit_time_multiplier > 0.0 && speed > 0.0 {
        let time = 1.0 / speed;
        let mut hit_time = time * snapshot.skill.hit_time_multiplier;
        if snapshot.skill.min_channel_time > 0.0 {
            hit_time = hit_time.max(snapshot.skill.min_channel_time);
        }
        if let Some(cd) = effective_cooldown.filter(|&c| c > 0.0) {
            if snapshot.skill.is_triggered {
                1.0 / hit_time.max(cd)
            } else {
                1.0 / (hit_time + cd)
            }
        } else {
            (1.0 / hit_time).min(SERVER_TICK_RATE)
        }
    } else {
        speed
    };

    (speed, hit_speed, effective_cooldown)
}

fn compute_ignite(
    snapshot: &CalcSnapshot,
    arrays: &ModDbArrays,
    hit: (&[f64; 5], &[f64; 5]),
    crit: (&[f64; 5], &[f64; 5]),
    crit_fraction: f64,
    hit_rate: f64,
    application_rate: f64,
) -> IgniteApplication {
    if !snapshot.skill.is_hit || arrays.flag(StatId::CannotIgnite) {
        return IgniteApplication::default();
    }
    let mut hit_min = 0.0;
    let mut hit_max = 0.0;
    let mut crit_min = 0.0;
    let mut crit_max = 0.0;
    for (kind, enabled) in [
        (DamageType::Fire, !arrays.flag(StatId::FireCannotIgnite)),
        (DamageType::Cold, arrays.flag(StatId::ColdCanIgnite)),
        (
            DamageType::Lightning,
            arrays.flag(StatId::LightningCanIgnite),
        ),
        (DamageType::Chaos, arrays.flag(StatId::ChaosCanIgnite)),
    ] {
        if enabled {
            let i = kind.index();
            let override_hit = (kind == DamageType::Fire)
                .then(|| arrays.override_value(StatId::IgniteFireHitDamage))
                .flatten();
            hit_min += override_hit.unwrap_or(hit.0[i]);
            hit_max += override_hit.unwrap_or(hit.1[i]);
            crit_min += crit.0[i];
            crit_max += crit.1[i];
        }
    }
    if hit_max <= 0.0 && crit_max <= 0.0 {
        return IgniteApplication::default();
    }

    let chance_stats = [StatId::EnemyIgniteChance, StatId::AilmentChance];
    let chance_base = chance_stats.iter().map(|&s| arrays.base(s)).sum::<f64>();
    let chance_inc = chance_stats.iter().map(|&s| arrays.inc(s)).sum::<f64>();
    let chance_multiplier = (1.0 + chance_inc / 100.0) * combined_more(arrays, &chance_stats);
    let chance_from_damage =
        snapshot.patch.ignite_chance_multiplier / snapshot.enemy_ailment_threshold.max(1.0);
    let hit_chance =
        ((hit_min + hit_max) * 0.5 * chance_from_damage + chance_base) * chance_multiplier;
    let crit_chance =
        ((crit_min + crit_max) * 0.5 * chance_from_damage + chance_base) * chance_multiplier;
    let previous_flammability = (hit_chance * (1.0 - crit_fraction) + crit_chance * crit_fraction)
        * (hit_rate * snapshot.patch.flammability_duration_s - 1.0).max(0.0);
    let hit_chance = ((hit_chance + previous_flammability) / 100.0).clamp(0.0, 1.0);
    let crit_chance = ((crit_chance + previous_flammability) / 100.0).clamp(0.0, 1.0);
    let chance = hit_chance * (1.0 - crit_fraction) + crit_chance * crit_fraction;
    let rate = (1.0 + arrays.inc(StatId::IgniteFaster) / 100.0)
        * combined_more(arrays, &[StatId::IgniteFaster]);
    if chance <= 0.0 || rate <= 0.0 {
        return IgniteApplication::default();
    }

    let duration_stats = [
        StatId::EnemyIgniteDuration,
        StatId::EnemyAilmentDuration,
        StatId::EnemyElementalAilmentDuration,
        StatId::DamagingAilmentDuration,
    ];
    let duration_inc = duration_stats.iter().map(|&s| arrays.inc(s)).sum::<f64>();
    let duration = snapshot.patch.ignite_base_duration_s
        * ((1.0 + duration_inc / 100.0) * combined_more(arrays, &duration_stats)).max(0.0)
        / rate;
    // Only the strongest overlapping ignite deals damage.
    let stacks = chance * duration * application_rate;
    let roll = if stacks > 1.0 {
        stacks / (stacks + 1.0)
    } else {
        0.5
    };
    let best_crit_fraction = 1.0 - (1.0 - crit_fraction).powf(stacks.max(1.0));
    let hit_weight = hit_chance * (1.0 - best_crit_fraction);
    let crit_weight = crit_chance * best_crit_fraction;
    let source = ((hit_min + (hit_max - hit_min) * roll) * hit_weight
        + (crit_min + (crit_max - crit_min) * roll) * crit_weight)
        / (hit_weight + crit_weight).max(f64::MIN_POSITIVE);
    let magnitude = (1.0
        + (arrays.inc(StatId::AilmentMagnitude) + arrays.ailment_mag_inc[2]) / 100.0)
        * lua_round_dec(
            arrays.raw_more(StatId::AilmentMagnitude) * arrays.ailment_mag_more[2],
            2,
        );
    let (kind, resistance) = if arrays.flag(StatId::IgniteToChaos) {
        (DamageType::Chaos, snapshot.enemy.enemy_chaos_res)
    } else {
        (DamageType::Fire, snapshot.enemy.enemy_fire_res)
    };
    let i = kind.index();
    let effective = (1.0 - (f64::from(resistance) + snapshot.enemy_debuffs.res_delta[i]) / 100.0)
        .max(0.0)
        * (1.0 + snapshot.enemy_debuffs.damage_taken_inc[i] / 100.0)
        * lua_round_dec(snapshot.enemy_debuffs.damage_taken_more[i], 2);
    let active_dps =
        source * snapshot.patch.ignite_base_dps_fraction * magnitude * rate * effective;
    IgniteApplication {
        chance,
        duration_s: duration,
        active_dps,
        sheet_dps: active_dps * stacks.min(1.0),
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_ailments(
    snapshot: &CalcSnapshot,
    arrays: &ModDbArrays,
    stored_hit_min: &[f64; 5],
    stored_hit_max: &[f64; 5],
    stored_crit_min: &[f64; 5],
    stored_crit_max: &[f64; 5],
    crit_chance: f64,
    hit_chance: f64,
    speed: f64,
) -> (f64, f64) {
    let crit_fraction = crit_chance / 100.0;

    let poison_mag = (1.0
        + (arrays.inc(StatId::AilmentMagnitude) + arrays.ailment_mag_inc[0]) / 100.0)
        * lua_round_dec(
            arrays.raw_more(StatId::AilmentMagnitude) * arrays.ailment_mag_more[0],
            2,
        );
    let poison_chance = poison_chance(arrays);
    let poison_dps = if poison_chance > 0.0 {
        let rate_mod = (1.0 + arrays.inc(StatId::PoisonFaster) / 100.0)
            * lua_round_dec(arrays.raw_more(StatId::PoisonFaster), 2);
        let duration_inc = arrays.inc(StatId::EnemyPoisonDuration)
            + arrays.inc(StatId::EnemyAilmentDuration)
            + arrays.inc(StatId::DamagingAilmentDuration);
        let duration_more = lua_round_dec(
            arrays.raw_more(StatId::EnemyPoisonDuration)
                * arrays.raw_more(StatId::EnemyAilmentDuration)
                * arrays.raw_more(StatId::DamagingAilmentDuration),
            2,
        );
        let duration_mod = ((1.0 + duration_inc / 100.0) * duration_more).max(0.0);
        let duration = if rate_mod > 0.0 {
            (snapshot.patch.poison_base_duration_s * duration_mod / rate_mod).max(0.0)
        } else {
            0.0
        };
        let max_stacks = if arrays.flag(StatId::PoisonCanStack) {
            arrays
                .override_value(StatId::PoisonStacks)
                .unwrap_or_else(|| {
                    (1.0 + arrays.base(StatId::PoisonStacks))
                        * lua_round_dec(arrays.raw_more(StatId::PoisonStacks), 2)
                })
        } else {
            1.0
        }
        .max(0.0);
        let raw_stacks = (hit_chance / 100.0) * (poison_chance / 100.0) * duration * speed;
        let stack_potential = if max_stacks > 0.0 {
            raw_stacks / max_stacks
        } else {
            0.0
        };
        let roll_avg = if stack_potential > 1.0 {
            (raw_stacks - (max_stacks - 1.0) * 0.5) / (raw_stacks + 1.0)
        } else {
            0.5
        };
        let ailment_crit_fraction = 1.0 - (1.0 - crit_fraction).powf(stack_potential.max(1.0));
        let hit_min = stored_hit_min[DamageType::Physical.index()]
            + stored_hit_min[DamageType::Chaos.index()];
        let hit_max = stored_hit_max[DamageType::Physical.index()]
            + stored_hit_max[DamageType::Chaos.index()];
        let crit_min = stored_crit_min[DamageType::Physical.index()]
            + stored_crit_min[DamageType::Chaos.index()];
        let crit_max = stored_crit_max[DamageType::Physical.index()]
            + stored_crit_max[DamageType::Chaos.index()];
        let hit_avg = hit_min + (hit_max - hit_min) * roll_avg;
        let crit_avg = crit_min + (crit_max - crit_min) * roll_avg;
        let poison_source =
            hit_avg * (1.0 - ailment_crit_fraction) + crit_avg * ailment_crit_fraction;
        let active_stacks = raw_stacks.min(max_stacks);
        let base_value = poison_source * snapshot.patch.poison_base_dps_fraction * poison_mag;
        let effective = (1.0
            - (f64::from(snapshot.enemy.enemy_chaos_res)
                + snapshot.enemy_debuffs.res_delta[DamageType::Chaos.index()])
                / 100.0)
            .max(0.0);
        base_value * rate_mod * active_stacks * effective
    } else {
        0.0
    };

    let bleed_mag = (1.0
        + (arrays.inc(StatId::AilmentMagnitude) + arrays.ailment_mag_inc[1]) / 100.0)
        * lua_round_dec(
            arrays.raw_more(StatId::AilmentMagnitude) * arrays.ailment_mag_more[1],
            2,
        );
    let bleed_chance = (arrays.base(StatId::BleedChance)
        * (1.0 + arrays.inc(StatId::BleedChance) / 100.0)
        * lua_round_dec(arrays.raw_more(StatId::BleedChance), 2))
    .clamp(0.0, 100.0);
    let bleed_dps = if bleed_chance > 0.0 {
        let rate_mod = (1.0 + arrays.inc(StatId::BleedFaster) / 100.0)
            * lua_round_dec(arrays.raw_more(StatId::BleedFaster), 2);
        let duration_inc = arrays.inc(StatId::EnemyBleedDuration)
            + arrays.inc(StatId::EnemyAilmentDuration)
            + arrays.inc(StatId::DamagingAilmentDuration);
        let duration_more = lua_round_dec(
            arrays.raw_more(StatId::EnemyBleedDuration)
                * arrays.raw_more(StatId::EnemyAilmentDuration)
                * arrays.raw_more(StatId::DamagingAilmentDuration),
            2,
        );
        let duration_mod = ((1.0 + duration_inc / 100.0) * duration_more).max(0.0);
        let duration = if rate_mod > 0.0 {
            (snapshot.patch.bleed_base_duration_s * duration_mod / rate_mod).max(0.0)
        } else {
            0.0
        };
        let max_stacks = 1.0_f64;
        let raw_stacks = (hit_chance / 100.0) * (bleed_chance / 100.0) * duration * speed;
        let stack_potential = raw_stacks / max_stacks;
        let roll_avg = if stack_potential > 1.0 {
            (raw_stacks - (max_stacks - 1.0) * 0.5) / (raw_stacks + 1.0)
        } else {
            0.5
        };
        let ailment_crit_fraction = 1.0 - (1.0 - crit_fraction).powf(stack_potential.max(1.0));
        let hit_min = stored_hit_min[DamageType::Physical.index()];
        let hit_max = stored_hit_max[DamageType::Physical.index()];
        let crit_min = stored_crit_min[DamageType::Physical.index()];
        let crit_max = stored_crit_max[DamageType::Physical.index()];
        let hit_avg = hit_min + (hit_max - hit_min) * roll_avg;
        let crit_avg = crit_min + (crit_max - crit_min) * roll_avg;
        let bleed_source =
            hit_avg * (1.0 - ailment_crit_fraction) + crit_avg * ailment_crit_fraction;
        let active_stacks = raw_stacks.min(max_stacks);
        let base_value = bleed_source * snapshot.patch.bleed_base_dps_fraction * bleed_mag;
        base_value * rate_mod * active_stacks
    } else {
        0.0
    };

    (poison_dps, bleed_dps)
}

fn poison_chance(arrays: &ModDbArrays) -> f64 {
    let base = arrays.base(StatId::PoisonChance) + arrays.base(StatId::AilmentChance);
    let inc = arrays.inc(StatId::PoisonChance) + arrays.inc(StatId::AilmentChance);
    let more = combined_more(arrays, &[StatId::PoisonChance, StatId::AilmentChance]);
    (base * (1.0 + inc / 100.0) * more).clamp(0.0, 100.0)
}

#[derive(Debug, Clone, Copy)]
struct HitPools {
    life: f64,
    energy_shield: f64,
    ward: f64,
    chaos_inoculation: bool,
}

fn physical_hit_shift(arrays: &ModDbArrays) -> [f64; 5] {
    let mut shift = [0.0; 5];
    for (index, hits, all) in [
        (
            1,
            StatId::PhysicalDamageFromHitsTakenAsLightning,
            StatId::PhysicalDamageTakenAsLightning,
        ),
        (
            2,
            StatId::PhysicalDamageFromHitsTakenAsCold,
            StatId::PhysicalDamageTakenAsCold,
        ),
        (
            3,
            StatId::PhysicalDamageFromHitsTakenAsFire,
            StatId::PhysicalDamageTakenAsFire,
        ),
        (
            4,
            StatId::PhysicalDamageFromHitsTakenAsChaos,
            StatId::PhysicalDamageTakenAsChaos,
        ),
    ] {
        shift[index] = (arrays.base(hits) + arrays.base(all)) / 100.0;
    }
    shift[0] = (1.0 - shift[1..].iter().sum::<f64>()).max(0.0);
    shift
}

fn max_hit_shifted_physical(
    pools: HitPools,
    hit_pool_by_type: [f64; 5],
    es_bypass: [f64; 5],
    armour: [f64; 5],
    shift: [f64; 5],
    resists: [f64; 5],
    arrays: &ModDbArrays,
) -> f64 {
    let flat = arrays
        .base(StatId::PhysicalDamageReduction)
        .clamp(0.0, 100.0)
        / 100.0;
    let mut incoming = f64::INFINITY;
    for i in 0..5 {
        if shift[i] > 0.0 && resists[i] > 0.0 {
            let pool = hit_pool_by_type[i];
            incoming = incoming.min(
                (max_hit_with_applied_armour(
                    pool,
                    resists[i],
                    armour[i],
                    if i == 0 { flat } else { 0.0 },
                ) / shift[i])
                    .floor(),
            );
        }
    }
    if !incoming.is_finite() {
        return incoming;
    }
    let mut previous: Option<f64> = None;
    for pass in 0..8 {
        let damage = std::array::from_fn(|i| {
            let raw = incoming * shift[i];
            let reduction = (armour_reduction_f(armour[i], raw) / 100.0
                + if i == 0 { flat } else { 0.0 })
            .clamp(0.0, 0.9);
            (raw * resists[i] * (1.0 - reduction)).round()
        });
        let (life, es, ward, overkill) = reduce_pools(
            pools.life,
            pools.energy_shield,
            pools.ward,
            damage,
            es_bypass,
        );
        let remaining = life + es + ward;
        let excess = overkill - remaining;
        let mut ratio: f64 = 0.0;
        for i in 0..5 {
            if shift[i] > 0.0 {
                let pool = hit_pool_by_type[i];
                if pool > 0.0 {
                    ratio = ratio.max((excess + pool) / pool);
                }
            }
        }
        if ratio <= 0.0 {
            ratio = 1.0;
        }
        let step = if let Some(prev) = previous {
            if prev != 0.0 {
                ((excess - prev) / prev).abs().min(2.0)
            } else {
                1.0
            }
        } else {
            1.0
        };
        let adjust = if step > 1.0 {
            -excess / step
        } else if pass > 0 {
            -excess * step
        } else {
            0.0
        };
        previous = Some(excess);
        incoming = (incoming + adjust) / ratio.sqrt();
        if excess.abs() < 1.0 {
            break;
        }
    }
    incoming
}

fn effective_applied_armour_by_type(
    arrays: &ModDbArrays,
    armour: f64,
    evasion: f64,
    energy_shield: f64,
) -> [f64; 5] {
    let armour_defense = arrays.max(StatId::ArmourDefense).unwrap_or(0.0) / 100.0;
    let ele_armour = arrays.base(StatId::ArmourAppliesToElementalDamageTaken);
    let mut result = [0.0_f64; 5];
    for damage_type in DamageType::ALL {
        let idx = damage_type.index();
        let (pct_armour, pct_evasion, pct_es) = match damage_type {
            DamageType::Physical => (
                100.0,
                arrays.base(StatId::EvasionAppliesToPhysicalDamageTaken),
                arrays.base(StatId::EnergyShieldAppliesToPhysicalDamageTaken),
            ),
            DamageType::Lightning => (
                arrays.base(StatId::ArmourAppliesToLightningDamageTaken) + ele_armour,
                arrays.base(StatId::EvasionAppliesToLightningDamageTaken),
                arrays.base(StatId::EnergyShieldAppliesToLightningDamageTaken),
            ),
            DamageType::Cold => (
                arrays.base(StatId::ArmourAppliesToColdDamageTaken) + ele_armour,
                arrays.base(StatId::EvasionAppliesToColdDamageTaken),
                arrays.base(StatId::EnergyShieldAppliesToColdDamageTaken),
            ),
            DamageType::Fire => (
                arrays.base(StatId::ArmourAppliesToFireDamageTaken) + ele_armour,
                arrays.base(StatId::EvasionAppliesToFireDamageTaken),
                arrays.base(StatId::EnergyShieldAppliesToFireDamageTaken),
            ),
            DamageType::Chaos => (
                arrays.base(StatId::ArmourAppliesToChaosDamageTaken),
                0.0,
                0.0,
            ),
        };
        result[idx] = (armour * pct_armour / 100.0) * (1.0 + armour_defense)
            + (evasion * pct_evasion / 100.0).max(0.0)
            + (energy_shield * pct_es / 100.0).max(0.0);
    }
    result
}

fn max_hit_with_applied_armour(
    total_pool: f64,
    resist_mult: f64,
    applied_armour: f64,
    flat_dr: f64,
) -> f64 {
    if total_pool <= 0.0 {
        return 0.0;
    }
    if resist_mult <= 0.0 {
        return f64::INFINITY;
    }
    let no_dr = total_pool / resist_mult;
    if applied_armour <= 0.0 && flat_dr <= 0.0 {
        return no_dr;
    }
    let one_minus_flat = (1.0 - flat_dr).clamp(0.0, 1.0);
    let a = ARMOUR_RATIO * one_minus_flat;
    let b = applied_armour * one_minus_flat - applied_armour - no_dr * ARMOUR_RATIO;
    let c = -no_dr * applied_armour;
    let raw = if a.abs() > f64::EPSILON {
        (((b * b - 4.0 * a * c).max(0.0)).sqrt() - b) / (2.0 * a)
    } else {
        no_dr / one_minus_flat.max(0.01)
    };
    let max_dr = no_dr / (1.0 - 90.0 / 100.0);
    raw.min(max_dr).max(no_dr)
}

fn max_hit_physical_continuous(total_pool: f64, armour: f64, arrays: &ModDbArrays) -> f64 {
    if total_pool <= 0.0 {
        return 0.0;
    }
    let flat_reduction = (arrays.base(StatId::PhysicalDamageReduction) / 100.0).clamp(0.0, 1.0);
    max_hit_with_applied_armour(total_pool, 1.0, armour, flat_reduction)
}

#[cfg(test)]
fn max_hit_physical(pools: HitPools, armour: f64, arrays: &ModDbArrays) -> f64 {
    max_hit_physical_continuous(
        pools.life + pools.energy_shield + pools.ward,
        armour,
        arrays,
    )
    .floor()
}

#[cfg(test)]
fn max_hit_elemental_continuous(pools: HitPools, resist: f64) -> f64 {
    max_hit_with_applied_armour(
        pools.life + pools.energy_shield + pools.ward,
        (1.0 - resist / 100.0).max(0.0),
        0.0,
        0.0,
    )
}

#[cfg(test)]
fn max_hit_elemental(pools: HitPools, resist: f64) -> f64 {
    max_hit_elemental_continuous(pools, resist).round()
}

/// Effective character resistance against an incoming enemy hit.
fn incoming_resistance(resist: f64, penetration: f64) -> f64 {
    if resist > 0.0 {
        (resist - penetration).max(0.0)
    } else {
        resist
    }
}

/// Compute PoB2-exact `total_ehp`, continuous analytical `smooth_ehp`, and
/// post-mitigation enemy hit total (used by recoup recovery).
#[allow(clippy::too_many_arguments)]
fn compute_ehp_and_smooth(
    pools: HitPools,
    arrays: &ModDbArrays,
    applied_armour: [f64; 5],
    fire_res: f64,
    cold_res: f64,
    lightning_res: f64,
    chaos_res: f64,
    block_chance: f64,
    block_effect: f64,
    deflect_chance: f64,
    deflect_effect: f64,
    evade_chance: f64,
    es_bypass: [f64; 5],
    physical_shift: [f64; 5],
    enemy: EnemyConfig,
) -> (f64, f64, f64) {
    // PoB2 `CalcDefence.lua`: `EnemyModifier` LIST mods can make the enemy's
    // hits never (or always) critical.
    let enemy_always_crit =
        StatId::from_name("EnemyModifier:AlwaysCrit").is_some_and(|stat| arrays.flag(stat));
    let enemy_crit_chance = if arrays.flag(StatId::EnemyModifierNeverCrit) {
        0.0
    } else if enemy_always_crit {
        100.0
    } else {
        (f64::from(enemy.enemy_crit_chance) * (1.0 - evade_chance / 100.0)).clamp(0.0, 100.0)
    };
    // PoB2 `CalcDefence.lua` folds `EnemyModifier` Hit-tagged CritMultiplier
    // INC mods (e.g. "Hits against you have 20% reduced Critical Damage
    // Bonus") into the enemy's critical damage bonus.
    let enemy_crit_damage = f64::from(enemy.enemy_crit_dmg)
        * (1.0 + arrays.inc(StatId::EnemyModifierCritMultiplier) / 100.0);
    let enemy_crit_effect = 1.0 + enemy_crit_chance / 100.0 * enemy_crit_damage / 100.0;
    // PoB2's `TakenHit` applies the rounded armour reduction to the critical
    // adjusted enemy hit, then resistance. Negative resistances ignore enemy
    // penetration.
    let incoming_phys = f64::from(enemy.enemy_phys_dmg) * enemy_crit_effect;
    let phys_damage = incoming_phys * physical_shift[0];
    let ele_damage = f64::from(enemy.enemy_ele_dmg) * enemy_crit_effect;
    let ltn_damage = ele_damage + incoming_phys * physical_shift[1];
    let cold_damage = ele_damage + incoming_phys * physical_shift[2];
    let fire_damage = ele_damage + incoming_phys * physical_shift[3];
    let chaos_damage =
        f64::from(enemy.enemy_chaos_dmg) * enemy_crit_effect + incoming_phys * physical_shift[4];
    let ele_pen = f64::from(enemy.enemy_ele_pen);
    let chaos_pen = f64::from(enemy.enemy_chaos_pen);

    let phys_red_raw =
        armour_reduction_f(applied_armour[DamageType::Physical.index()], phys_damage);
    let ltn_red_raw = armour_reduction_f(applied_armour[DamageType::Lightning.index()], ltn_damage);
    let cold_red_raw = armour_reduction_f(applied_armour[DamageType::Cold.index()], cold_damage);
    let fire_red_raw = armour_reduction_f(applied_armour[DamageType::Fire.index()], fire_damage);
    let chaos_red_raw = armour_reduction_f(applied_armour[DamageType::Chaos.index()], chaos_damage);

    let ltn_res_mult = (1.0 - incoming_resistance(lightning_res, ele_pen) / 100.0).max(0.0);
    let cold_res_mult = (1.0 - incoming_resistance(cold_res, ele_pen) / 100.0).max(0.0);
    let fire_res_mult = (1.0 - incoming_resistance(fire_res, ele_pen) / 100.0).max(0.0);
    let chaos_res_mult = if pools.chaos_inoculation {
        0.0
    } else {
        (1.0 - incoming_resistance(chaos_res, chaos_pen) / 100.0).max(0.0)
    };

    let taken = [
        phys_damage * (1.0 - phys_red_raw.round().min(90.0) / 100.0).max(0.0),
        ltn_damage * ltn_res_mult * (1.0 - ltn_red_raw.round().min(90.0) / 100.0).max(0.0),
        cold_damage * cold_res_mult * (1.0 - cold_red_raw.round().min(90.0) / 100.0).max(0.0),
        fire_damage * fire_res_mult * (1.0 - fire_red_raw.round().min(90.0) / 100.0).max(0.0),
        chaos_damage * chaos_res_mult * (1.0 - chaos_red_raw.round().min(90.0) / 100.0).max(0.0),
    ];
    let taken_smooth = [
        phys_damage * (1.0 - phys_red_raw.min(90.0) / 100.0).max(0.0),
        ltn_damage * ltn_res_mult * (1.0 - ltn_red_raw.min(90.0) / 100.0).max(0.0),
        cold_damage * cold_res_mult * (1.0 - cold_red_raw.min(90.0) / 100.0).max(0.0),
        fire_damage * fire_res_mult * (1.0 - fire_red_raw.min(90.0) / 100.0).max(0.0),
        chaos_damage * chaos_res_mult * (1.0 - chaos_red_raw.min(90.0) / 100.0).max(0.0),
    ];
    let total_incoming =
        f64::from(enemy.enemy_phys_dmg + 3.0 * enemy.enemy_ele_dmg + enemy.enemy_chaos_dmg);

    let block_multiplier = (1.0 - block_chance / 100.0 * block_effect / 100.0).max(0.0);
    let deflect_multiplier = if deflect_chance >= 100.0 {
        1.0
    } else {
        (1.0 - deflect_chance * deflect_effect / 10000.0).max(0.0)
    };
    let hit_mit_scale = block_multiplier * deflect_multiplier;
    let damage = taken.map(|value| value * hit_mit_scale);
    let damage_smooth = taken_smooth.map(|value| value * hit_mit_scale);
    let taken_hit_total: f64 = damage_smooth.iter().sum();
    let not_hit_chance = (evade_chance / 100.0).clamp(0.0, 1.0);
    let total_ehp = if not_hit_chance >= 1.0 {
        f64::INFINITY
    } else {
        let hits = mitigated_hits_to_die(pools, damage, es_bypass);
        if hits.is_finite() {
            hits / (1.0 - not_hit_chance) * total_incoming
        } else {
            f64::INFINITY
        }
    };

    // Continuous analytical EHP without integer hit-count or armour-rounding discontinuities.
    let smooth_ehp = if not_hit_chance >= 1.0 || taken_hit_total <= 0.0 {
        f64::INFINITY
    } else {
        let chaos_dmg = damage_smooth[DamageType::Chaos.index()];
        let non_chaos_dmg = taken_hit_total - chaos_dmg;
        let es_drain_per_hit = non_chaos_dmg + 2.0 * chaos_dmg;
        let es_hits = if pools.energy_shield > 0.0 && es_drain_per_hit > 0.0 {
            pools.energy_shield / es_drain_per_hit
        } else {
            0.0
        };
        let life_ward_hits = (pools.life + pools.ward) / taken_hit_total;
        let continuous_hits = es_hits + life_ward_hits;
        continuous_hits / (1.0 - not_hit_chance) * total_incoming
    };

    (total_ehp, smooth_ehp, taken_hit_total)
}

/// Compute sustainable recovery per second from regeneration, leech, recoup,
/// and active life flasks.
fn compute_recovery_per_sec(
    snapshot: &CalcSnapshot,
    arrays: &ModDbArrays,
    pools: HitPools,
    total_dps: f64,
    taken_hit_total: f64,
    life_flasks_disabled: bool,
) -> (f64, f64) {
    let life_regen =
        if arrays.flag(StatId::NoLifeRegen) || arrays.flag(StatId::CannotRecoverLifeOutsideLeech) {
            0.0
        } else {
            ((arrays.base(StatId::LifeRegen)
                + pools.life * arrays.base(StatId::LifeRegenPercent) / 100.0)
                * (1.0 + arrays.inc(StatId::LifeRegen) / 100.0)
                * lua_round_dec(arrays.raw_more(StatId::LifeRegen), 2))
            .max(0.0)
        };

    let es_regen = if arrays.flag(StatId::NoEnergyShieldRegen) {
        0.0
    } else {
        ((arrays.base(StatId::EnergyShieldRegen)
            + pools.energy_shield * arrays.base(StatId::EnergyShieldRegenPercent) / 100.0)
            * (1.0 + arrays.inc(StatId::EnergyShieldRegen) / 100.0)
            * lua_round_dec(arrays.raw_more(StatId::EnergyShieldRegen), 2))
        .max(0.0)
    };

    let ward_regen = (arrays.base(StatId::WardRegen)
        + pools.ward * arrays.base(StatId::WardRegenPercent) / 100.0)
        .max(0.0);

    let life_leech = if arrays.flag(StatId::CannotLeechLife) || total_dps <= 0.0 {
        0.0
    } else {
        let leech_pct = (arrays.base(StatId::LifeLeech)
            + arrays.base(StatId::DamageLifeLeech)
            + arrays.base(StatId::PhysicalDamageLifeLeech))
        .max(0.0)
            / 100.0;
        let rate_mult = (1.0 + arrays.inc(StatId::LifeLeechRate) / 100.0).max(0.0);
        let max_rate = pools.life * (0.20 + arrays.base(StatId::MaxLifeLeechRate) / 100.0).max(0.0);
        (total_dps * leech_pct * rate_mult).min(max_rate)
    };

    let es_leech = if pools.energy_shield <= 0.0 || total_dps <= 0.0 {
        0.0
    } else {
        let leech_pct = arrays.base(StatId::EnergyShieldLeech).max(0.0) / 100.0;
        (total_dps * leech_pct).min(pools.energy_shield * 0.10)
    };

    let life_recoup_pct = arrays.base(StatId::LifeRecoup).max(0.0) / 100.0;
    let es_recoup_pct = (arrays.base(StatId::EnergyShieldRecoup)
        + if arrays.flag(StatId::AddLifeRecoupToEnergyShieldRecoup) {
            arrays.base(StatId::LifeRecoup)
        } else {
            0.0
        })
    .max(0.0)
        / 100.0;
    let life_recoup = taken_hit_total * life_recoup_pct / 8.0;
    let es_recoup = taken_hit_total * es_recoup_pct / 8.0;

    let flask_life_recovery = if life_flasks_disabled {
        0.0
    } else {
        snapshot.active_life_flask_recovery_per_sec
    };

    // Degens (e.g. Demon Form stacks) consume recovery; they are not a free
    // buff when ranking builds.
    let life_degen = arrays.base(StatId::LifeDegen).max(0.0);

    let life_recovery = life_regen + life_leech + flask_life_recovery + life_recoup - life_degen;
    let recovery = life_recovery + es_regen + es_leech + ward_regen + es_recoup;
    (recovery, life_recovery)
}

/// Simulate PoB2's `reducePoolsByDamage` / `numberOfHitsToDie` for the simple
/// case with life, energy shield and runic ward (no aegis, guard, MoM or regen).
fn mitigated_hits_to_die(pools: HitPools, damage: [f64; 5], es_bypass: [f64; 5]) -> f64 {
    let damage_total: f64 = damage.iter().sum();
    if damage_total <= 0.0 {
        return f64::INFINITY;
    }
    let mut life = pools.life;
    let mut energy_shield = pools.energy_shield;
    let mut ward = pools.ward;
    let mut overkill = 0.0;
    let mut hits = 0.0;
    // PoB2 caps its accelerated simulation; this bound is far beyond any
    // realistic generated build.
    while life > 0.0 && hits < 200_000.0 {
        let (next_life, next_es, next_ward, hit_overkill) =
            reduce_pools(life, energy_shield, ward, damage, es_bypass);
        life = next_life;
        energy_shield = next_es;
        ward = next_ward;
        overkill += hit_overkill;
        hits += 1.0;
    }
    if life > 0.0 {
        return f64::INFINITY;
    }
    (hits - overkill / damage_total).max(0.0)
}

fn reduce_pools(
    life: f64,
    energy_shield: f64,
    ward: f64,
    damage: [f64; 5],
    es_bypass: [f64; 5],
) -> (f64, f64, f64, f64) {
    let mut life = life;
    let mut energy_shield = energy_shield;
    let mut ward = ward;
    let mut overkill = 0.0;
    // PoB2 drains energy shield in reverse damage-type order so chaos damage
    // (which costs double ES) is applied first (`CalcDefence.lua:588-672`).
    for index in (0..damage.len()).rev() {
        let mut remainder = damage[index];
        if remainder <= 0.0 {
            continue;
        }
        let es_multiplier = if index == DamageType::Chaos.index() {
            2.0
        } else {
            1.0
        };
        let bypass = es_bypass[index];
        if energy_shield > 0.0 && bypass < 1.0 {
            let eb_pool = if bypass > 0.0 {
                (life / bypass * es_multiplier - life)
                    .max(0.0)
                    .min(energy_shield)
            } else {
                energy_shield
            };
            let taken = (remainder * (1.0 - bypass)).min(eb_pool / es_multiplier);
            energy_shield -= taken * es_multiplier;
            remainder -= taken;
        }
        if life > 0.0 {
            let taken = remainder.min((life - 1.0).max(0.0));
            life -= taken;
            remainder -= taken;
            if ward > 0.0 {
                let taken = remainder.min(ward);
                ward -= taken;
                remainder -= taken;
            }
            if remainder > 0.0 {
                let taken = remainder.min(life);
                life -= taken;
                remainder -= taken;
            }
        }
        overkill += remainder;
    }
    (life, energy_shield, ward, overkill)
}

/// Compatibility helper: sum a base stat by name at prepare time.
#[must_use]
pub fn stat_sum(_ir: &GameIr, db: &ModDb, name: &str) -> f64 {
    StatId::from_name(name).map_or(0.0, |stat| db.arrays.base(stat))
}

/// Compatibility helper: check whether a compile-time mod is local.
#[must_use]
pub fn is_local_item_stat(ir: &GameIr, compiled: &CompiledMod) -> bool {
    let name = ir.stat_name(compiled.stat);
    is_local_weapon_stat(name) || is_local_armour_stat(name)
}

#[cfg(test)]
mod tests {
    use pob_ir::graph::{PassiveGraph, PassiveNode, PassiveNodeType};
    use pob_ir::schema::GameIr;
    use pob_ir::stat_ids::STAT_NAMES;
    use pob_ir::{CompiledMod, ModType, StatId};

    use super::{CalcEngine, armour_reduction_f, hit_chance, monster_hit_chance};
    use crate::input::{ActiveSkillInput, CalcBuildInput};
    use crate::mod_db::ScratchEval;

    fn test_ir() -> GameIr {
        GameIr {
            pob_version: "0_5".to_string(),
            stat_names: STAT_NAMES.iter().map(|name| (*name).to_string()).collect(),
            tag_strings: Vec::new(),
            mods: Vec::new(),
            tags: Vec::new(),
            passive_graph: PassiveGraph {
                nodes: Vec::new(),
                adjacency: Vec::new(),
                dense_index: Vec::new(),
                classes: Vec::new(),
                attribute_pool: pob_ir::HighwayAttributePool::default(),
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
            patch_constants: pob_ir::PatchConstantsIr::default(),
        }
    }

    fn add_keystone(ir: &mut GameIr, id: u32, stat: StatId) {
        let offset = ir.mods.len() as u32;
        ir.mods.push(CompiledMod {
            stat: stat.as_u16(),
            mod_type: ModType::Flag,
            value: 1.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        });
        let dense = ir.passive_graph.nodes.len() as u32;
        ir.passive_graph.dense_index.push((id, dense));
        ir.passive_graph.nodes.push(PassiveNode {
            id,
            name: format!("{stat:?}"),
            node_type: PassiveNodeType::Keystone,
            ascendancy_id: None,
            is_attribute_node: false,
            mod_offset: offset,
            mod_len: 1,
            adj_offset: 0,
            adj_len: 0,
            x: 0.0,
            y: 0.0,
        });
    }

    #[test]
    fn poe2_armour_reduction_matches_formula() {
        let reduction = armour_reduction_f(1000.0, 500.0);
        assert!((reduction - (1000.0 / (1000.0 + 5000.0) * 100.0)).abs() < 1e-4);
    }

    #[test]
    fn player_hit_chance_matches_pob() {
        assert_eq!(hit_chance(1000.0, 1000.0), 96.0);
        assert_eq!(hit_chance(0.0, 100.0), 100.0);
        assert_eq!(hit_chance(1_000_000.0, 0.0), 5.0);
    }

    #[test]
    fn monster_hit_chance_matches_pob() {
        let chance = monster_hit_chance(1000.0, 1000.0);
        let expected = ((1.0_f64 - (0.95 * 1000.0) / (1000.0 + 4000.0)) * 100.0).round();
        assert_eq!(chance, expected);
    }

    #[test]
    fn evaluate_minimal_build_is_deterministic() {
        let ir = test_ir();
        let mut input = CalcBuildInput::new(90, 10);
        input.main_skill = ActiveSkillInput::new("MeleeQuarterstaffPlayer", 20);
        let engine = CalcEngine::new();
        let mut scratch = ScratchEval::new();
        let first = engine.evaluate(&ir, &input, &mut scratch);
        let second = engine.evaluate(&ir, &input, &mut scratch);
        assert_eq!(first, second);
        assert!(first.life > 1.0);
        assert!(first.mana > 1.0);
        assert_eq!(first.crit_chance, 0.0);
        assert!(first.legality.is_legal());
    }

    #[test]
    fn chaos_inoculation_sets_life_to_one() {
        let mut ir = test_ir();
        add_keystone(&mut ir, 1, StatId::ChaosInoculation);
        let mut input = CalcBuildInput::new(90, 10);
        input.shared_nodes = vec![1];
        input.main_skill = ActiveSkillInput::new("MeleeQuarterstaffPlayer", 20);
        let output = CalcEngine::new().evaluate(&ir, &input, &mut ScratchEval::new());
        assert_eq!(output.life, 1.0);
        assert!(output.keystones.chaos_inoculation);
        assert!(output.chaos_max_hit > 1.0e8);
    }

    #[test]
    fn conversion_is_single_step_and_preserves_total() {
        let base_min = [100.0, 0.0, 0.0, 0.0, 20.0];
        let base_max = [200.0, 0.0, 0.0, 0.0, 40.0];
        let mut skill = super::SkillSnapshot::default();
        // 80% physical to cold.
        skill.conversion[0][2] = 80.0;
        let (min, max) = super::apply_conversion(&base_min, &base_max, &skill);
        assert!((min[0] - 20.0).abs() < 1e-5);
        assert!((min[2] - 80.0).abs() < 1e-5);
        assert!((min[4] - 20.0).abs() < 1e-5);
        assert!((max[0] - 40.0).abs() < 1e-5);
        assert!((max[2] - 160.0).abs() < 1e-5);
        let total_in = base_min.iter().sum::<f64>();
        let total_out = min.iter().sum::<f64>();
        assert!((total_in - total_out).abs() < 1e-4);
    }

    #[test]
    fn conversion_over_100_percent_is_scaled() {
        let base_min = [100.0, 0.0, 0.0, 0.0, 0.0];
        let base_max = [100.0, 0.0, 0.0, 0.0, 0.0];
        let mut skill = super::SkillSnapshot::default();
        skill.conversion[0][2] = 80.0;
        skill.conversion[0][3] = 80.0;
        let (min, _) = super::apply_conversion(&base_min, &base_max, &skill);
        assert!((min[2] - 50.0).abs() < 1e-5);
        assert!((min[3] - 50.0).abs() < 1e-5);
        assert!(min[0].abs() < 1e-5);
    }

    #[test]
    fn max_hit_physical_matches_pob_quadratic() {
        let pools = super::HitPools {
            life: 1000.0,
            energy_shield: 0.0,
            ward: 0.0,
            chaos_inoculation: false,
        };
        let mut arrays = super::ModDbArrays::new();
        arrays.add_base(StatId::PhysicalDamageReduction, 0.0);
        let armour = 5000.0_f64;
        let expected = {
            let hp = 1000.0_f64;
            let a = 10.0;
            let b = -hp * 10.0;
            let c = -hp * armour;
            (((b * b - 4.0 * a * c).sqrt()) - b) / (2.0 * a)
        };
        let actual = super::max_hit_physical(pools, armour, &arrays);
        assert!((actual - expected.floor()).abs() < 1e-6);
    }

    #[test]
    fn elemental_max_hit_divides_by_mitigation() {
        let pools = super::HitPools {
            life: 1000.0,
            energy_shield: 300.0,
            ward: 0.0,
            chaos_inoculation: false,
        };
        assert_eq!(super::max_hit_elemental(pools, 50.0), 2600.0);
        assert_eq!(super::max_hit_elemental(pools, 75.0), 5200.0);
    }

    #[test]
    fn mod_db_accumulates_in_f64_without_f32_precision_loss() {
        let mut arrays = super::ModDbArrays::new();
        arrays.add_base(StatId::Life, 16_777_216.0);
        arrays.add_base(StatId::Life, 1.0);
        assert_eq!(arrays.base(StatId::Life), 16_777_217.0);
    }

    #[test]
    fn coupled_per_stat_dynamic_mods_converge_in_two_passes() {
        use pob_ir::Tag;
        let mut ir = test_ir();
        // Tag 0: PerStat Str / 10 (for Life); Tag 1: PerStat Int / 10 (for Str).
        ir.tags.push(Tag::PerStat {
            stat: StatId::Str.as_u16(),
            div: 10.0,
            limit: 0.0,
        });
        ir.tags.push(Tag::PerStat {
            stat: StatId::Int.as_u16(),
            div: 10.0,
            limit: 0.0,
        });
        // Put the Str-dependent Life mod BEFORE the Int-dependent Str mod so
        // a single pass would miss the Str gained from Int.
        let life_per_str = CompiledMod {
            stat: StatId::Life.as_u16(),
            mod_type: ModType::Base,
            value: 10.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 1,
        };
        let str_per_int = CompiledMod {
            stat: StatId::Str.as_u16(),
            mod_type: ModType::Base,
            value: 20.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 1,
            tag_len: 1,
        };
        let mut input = CalcBuildInput::new(1, 10);
        input.quest_rewards = crate::input::QuestRewards::none();
        // Static Int = 100 (+7 class base = 107 -> floor(107/10) = 10 -> +200 Str).
        let mut ring = crate::weapon::ParsedItem::new("Test Ring");
        ring.global_mods = vec![
            CompiledMod {
                stat: StatId::Int.as_u16(),
                mod_type: ModType::Base,
                value: 100.0,
                flags: 0,
                keyword_flags: 0,
                tag_offset: 0,
                tag_len: 0,
            },
            life_per_str,
            str_per_int,
        ];
        input.items.ring1 = Some(ring);

        let engine = CalcEngine::new();
        let mut scratch = ScratchEval::new();
        let output = engine.evaluate(&ir, &input, &mut scratch);
        // Base Str = 7, +200 from Int = 207 -> floor(207/10) = 20 -> +200 Life from PerStat!
        assert_eq!(output.int, 107.0);
        assert_eq!(output.str, 207.0);
        // Level 1 base life = 12*1 + 16 = 28; + 2*207 = 414; + 200 from PerStat = 642.
        assert_eq!(output.life, 642.0);
    }

    #[test]
    fn defence_conversion_over_100_percent_is_normalized() {
        let (norm, total) =
            super::normalize_defence_conversion_row([80.0, 0.0, 80.0, 0.0, 0.0, 0.0]);
        assert!((total - 100.0).abs() < 1e-12);
        assert!((norm[0] - 50.0).abs() < 1e-12);
        assert!((norm[2] - 50.0).abs() < 1e-12);

        let ir = test_ir();
        let mut input = CalcBuildInput::new(1, 10);
        input.quest_rewards = crate::input::QuestRewards::none();
        let mut body = crate::weapon::ParsedItem::new("Test Body");
        body.global_mods = vec![
            CompiledMod {
                stat: StatId::Life.as_u16(),
                mod_type: ModType::Base,
                value: 1000.0,
                flags: 0,
                keyword_flags: 0,
                tag_offset: 0,
                tag_len: 0,
            },
            CompiledMod {
                stat: StatId::LifeConvertToArmour.as_u16(),
                mod_type: ModType::Base,
                value: 80.0,
                flags: 0,
                keyword_flags: 0,
                tag_offset: 0,
                tag_len: 0,
            },
            CompiledMod {
                stat: StatId::LifeConvertToEnergyShield.as_u16(),
                mod_type: ModType::Base,
                value: 80.0,
                flags: 0,
                keyword_flags: 0,
                tag_offset: 0,
                tag_len: 0,
            },
        ];
        input.items.body_armour = Some(body);
        let output = CalcEngine::new().evaluate(&ir, &input, &mut ScratchEval::new());
        // Total base life = 28 + 14 (Str=7) + 1000 = 1042; split 50%/50% = 521 Armour, 521 ES.
        assert_eq!(output.armour, 521.0);
        assert_eq!(output.energy_shield, 521.0);
        assert_eq!(output.life, 1.0);
    }

    #[test]
    fn highway_attribute_pool_and_disconnected_allocations_apply() {
        let mut ir = test_ir();
        // Add a disconnected notable node 999 granting +50 flat Life.
        let offset = ir.mods.len() as u32;
        ir.mods.push(CompiledMod {
            stat: StatId::Life.as_u16(),
            mod_type: ModType::Base,
            value: 50.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        });
        ir.passive_graph.dense_index.push((999, 0));
        ir.passive_graph.nodes.push(PassiveNode {
            id: 999,
            name: "Anointed Notable".to_string(),
            node_type: PassiveNodeType::Notable,
            ascendancy_id: None,
            is_attribute_node: false,
            mod_offset: offset,
            mod_len: 1,
            adj_offset: 0,
            adj_len: 0,
            x: 100.0,
            y: 200.0,
        });

        let mut base_input = CalcBuildInput::new(10, 10);
        base_input.quest_rewards = crate::input::QuestRewards::none();
        let engine = CalcEngine::new();
        let baseline = engine.evaluate(&ir, &base_input, &mut ScratchEval::new());

        let mut with_addendum = base_input;
        with_addendum.attribute_pool = pob_ir::HighwayAttributePool {
            available_nodes: vec![1, 2, 3, 4],
            str_count: 2,
            dex_count: 1,
            int_count: 1,
        };
        with_addendum.disconnected_allocations.anoints = vec![999];
        let after = engine.evaluate(&ir, &with_addendum, &mut ScratchEval::new());

        assert_eq!(after.str, baseline.str + 10.0);
        assert_eq!(after.dex, baseline.dex + 5.0);
        assert_eq!(after.int, baseline.int + 5.0);
        // +50 flat life from anoint + 20 life from +10 Str.
        assert_eq!(after.life, baseline.life + 70.0);
        assert!(after.legality.is_legal());
    }

    #[test]
    fn loadout_1_0_charms_flasks_catalysts_sanctification_provenance_and_spirit() {
        use crate::input::{CharmInput, FlaskInput, FlaskKind, PersistentSpiritSkill};
        use crate::legality::LegalityViolation;
        use crate::weapon::{
            CatalystKind, CatalystQuality, ItemProvenance, ParsedItem, RuneSocket, Sanctification,
        };

        let ir = test_ir();
        let mut input = CalcBuildInput::new(90, 10);
        input.quest_rewards = crate::input::QuestRewards::campaign(); // 100 Spirit

        // Jewellery with Flesh Catalyst (20% -> floor(33 * 1.2) = 39) + Sanctification (1.15 -> floor(33 * 1.15) = 37, then * 1.2 = floor(44.4) = 44)
        let mut ring = ParsedItem::new("Ruby Ring");
        ring.catalyst = CatalystQuality {
            kind: CatalystKind::Flesh,
            quality: 20,
        };
        ring.sanctification = Sanctification::active(1.15);
        ring.provenance = ItemProvenance {
            desecrated: true,
            fractured: true,
            corrupted: true,
            desecrated_mod_count: 1,
            fractured_mod_count: 1,
        };
        ring.global_mods = vec![CompiledMod {
            stat: StatId::Life.as_u16(),
            mod_type: ModType::Base,
            value: 33.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        }];
        ring.desecrated_mods = vec![CompiledMod {
            stat: StatId::FireResist.as_u16(),
            mod_type: ModType::Base,
            value: 20.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        }];
        ring.corrupted_implicits = vec![CompiledMod {
            stat: StatId::ColdResist.as_u16(),
            mod_type: ModType::Base,
            value: 15.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        }];
        // Bonded rune with explicit bonded mod.
        let mut bonded = RuneSocket::bonded("Custom Soul Core");
        bonded.bonded_mods = vec![CompiledMod {
            stat: StatId::EnergyShield.as_u16(),
            mod_type: ModType::Base,
            value: 40.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        }];
        ring.runes = vec![bonded];
        input.items.ring1 = Some(ring);

        // Active charm + active life flask.
        input.charms = vec![CharmInput {
            name: "Ruby Charm".to_string(),
            active: true,
            mods: vec![CompiledMod {
                stat: StatId::FireResist.as_u16(),
                mod_type: ModType::Base,
                value: 25.0,
                flags: 0,
                keyword_flags: 0,
                tag_offset: 0,
                tag_len: 0,
            }],
            charges_used: 20,
            max_charges: 40,
            duration_s: 3.0,
        }];
        input.flasks = vec![FlaskInput {
            name: "Ultimate Life Flask".to_string(),
            kind: FlaskKind::Life,
            active: true,
            recovery_amount: 900.0,
            duration_s: 3.0,
            instant_fraction: 0.0,
            max_charges: 50.0,
            charges_per_use: 10.0,
            charges_per_s: 0.0,
            mods: Vec::new(),
        }];

        // Persistent Spirit across WS1 and WS2.
        input.persistent_spirit_skills = vec![
            PersistentSpiritSkill {
                skill_id: "HeraldOfIce".to_string(),
                spirit_cost: 30.0,
                active_in_ws1: true,
                active_in_ws2: true,
                mods: Vec::new(),
            },
            PersistentSpiritSkill {
                skill_id: "WindDancer".to_string(),
                spirit_cost: 30.0,
                active_in_ws1: true,
                active_in_ws2: false,
                mods: Vec::new(),
            },
            PersistentSpiritSkill {
                skill_id: "GhostDance".to_string(),
                spirit_cost: 40.0,
                active_in_ws1: false,
                active_in_ws2: true,
                mods: Vec::new(),
            },
        ];

        let engine = CalcEngine::new();
        let output = engine.evaluate(&ir, &input, &mut ScratchEval::new());
        assert!(output.legality.is_legal());
        assert_eq!(output.energy_shield, 40.0);
        // Fire res: -60 base + 10 campaign + floor(20*1.15)=23 desecrated + 25 charm = -2.
        assert_eq!(output.fire_res, -2.0);
        // Cold res: -60 base + 10 campaign + 15 corrupted implicit = -35.
        assert_eq!(output.cold_res, -35.0);
        // Spirit: 100 total; WS1=60, WS2=70, active WS1 unreserved=40, shared budget=100-70=30.
        assert_eq!(output.persistent_spirit_reserved_ws1, 60.0);
        assert_eq!(output.persistent_spirit_reserved_ws2, 70.0);
        assert_eq!(output.spirit_unreserved, 40.0);
        assert_eq!(output.shared_spirit_budget, 30.0);
        // Flask recovery = 900 / 3 = 300/sec.
        assert!((output.recovery_per_sec - 300.0).abs() < 1e-6);

        // Exceeding 6 charms triggers TooManyCharms violation.
        for _ in 0..6 {
            input.charms.push(CharmInput::default());
        }
        let illegal = engine.evaluate(&ir, &input, &mut ScratchEval::new());
        assert!(
            illegal
                .legality
                .iter()
                .any(|v| matches!(v, LegalityViolation::TooManyCharms { count: 7, max: 6 }))
        );
    }

    #[test]
    fn smooth_ehp_and_continuous_max_hits_are_strictly_monotonic() {
        let ir = test_ir();
        let engine = CalcEngine::new();
        let mut input = CalcBuildInput::new(90, 10);
        let mut body = crate::weapon::ParsedItem::new("Armour Test");
        body.global_mods = vec![CompiledMod {
            stat: StatId::Armour.as_u16(),
            mod_type: ModType::Base,
            value: 1000.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        }];
        input.items.body_armour = Some(body);
        let a = engine.evaluate(&ir, &input, &mut ScratchEval::new());
        input.items.body_armour.as_mut().unwrap().global_mods[0].value = 1005.0;
        let b = engine.evaluate(&ir, &input, &mut ScratchEval::new());

        assert!(b.smooth_ehp > a.smooth_ehp);
        assert!(b.phys_max_hit_continuous > a.phys_max_hit_continuous);
    }

    #[test]
    fn patch_constants_drive_ailment_and_crit_calculations() {
        let mut ir = test_ir();
        let mut input = CalcBuildInput::new(90, 10);
        let mut weapon = crate::weapon::ParsedItem::new("Test Dagger");
        weapon.item_type = "Dagger".to_string();
        weapon.base_weapon = Some(crate::weapon::WeaponBaseStats {
            phys_min: 100.0,
            phys_max: 100.0,
            crit: 50.0,
            aps: 1.0,
            range: 10.0,
        });
        weapon.global_mods = vec![CompiledMod {
            stat: StatId::PoisonChance.as_u16(),
            mod_type: ModType::Base,
            value: 100.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        }];
        input.items.weapon1 = Some(weapon);
        // Add a simple attack skill so poison_dps is non-zero.
        ir.skills.push(pob_ir::schema::SkillIr {
            id: "TestAttack".to_string(),
            gem_id: "TestAttack".to_string(),
            name: "TestAttack".to_string(),
            tags: vec!["attack".to_string(), "melee".to_string()],
            stat_sets: vec![pob_ir::schema::StatSetIr {
                label: "Default".to_string(),
                base_effectiveness: 1.0,
                crit_chance: 0.0,
                cast_time: 1.0,
                attack_speed_multiplier: 0.0,
                damage_effectiveness: 1.0,
                cooldown: 0.0,
                mana_cost: 0.0,
                spirit_cost: 0.0,
                cannot_be_evaded: true,
                can_cull: false,
                show_average: false,
                mod_offset: 0,
                mod_len: 0,
                levels: vec![pob_ir::schema::SkillLevelIr {
                    level: 15,
                    req_level: 1,
                    damage_multiplier: 1.0,
                    mana_cost: 0.0,
                    crit_chance: 0.0,
                    mana_multiplier: 0.0,
                    flat_phys_min: 0.0,
                    flat_phys_max: 0.0,
                    flat_chaos_min: 0.0,
                    flat_chaos_max: 0.0,
                    flat_fire_min: 0.0,
                    flat_fire_max: 0.0,
                    flat_cold_min: 0.0,
                    flat_cold_max: 0.0,
                    flat_lightning_min: 0.0,
                    flat_lightning_max: 0.0,
                    mod_offset: 0,
                    mod_len: 0,
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        });
        input.main_skill = ActiveSkillInput::new("TestAttack", 1)
            .with_source(pob_ir::GrantedSkillSource::ItemGranted { item_level: 85 });

        let engine = CalcEngine::new();
        let snap = engine.prepare_snapshot(&ir, &input);
        assert_eq!(snap.skill.level, 15);
        let default_out = engine.evaluate_tree_delta(&ir, &snap, &[], &[], &mut ScratchEval::new());

        ir.patch_constants.poison_base_dps_fraction = 0.40; // double 0.20
        let doubled_out = engine.evaluate(&ir, &input, &mut ScratchEval::new());
        assert!(default_out.poison_dps > 0.0);
        assert!((doubled_out.poison_dps / default_out.poison_dps - 2.0).abs() < 1e-6);
    }
}
