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
use pob_ir::{CompiledMod, GameIr, KeywordFlags, ModFlags, StatId};

use crate::crit::{
    bifurcated_crit_chance_with_cap, pob2_bifurcated_double_crit_fraction,
    pob2_inevitable_bonus_with_penalty,
};
use crate::input::{CalcBuildInput, EnemyConfig, FlaskKind, QuestRewards};
use crate::legality::{
    ItemRequirement, KeystoneState, LegalityReport, LegalityViolation, validate_affix_counts,
    validate_attribute_requirements, validate_charms, validate_item_loadout, validate_skills,
    validate_spirit,
};
use crate::mod_db::{
    ConditionTable, DenseSnapshot, DynamicMod, EvalContext, ModApplier, ModDb, ModDbArrays,
    ModDisposition, MultiplierTable, ScratchEval, SkillTypes, lua_round, lua_round_dec, lua_trunc,
};
use crate::weapon::{
    DamageType, EquipmentSet, GearDefences, ItemSlot, WeaponSetResolution, is_local_armour_stat,
    is_local_weapon_stat, resolve_equipment_for_set,
};

const BASE_CRIT_MULTIPLIER: f64 = 100.0;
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
    /// Whether the skill deals a hit.
    pub is_hit: bool,
    /// Whether the skill always hits.
    pub cannot_be_evaded: bool,
    /// Whether the skill can cull enemies.
    pub can_cull: bool,
    /// Whether the skill displays average damage instead of DPS.
    pub show_average: bool,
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
    /// Evaluation context.
    pub ctx: EvalContext,
    /// Enemy configuration.
    pub enemy: EnemyConfig,
    /// Weapon sets.
    pub weapons: [WeaponSetResolution; 2],
    /// Gear defences.
    pub gear: GearDefences,
    /// Main skill.
    pub skill: SkillSnapshot,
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
    /// Sustained life recovery per second from active life flasks.
    pub active_life_flask_recovery_per_sec: f64,
    /// Violations that do not depend on the final stats.
    pub static_legality: LegalityReport,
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
    /// Mana regeneration per second.
    pub mana_regen: f64,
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
        let skill = resolve_skill(ir, &input.main_skill);
        let ctx = build_context(&skill, &weapon_set, set);
        let mut conditions = ConditionTable::new(ir.tag_strings.len());
        conditions.set_name(ir, "Effective", true);
        conditions.set_name(ir, "MainHandAttack", true);
        conditions.set_name(ir, "Condition:MainHandAttack", true);
        if input.enemy_config.enemy_is_unique {
            conditions.set_name(ir, "Unique", true);
            conditions.set_name(ir, "Condition:Unique", true);
            conditions.set_name(ir, "RareOrUnique", true);
            conditions.set_name(ir, "Condition:RareOrUnique", true);
        }
        for condition in &input.earned_conditions.conditions {
            conditions.set_name(ir, condition, true);
            if let Some(stripped) = condition.strip_prefix("Condition:") {
                conditions.set_name(ir, stripped, true);
            }
        }
        let mut multipliers = MultiplierTable::new(ir.tag_strings.len());
        multipliers.set_name(ir, "Level", f64::from(level as u16));
        multipliers.set_name(ir, "enemyDistance", f64::from(input.enemy_config.enemy_distance));

        let mut db = ModDb::new();
        add_base_character(&mut db, ir, input, level);
        add_quest_rewards(&mut db, input.quest_rewards);
        db.arrays
            .add_base(StatId::Armour, equipment.defences.armour);
        db.arrays
            .add_base(StatId::Evasion, equipment.defences.evasion);
        db.arrays
            .add_base(StatId::EnergyShield, equipment.defences.energy_shield);
        db.arrays.add_base(StatId::Ward, equipment.defences.ward);
        db.arrays
            .add_base(StatId::BlockChance, equipment.defences.block_chance);
        db.arrays
            .add_base(StatId::Spirit, equipment.defences.spirit);

        for compiled in &equipment.global_mods {
            db.add_mod(ir, *compiled, ctx, &mut conditions);
        }
        add_tree_nodes(ir, &mut db, input, set, ctx, &mut conditions);
        add_skill_mods(ir, &mut db, input, ctx, &mut conditions);
        add_loadout_1_0_mods(ir, &mut db, input, set, ctx, &mut conditions);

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

        let conversion = build_conversion(ir, &db.arrays);
        let gain = build_gain(ir, &db.arrays);
        let mut resolved_skill = skill;
        resolved_skill.conversion = conversion;
        resolved_skill.gain = gain;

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
        let support_mana_multiplier = lua_round_dec(support_mana_multiplier, 2);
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
        validate_skills(
            level,
            resolved_skill.req_level,
            &supports,
            &mut static_legality,
        );

        CalcSnapshot {
            dense: DenseSnapshot {
                id: next_snapshot_id(),
                arrays: db.arrays,
                dynamic: db.dynamic,
                conditional: db.conditional,
                conditions,
                multipliers,
            },
            ctx,
            enemy: input.enemy_config,
            weapons: weapon_sets,
            gear: equipment.defences,
            skill: resolved_skill,
            level,
            class_id: input.class_id,
            ascendancy_id: input.ascendancy_id,
            item_requirements,
            supports,
            support_mana_multiplier,
            patch: ir.patch_constants,
            persistent_spirit_ws1,
            persistent_spirit_ws2,
            active_life_flask_recovery_per_sec,
            static_legality,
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
        let applier = ModApplier::new(snapshot.ctx, &snapshot.dense.conditions);
        let mut delta_dynamic = [DynamicMod::default(); MAX_DELTA_DYNAMIC];
        let mut delta_dynamic_len = 0_usize;

        for compiled in added_mods {
            match applier.classify(ir, *compiled) {
                ModDisposition::Apply(modifier) => scratch.apply_compiled(modifier),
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
            if let ModDisposition::Apply(modifier) = applier.classify(ir, *compiled) {
                scratch.remove_compiled(modifier);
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

fn add_tree_nodes(
    ir: &GameIr,
    db: &mut ModDb,
    input: &CalcBuildInput,
    set: u8,
    ctx: EvalContext,
    conditions: &mut ConditionTable,
) {
    let mut nodes = input.shared_nodes.to_vec();
    if set == 2 {
        nodes.extend_from_slice(&input.weapon_set2_nodes);
    } else {
        nodes.extend_from_slice(&input.weapon_set1_nodes);
    }
    for node_id in input.disconnected_allocations.iter() {
        if !nodes.contains(&node_id) {
            nodes.push(node_id);
        }
    }
    for node_id in nodes {
        let Some(node) = ir.passive_graph.node(node_id) else {
            continue;
        };
        let start = node.mod_offset as usize;
        let end = start.saturating_add(node.mod_len as usize);
        let Some(mods) = ir.mods.get(start..end) else {
            continue;
        };
        for compiled in mods {
            db.add_mod(ir, *compiled, ctx, conditions);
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
) {
    for charm in input.charms.iter().take(crate::input::MAX_CHARMS) {
        if !charm.active {
            continue;
        }
        for compiled in &charm.mods {
            db.add_mod(ir, *compiled, ctx, conditions);
        }
    }
    for flask in &input.flasks {
        if !flask.active {
            continue;
        }
        for compiled in &flask.mods {
            db.add_mod(ir, *compiled, ctx, conditions);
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
            db.add_mod(ir, *compiled, ctx, conditions);
        }
    }
}

fn add_skill_mods(
    ir: &GameIr,
    db: &mut ModDb,
    input: &CalcBuildInput,
    ctx: EvalContext,
    conditions: &mut ConditionTable,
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
        db.add_mod(ir, *compiled, ctx, conditions);
    }
    if let Some(stat_set) = skill.stat_sets.get(input.main_skill.stat_set_idx) {
        for compiled in ir
            .mods
            .iter()
            .take(stat_set.mod_offset as usize + stat_set.mod_len as usize)
            .skip(stat_set.mod_offset as usize)
        {
            db.add_mod(ir, *compiled, ctx, conditions);
        }
        if let Some(level) = find_level(stat_set, input.main_skill.effective_level()) {
            for compiled in ir
                .mods
                .iter()
                .take(level.mod_offset as usize + level.mod_len as usize)
                .skip(level.mod_offset as usize)
            {
                db.add_mod(ir, *compiled, ctx, conditions);
            }
        }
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
            db.add_mod(ir, *compiled, ctx, conditions);
        }
        if let Some(stat_set) = support_skill.stat_sets.first() {
            for compiled in ir
                .mods
                .iter()
                .take(stat_set.mod_offset as usize + stat_set.mod_len as usize)
                .skip(stat_set.mod_offset as usize)
            {
                db.add_mod(ir, *compiled, ctx, conditions);
            }
            if let Some(level) = find_level(stat_set, support.level) {
                for compiled in ir
                    .mods
                    .iter()
                    .take(level.mod_offset as usize + level.mod_len as usize)
                    .skip(level.mod_offset as usize)
                {
                    db.add_mod(ir, *compiled, ctx, conditions);
                }
            }
        }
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

fn resolve_skill(ir: &GameIr, input: &crate::input::ActiveSkillInput) -> SkillSnapshot {
    let Some(skill) = find_skill(ir, &input.skill_id) else {
        return SkillSnapshot::default();
    };
    let stat_set = skill.stat_sets.get(input.stat_set_idx);
    let effective_level = input.effective_level();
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
    }

    let base_crit = if is_attack {
        0.0
    } else {
        f64::from(level.map_or_else(
            || stat_set.map_or(0.0, |set| set.crit_chance),
            |level| {
                if level.crit_chance > 0.0 {
                    level.crit_chance
                } else {
                    stat_set.map_or(0.0, |set| set.crit_chance)
                }
            },
        ))
    };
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

    SkillSnapshot {
        name: skill.name.clone(),
        base_crit,
        attack_speed_multiplier: stat_set
            .map_or(0.0, |set| f64::from(set.attack_speed_multiplier)),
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
        skill_types: skill.skill_types.clone(),
        keyword_flags,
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
    }
    if skill.is_spell {
        flags |= ModFlags::Spell;
        keywords |= KeywordFlags::Spell;
    }
    if skill.is_melee {
        flags |= ModFlags::Melee | ModFlags::MeleeHit;
        keywords |= KeywordFlags::Physical;
    }
    if skill.is_projectile {
        flags |= ModFlags::Projectile;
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
    }
}

fn stat_base(_ir: &GameIr, arrays: &ModDbArrays, name: &str) -> f64 {
    StatId::from_name(name).map_or(0.0, |stat| arrays.base(stat))
}

fn build_conversion(ir: &GameIr, arrays: &ModDbArrays) -> [[f64; 5]; 5] {
    let mut conversion = [[0.0_f64; 5]; 5];
    for from in DamageType::ALL {
        let from_name = from.stat_prefix();
        for to in DamageType::ALL {
            let to_name = to.stat_prefix();
            let mut names = vec![
                format!("DamageConvertTo{to_name}"),
                format!("{from_name}DamageConvertTo{to_name}"),
                format!("SkillDamageConvertTo{to_name}"),
                format!("Skill{from_name}DamageConvertTo{to_name}"),
            ];
            if from.is_elemental() {
                names.push(format!("ElementalDamageConvertTo{to_name}"));
                names.push(format!("SkillElementalDamageConvertTo{to_name}"));
            }
            if from != DamageType::Chaos {
                names.push(format!("NonChaosDamageConvertTo{to_name}"));
                names.push(format!("SkillNonChaosDamageConvertTo{to_name}"));
            }
            let total: f64 = names.iter().map(|name| stat_base(ir, arrays, name)).sum();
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

fn build_gain(ir: &GameIr, arrays: &ModDbArrays) -> [[f64; 5]; 5] {
    let mut gain = [[0.0_f64; 5]; 5];
    for from in DamageType::ALL {
        let from_name = from.stat_prefix();
        for to in DamageType::ALL {
            let to_name = to.stat_prefix();
            let mut names = vec![
                format!("DamageGainAs{to_name}"),
                format!("{from_name}DamageGainAs{to_name}"),
                format!("SkillDamageGainAs{to_name}"),
                format!("Skill{from_name}DamageGainAs{to_name}"),
            ];
            if from.is_elemental() {
                names.push(format!("ElementalDamageGainAs{to_name}"));
                names.push(format!("SkillElementalDamageGainAs{to_name}"));
            }
            if from != DamageType::Chaos {
                names.push(format!("NonChaosDamageGainAs{to_name}"));
                names.push(format!("SkillNonChaosDamageGainAs{to_name}"));
            }
            let total: f64 = names.iter().map(|name| stat_base(ir, arrays, name)).sum();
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
    scratch.dynamic_values.clear();
    let multipliers = &snapshot.dense.multipliers;

    // Pass 1: evaluate and apply dynamic modifiers while recording their values.
    for dynamic in snapshot.dense.dynamic.iter().chain(delta_dynamic.iter()) {
        if let Some(value) = dynamic.evaluate(&scratch.arrays, multipliers) {
            if scratch.dynamic_values.len() < scratch.dynamic_values.capacity() {
                scratch.dynamic_values.push(value);
            }
            scratch.apply_dynamic_tracked(dynamic.stat as usize, dynamic.mod_type, value);
        } else if scratch.dynamic_values.len() < scratch.dynamic_values.capacity() {
            scratch.dynamic_values.push(f64::NAN);
        }
    }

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
            .evaluate(&scratch.arrays, multipliers)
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

    if !changed {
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
            scratch.apply_dynamic_tracked(dynamic.stat as usize, dynamic.mod_type, value);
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
        [mana_gain_ar.max(0.0), 0.0, mana_gain_es.max(0.0), 0.0, 0.0, 0.0],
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
                result[target] += src_base * rate / 100.0;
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

fn damage_more(arrays: &ModDbArrays, damage_type: DamageType) -> f64 {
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
        product *= lua_round_dec(arrays.raw_more(*stat), 2);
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
    arrays: &ModDbArrays,
    enemy: EnemyConfig,
    damage_type: DamageType,
    hit_avg: f64,
) -> f64 {
    let effective = match damage_type {
        DamageType::Physical => {
            let armour_reduction =
                armour_reduction_f64(f64::from(enemy.enemy_armour), hit_avg.max(0.0));
            let reduction = arrays.base(StatId::EnemyPhysicalDamageReduction) + armour_reduction;
            reduction.clamp(-NEG_ARMOUR_DAMAGE_BONUS_CAP, ENEMY_PHYS_REDUCTION_CAP)
        }
        DamageType::Fire => {
            let pen =
                arrays.base(StatId::FirePenetration) + arrays.base(StatId::ElementalPenetration);
            let min_pen = arrays.base(StatId::ElementalPenetrationMinimum);
            calc_pen_resist_f64(f64::from(enemy.enemy_fire_res), min_pen, pen)
        }
        DamageType::Cold => {
            let pen =
                arrays.base(StatId::ColdPenetration) + arrays.base(StatId::ElementalPenetration);
            let min_pen = arrays.base(StatId::ElementalPenetrationMinimum);
            calc_pen_resist_f64(f64::from(enemy.enemy_cold_res), min_pen, pen)
        }
        DamageType::Lightning => {
            let pen = arrays.base(StatId::LightningPenetration)
                + arrays.base(StatId::ElementalPenetration);
            let min_pen = arrays.base(StatId::ElementalPenetrationMinimum);
            calc_pen_resist_f64(f64::from(enemy.enemy_lightning_res), min_pen, pen)
        }
        DamageType::Chaos => calc_pen_resist_f64(
            f64::from(enemy.enemy_chaos_res),
            0.0,
            arrays.base(StatId::ChaosPenetration),
        ),
    };
    (1.0 - effective / 100.0).max(0.0)
}

fn resistance(arrays: &ModDbArrays, resist: StatId, max_resist: StatId, element: bool) -> f64 {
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
    total.clamp(RESIST_FLOOR, max)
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
    let [
        armour_base,
        evasion_base,
        es_base,
        life_base,
        mana_base,
        ward_base,
    ] = apply_defence_conversions(
        arrays,
        [
            arrays.base(StatId::Armour),
            arrays.base(StatId::Evasion),
            arrays.base(StatId::EnergyShield),
            raw_life_base,
            raw_mana_base,
            arrays.base(StatId::Ward),
        ],
    );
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
    let energy_shield = arrays
        .override_value(StatId::EnergyShield)
        .unwrap_or_else(|| {
            lua_round_f64(
                es_base
                    * (1.0 + arrays.inc(StatId::EnergyShield) / 100.0)
                    * lua_round_dec(arrays.raw_more(StatId::EnergyShield), 2),
            )
            .max(0.0)
        });
    let ward = arrays.override_value(StatId::Ward).unwrap_or_else(|| {
        (ward_base
            * (1.0 + arrays.inc(StatId::Ward) / 100.0)
            * lua_round_dec(arrays.raw_more(StatId::Ward), 2))
        .max(0.0)
    });
    let spirit = lua_round_f64(
        arrays.base(StatId::Spirit)
            * (1.0 + arrays.inc(StatId::Spirit) / 100.0)
            * lua_round_dec(arrays.raw_more(StatId::Spirit), 2),
    )
    .max(1.0);
    let active_persistent_spirit = if snapshot.ctx.weapon_set == 2 {
        snapshot.persistent_spirit_ws2
    } else {
        snapshot.persistent_spirit_ws1
    };
    let reserved_spirit =
        snapshot.skill.spirit_cost + arrays.base(StatId::Reservation) + active_persistent_spirit;
    let spirit_unreserved = spirit - reserved_spirit;
    let shared_spirit_budget =
        spirit - snapshot.persistent_spirit_ws1.max(snapshot.persistent_spirit_ws2);

    let chaos_inoculation = arrays.flag(StatId::ChaosInoculation);
    let life = if chaos_inoculation { 1.0 } else { life };

    let armour = arrays.override_value(StatId::Armour).unwrap_or_else(|| {
        lua_round_f64(
            armour_base
                * (1.0 + arrays.inc(StatId::Armour) / 100.0)
                * lua_round_dec(arrays.raw_more(StatId::Armour), 2),
        )
        .max(0.0)
    });
    let evasion = arrays.override_value(StatId::Evasion).unwrap_or_else(|| {
        lua_round_f64(
            evasion_base
                * (1.0 + arrays.inc(StatId::Evasion) / 100.0)
                * lua_round_dec(arrays.raw_more(StatId::Evasion), 2),
        )
        .max(0.0)
    });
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
    let deflect = deflect_chance(deflect_rating, f64::from(enemy.enemy_accuracy));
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
    let chance_to_hit = if snapshot.skill.cannot_be_evaded {
        100.0
    } else {
        hit_chance(f64::from(enemy.enemy_evasion), accuracy_vs_enemy)
    };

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
    // then applies increased/more mana cost modifiers with per-step rounding.
    let mana_base = (snapshot.skill.mana_cost * snapshot.support_mana_multiplier).floor();
    let mana_inc = arrays.inc(StatId::ManaCost);
    let mana_more = lua_round_dec(arrays.raw_more(StatId::ManaCost), 2);
    let mut mana_cost = if mana_inc < 0.0 {
        ((1.0 + mana_inc / 100.0) * mana_base).ceil()
    } else {
        ((1.0 + mana_inc / 100.0) * mana_base).floor()
    };
    mana_cost = if mana_more < 1.0 {
        (mana_more * mana_cost).ceil()
    } else {
        (mana_more * mana_cost).floor()
    };
    let mana_cost = mana_cost.max(0.0).round();

    // Offence.
    let weapon_set = &snapshot.weapons[(snapshot.ctx.weapon_set as usize).saturating_sub(1)];
    let weapon = &weapon_set.main_hand;
    let mut base_min = [0.0_f64; 5];
    let mut base_max = [0.0_f64; 5];
    for damage_type in DamageType::ALL {
        let index = damage_type.index();
        let weapon_min = if snapshot.skill.is_attack {
            weapon.min[index]
        } else {
            0.0
        };
        let weapon_max = if snapshot.skill.is_attack {
            weapon.max[index]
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
    let mut stored_hit_avg = [0.0_f64; 5];
    let mut stored_crit_avg = [0.0_f64; 5];
    let mut total_hit_avg = 0.0_f64;
    let mut total_crit_avg = 0.0_f64;
    for damage_type in DamageType::ALL {
        let index = damage_type.index();
        if summed_min[index] == 0.0 && summed_max[index] == 0.0 {
            continue;
        }
        let inc = damage_inc(arrays, damage_type);
        let more = damage_more(arrays, damage_type);
        let hit_min = (summed_min[index] * inc * more + 0.5).floor();
        let hit_max = (summed_max[index] * inc * more + 0.5).floor();
        let non_crit_avg = (hit_min + hit_max) * 0.5;
        let crit_avg = non_crit_avg * crit.multiplier;
        stored_hit_avg[index] = non_crit_avg;
        stored_crit_avg[index] = crit_avg;
        // PoB2 evaluates the critical and non-critical passes separately because
        // enemy armour mitigation depends on the size of the hit. `Stored*Avg`
        // above deliberately keeps the pre-mitigation values for ailments.
        total_hit_avg += non_crit_avg * hit_mitigation(arrays, enemy, damage_type, non_crit_avg);
        total_crit_avg += crit_avg * hit_mitigation(arrays, enemy, damage_type, crit_avg);
    }
    let crit_fraction = crit.chance / 100.0;
    let average_hit = total_hit_avg * (1.0 - crit_fraction) + total_crit_avg * crit_fraction;
    let average_hit = if snapshot.skill.is_hit {
        average_hit
    } else {
        0.0
    };
    let average_damage = average_hit * chance_to_hit / 100.0;

    let speed = compute_speed(snapshot, arrays, weapon_set);
    let total_dps = average_damage * speed;
    let (poison_dps, bleed_dps, impale_dps) = compute_ailments(
        snapshot,
        arrays,
        &stored_hit_avg,
        &stored_crit_avg,
        crit.chance,
        chance_to_hit,
        speed,
        total_hit_avg,
    );
    let ignite_dps = 0.0_f64;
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
    let combined_dps = (displayed_dps + impale_dps) * cull_multiplier;
    let full_dps = (total_dps + total_dot + impale_dps) * cull_multiplier;

    // Maximum hits and EHP (both PoB2-exact discrete and smooth continuous).
    let pools = HitPools {
        life,
        energy_shield,
        ward,
        chaos_inoculation,
    };
    let phys_max_hit_continuous = max_hit_physical_continuous(pools, armour, arrays);
    let phys_max_hit = phys_max_hit_continuous.floor();
    let ele_pen = f64::from(enemy.enemy_ele_pen);
    let fire_max_hit_continuous =
        max_hit_elemental_continuous(pools, incoming_resistance(fire_res, ele_pen));
    let cold_max_hit_continuous =
        max_hit_elemental_continuous(pools, incoming_resistance(cold_res, ele_pen));
    let lightning_max_hit_continuous =
        max_hit_elemental_continuous(pools, incoming_resistance(lightning_res, ele_pen));
    let chaos_max_hit_continuous = max_hit_chaos_continuous(
        pools,
        incoming_resistance(chaos_res, f64::from(enemy.enemy_chaos_pen)),
    );
    let fire_max_hit = fire_max_hit_continuous.round();
    let cold_max_hit = cold_max_hit_continuous.round();
    let lightning_max_hit = lightning_max_hit_continuous.round();
    let chaos_max_hit = if pools.chaos_inoculation {
        1.0e9
    } else {
        chaos_max_hit_continuous.round()
    };
    let evade_chance =
        (100.0 - monster_hit_chance(evasion, f64::from(enemy.enemy_accuracy))).clamp(0.0, EVADE_CHANCE_CAP);
    let (total_ehp, smooth_ehp, taken_hit_total) = compute_ehp_and_smooth(
        pools,
        armour,
        fire_res,
        cold_res,
        lightning_res,
        chaos_res,
        block_chance,
        100.0,
        deflect,
        deflect_effect,
        evade_chance,
        enemy,
    );

    // Legality.
    let mut legality = snapshot.static_legality;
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
    let recovery_per_sec = compute_recovery_per_sec(
        snapshot,
        arrays,
        pools,
        total_dps,
        taken_hit_total,
        keystones.life_flasks_disabled,
    );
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
    let impale_chance_pct = arrays.base(StatId::ImpaleChance).clamp(0.0, 100.0);
    let ailment_magnitude_mult = (1.0 + arrays.inc(StatId::AilmentMagnitude) / 100.0)
        * lua_round_dec(arrays.raw_more(StatId::AilmentMagnitude), 2);
    let duration_mult = (1.0 + arrays.inc(StatId::Duration) / 100.0)
        * lua_round_dec(arrays.raw_more(StatId::Duration), 2);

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
        persistent_spirit_reserved_ws1: snapshot.persistent_spirit_ws1,
        persistent_spirit_reserved_ws2: snapshot.persistent_spirit_ws2,
        shared_spirit_budget,
        hit_chance: chance_to_hit,
        crit_chance: crit.chance,
        crit_multiplier: crit.multiplier,
        speed,
        average_damage,
        total_dps,
        combined_dps,
        full_dps,
        poison_dps,
        bleed_dps,
        impale_dps,
        ignite_dps,
        pre_mitigation_hit,
        pre_mitigation_non_crit_hit,
        poison_source_hit,
        poison_source_non_crit_hit,
        phys_non_crit_hit,
        poison_chance: poison_chance_pct,
        bleed_chance: bleed_chance_pct,
        impale_chance: impale_chance_pct,
        ailment_magnitude_mult,
        duration_mult,
        mana_cost,
        mana_regen,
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
    let base_crit = if snapshot.skill.is_attack {
        snapshot.weapons[(snapshot.ctx.weapon_set as usize).saturating_sub(1)]
            .main_hand
            .crit
    } else {
        snapshot.skill.base_crit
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
            converted_min[to_index] +=
                base_min[from_index] * skill.conversion[from_index][to_index] * factor / 100.0;
            converted_max[to_index] +=
                base_max[from_index] * skill.conversion[from_index][to_index] * factor / 100.0;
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
            gained_min[to_index] += available_min * skill.gain[from_index][to_index] / 100.0;
            gained_max[to_index] += available_max * skill.gain[from_index][to_index] / 100.0;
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

fn compute_speed(
    snapshot: &CalcSnapshot,
    arrays: &ModDbArrays,
    weapon_set: &WeaponSetResolution,
 ) -> f64 {
    let inc = arrays.inc(StatId::Speed);
    let more = combined_more(arrays, &[StatId::Speed]);
    if snapshot.skill.is_trap {
        let base_speed = 1.0 / snapshot.skill.cast_time.max(0.01);
        let trap_mod = (1.0 + arrays.inc(StatId::TrapThrowingSpeed) / 100.0)
            * lua_round_dec(arrays.raw_more(StatId::TrapThrowingSpeed), 2);
        return (base_speed * trap_mod).max(0.0);
    }
    let base_time = if snapshot.skill.is_attack {
        let asm = 1.0 + snapshot.skill.attack_speed_multiplier / 100.0;
        let attack_rate = if weapon_set.dual_wield {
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
        return 0.0;
    }
    let modifier = lua_round_dec((1.0 + inc / 100.0) * more, 2);
    if modifier <= 0.0 {
        return 0.0;
    }
    let speed = 1.0
        / (base_time / modifier
            + arrays.base(StatId::TotalAttackTime)
            + arrays.base(StatId::TotalCastTime));
    speed.max(0.0)
}

#[allow(clippy::too_many_arguments)]
fn compute_ailments(
    snapshot: &CalcSnapshot,
    arrays: &ModDbArrays,
    stored_hit_avg: &[f64; 5],
    stored_crit_avg: &[f64; 5],
    crit_chance: f64,
    hit_chance: f64,
    speed: f64,
    total_hit_avg: f64,
) -> (f64, f64, f64) {
    let crit_fraction = crit_chance / 100.0;
    let non_crit_fraction = 1.0 - crit_fraction;
    let magnitude = (1.0 + arrays.inc(StatId::AilmentMagnitude) / 100.0)
        * lua_round_dec(arrays.raw_more(StatId::AilmentMagnitude), 2);

    let poison_source = (stored_hit_avg[DamageType::Physical.index()]
        + stored_hit_avg[DamageType::Chaos.index()])
        * non_crit_fraction
        + (stored_crit_avg[DamageType::Physical.index()]
            + stored_crit_avg[DamageType::Chaos.index()])
            * crit_fraction;
    let poison_chance = poison_chance(arrays);
    let poison_dps = if poison_chance > 0.0 {
        let stacks = ailment_stacks(
            arrays,
            StatId::PoisonCanStack,
            StatId::PoisonStacks,
            hit_chance,
            poison_chance,
            speed,
            snapshot.patch.poison_base_duration_s,
        );
        let base_value = poison_source * snapshot.patch.poison_base_dps_fraction * magnitude;
        let effective = (1.0 - f64::from(snapshot.enemy.enemy_chaos_res) / 100.0).max(0.0);
        base_value * effective * stacks
    } else {
        0.0
    };

    let bleed_source = stored_hit_avg[DamageType::Physical.index()] * non_crit_fraction
        + stored_crit_avg[DamageType::Physical.index()] * crit_fraction;
    let bleed_chance = arrays.base(StatId::BleedChance).clamp(0.0, 100.0);
    let bleed_dps = if bleed_chance > 0.0 {
        let stacks = ailment_stacks(
            arrays,
            StatId::BleedChance,
            StatId::BleedChance,
            hit_chance,
            bleed_chance,
            speed,
            snapshot.patch.bleed_base_duration_s,
        )
        .min(1.0);
        let phys_reduction =
            armour_reduction_f(f64::from(snapshot.enemy.enemy_armour), total_hit_avg.max(1.0))
                / 100.0;
        let base_value = bleed_source * snapshot.patch.bleed_base_dps_fraction * magnitude;
        base_value * (1.0 - phys_reduction).max(0.0) * stacks
    } else {
        0.0
    };

    let impale_chance = arrays.base(StatId::ImpaleChance).clamp(0.0, 100.0);
    let impale_dps = if impale_chance > 0.0 {
        let stored = snapshot.patch.impale_stored_fraction
            * (1.0 + arrays.inc(StatId::ImpaleEffect) / 100.0)
            * lua_round_dec(arrays.raw_more(StatId::ImpaleEffect), 2);
        let stacks = f64::from(snapshot.patch.impale_max_stacks);
        let physical_stored = stored_hit_avg[DamageType::Physical.index()];
        let impale_resist = armour_reduction_f(
            f64::from(snapshot.enemy.enemy_armour),
            physical_stored * stored * stacks,
        ) / 100.0;
        physical_stored
            * stored
            * stacks
            * (1.0 - impale_resist).max(0.0)
            * (impale_chance / 100.0)
            * (hit_chance / 100.0)
            * speed
    } else {
        0.0
    };

    (poison_dps, bleed_dps, impale_dps)
}

fn poison_chance(arrays: &ModDbArrays) -> f64 {
    let base = arrays.base(StatId::PoisonChance) + arrays.base(StatId::AilmentChance);
    let inc = arrays.inc(StatId::PoisonChance) + arrays.inc(StatId::AilmentChance);
    let more = combined_more(arrays, &[StatId::PoisonChance, StatId::AilmentChance]);
    (base * (1.0 + inc / 100.0) * more).clamp(0.0, 100.0)
}

fn ailment_stacks(
    arrays: &ModDbArrays,
    can_stack: StatId,
    stacks_stat: StatId,
    hit_chance: f64,
    ailment_chance: f64,
    speed: f64,
    duration_base: f64,
) -> f64 {
    let duration_mod = (1.0 + arrays.inc(StatId::Duration) / 100.0)
        * lua_round_dec(arrays.raw_more(StatId::Duration), 2);
    let duration = (duration_base * duration_mod).max(0.0);
    let stacks = (hit_chance / 100.0) * (ailment_chance / 100.0) * duration * speed;
    if arrays.flag(can_stack) {
        let max = arrays.override_value(stacks_stat).unwrap_or_else(|| {
            (1.0 + arrays.base(stacks_stat)) * lua_round_dec(arrays.raw_more(stacks_stat), 2)
        });
        stacks.min(max.max(0.0))
    } else {
        stacks.min(1.0)
    }
}

#[derive(Debug, Clone, Copy)]
struct HitPools {
    life: f64,
    energy_shield: f64,
    ward: f64,
    chaos_inoculation: bool,
}

fn hit_pool(pools: HitPools) -> f64 {
    pools.life + pools.energy_shield + pools.ward
}

fn max_hit_physical_continuous(pools: HitPools, armour: f64, arrays: &ModDbArrays) -> f64 {
    let total_pool = hit_pool(pools);
    if total_pool <= 0.0 {
        return 0.0;
    }
    let flat_reduction = (arrays.base(StatId::PhysicalDamageReduction) / 100.0).clamp(0.0, 1.0);
    let one_minus_flat = 1.0 - flat_reduction;
    let hp = total_pool;
    let ratio = ARMOUR_RATIO;
    let a = ratio * one_minus_flat;
    let b = armour * one_minus_flat - armour - hp * ratio;
    let c = -hp * armour;
    if a.abs() > f64::EPSILON {
        (((b * b - 4.0 * a * c).max(0.0)).sqrt() - b) / (2.0 * a)
    } else {
        hp / one_minus_flat.max(0.01)
    }
}

#[cfg(test)]
fn max_hit_physical(pools: HitPools, armour: f64, arrays: &ModDbArrays) -> f64 {
    max_hit_physical_continuous(pools, armour, arrays).floor()
}

fn max_hit_elemental_continuous(pools: HitPools, resist: f64) -> f64 {
    let total_pool = hit_pool(pools);
    let multiplier = (1.0 - resist / 100.0).max(0.0);
    if multiplier <= 0.0 {
        return f64::INFINITY;
    }
    total_pool / multiplier
}

#[cfg(test)]
fn max_hit_elemental(pools: HitPools, resist: f64) -> f64 {
    max_hit_elemental_continuous(pools, resist).round()
}

fn max_hit_chaos_continuous(pools: HitPools, resist: f64) -> f64 {
    if pools.chaos_inoculation {
        return 1.0e9;
    }
    let total_pool = pools.life + pools.energy_shield / 2.0 + pools.ward;
    let multiplier = (1.0 - resist / 100.0).max(0.0);
    if multiplier <= 0.0 {
        return f64::INFINITY;
    }
    total_pool / multiplier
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
    armour: f64,
    fire_res: f64,
    cold_res: f64,
    lightning_res: f64,
    chaos_res: f64,
    block_chance: f64,
    block_effect: f64,
    deflect_chance: f64,
    deflect_effect: f64,
    evade_chance: f64,
    enemy: EnemyConfig,
) -> (f64, f64, f64) {
    let enemy_crit_chance =
        (f64::from(enemy.enemy_crit_chance) * (1.0 - evade_chance / 100.0)).clamp(0.0, 100.0);
    let enemy_crit_effect =
        1.0 + enemy_crit_chance / 100.0 * f64::from(enemy.enemy_crit_dmg) / 100.0;
    // PoB2's `TakenHit` applies the rounded armour reduction to the critical
    // adjusted enemy hit, then resistance. Negative resistances ignore enemy
    // penetration.
    let phys_damage = f64::from(enemy.enemy_phys_dmg) * enemy_crit_effect;
    let phys_reduction_raw = armour_reduction_f(armour, phys_damage);
    let phys_reduction = phys_reduction_raw.round();
    let ele_pen = f64::from(enemy.enemy_ele_pen);
    let ele_lightning = f64::from(enemy.enemy_ele_dmg)
        * enemy_crit_effect
        * (1.0 - incoming_resistance(lightning_res, ele_pen) / 100.0).max(0.0);
    let ele_cold = f64::from(enemy.enemy_ele_dmg)
        * enemy_crit_effect
        * (1.0 - incoming_resistance(cold_res, ele_pen) / 100.0).max(0.0);
    let ele_fire = f64::from(enemy.enemy_ele_dmg)
        * enemy_crit_effect
        * (1.0 - incoming_resistance(fire_res, ele_pen) / 100.0).max(0.0);
    let chaos_taken = if pools.chaos_inoculation {
        0.0
    } else {
        f64::from(enemy.enemy_chaos_dmg)
            * enemy_crit_effect
            * (1.0 - incoming_resistance(chaos_res, f64::from(enemy.enemy_chaos_pen)) / 100.0)
                .max(0.0)
    };
    let taken = [
        phys_damage * (1.0 - phys_reduction / 100.0).max(0.0),
        ele_lightning,
        ele_cold,
        ele_fire,
        chaos_taken,
    ];
    let taken_smooth = [
        phys_damage * (1.0 - phys_reduction_raw / 100.0).max(0.0),
        ele_lightning,
        ele_cold,
        ele_fire,
        chaos_taken,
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
        let hits = mitigated_hits_to_die(pools, damage);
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
) -> f64 {
    let life_regen = if arrays.flag(StatId::NoLifeRegen)
        || arrays.flag(StatId::CannotRecoverLifeOutsideLeech)
    {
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
    let recoup_per_sec = taken_hit_total * (life_recoup_pct + es_recoup_pct) / 8.0;

    let flask_life_recovery = if life_flasks_disabled {
        0.0
    } else {
        snapshot.active_life_flask_recovery_per_sec
    };

    life_regen + es_regen + ward_regen + life_leech + es_leech + recoup_per_sec + flask_life_recovery
}

/// Simulate PoB2's `reducePoolsByDamage` / `numberOfHitsToDie` for the simple
/// case with life, energy shield and runic ward (no aegis, guard, MoM or regen).
fn mitigated_hits_to_die(pools: HitPools, damage: [f64; 5]) -> f64 {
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
            reduce_pools(life, energy_shield, ward, damage);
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
) -> (f64, f64, f64, f64) {
    let mut life = life;
    let mut energy_shield = energy_shield;
    let mut ward = ward;
    let mut overkill = 0.0;
    // PoB2 drains energy shield in reverse damage-type order so chaos damage
    // (which costs double ES) is applied first.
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
        if energy_shield > 0.0 {
            let taken = remainder.min(energy_shield / es_multiplier);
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
            },
            skills: Vec::new(),
            bases: Vec::new(),
            uniques: Vec::new(),
            affixes: Vec::new(),
            runes: Vec::new(),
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
        let (norm, total) = super::normalize_defence_conversion_row([80.0, 0.0, 80.0, 0.0, 0.0, 0.0]);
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
        assert!(illegal
            .legality
            .iter()
            .any(|v| matches!(v, LegalityViolation::TooManyCharms { count: 7, max: 6 })));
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
            is_support: false,
            support_tier: 0,
            is_lineage: false,
            tags: vec!["attack".to_string(), "melee".to_string()],
            skill_types: Vec::new(),
            weapon_types: Vec::new(),
            mod_offset: 0,
            mod_len: 0,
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
                }],
            }],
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
