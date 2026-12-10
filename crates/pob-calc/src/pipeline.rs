//! Deterministic PoE 2 calculation pipeline.
//!
//! The pass order mirrors PoB2:
//! 1. local weapon/armour resolution,
//! 2. attributes and legality,
//! 3. defences,
//! 4. dynamic per-stat modifiers,
//! 5. offence,
//! 6. ailments and secondary damage.

use pob_ir::schema::{SkillIr, SkillLevelIr, StatSetIr};
use pob_ir::{CompiledMod, GameIr, KeywordFlags, ModFlags, StatId};

use crate::crit::{
    bifurcated_crit_chance, pob2_bifurcated_double_crit_fraction, pob2_inevitable_bonus,
};
use crate::input::{CalcBuildInput, EnemyConfig, QuestRewards};
use crate::legality::{
    ItemRequirement, KeystoneState, LegalityReport, LegalityViolation, validate_affix_counts,
    validate_attribute_requirements, validate_skills, validate_spirit,
};
use crate::mod_db::{
    ConditionTable, DenseSnapshot, DynamicMod, EvalContext, ModApplier, ModDb, ModDbArrays,
    ModDisposition, MultiplierTable, ScratchEval, SkillTypes, lua_round, lua_round_dec, lua_trunc,
};
use crate::weapon::{
    DamageType, EquipmentSet, GearDefences, ItemSlot, WeaponSetResolution, is_local_armour_stat,
    is_local_weapon_stat, resolve_equipment_for_set,
};

const BASE_CRIT_MULTIPLIER: f32 = 100.0;
const BASE_EVASION: f32 = 7.0;
const ACCURACY_PER_DEX: f32 = 6.0;
const LIFE_PER_LEVEL: f32 = 12.0;
const LIFE_LEVEL_OFFSET: f32 = 16.0;
const MANA_PER_LEVEL: f32 = 4.0;
const MANA_LEVEL_OFFSET: f32 = 30.0;
const ACCURACY_PER_LEVEL: f32 = 6.0;
const RESIST_PENALTY: f32 = -60.0;
const ARMOUR_RATIO: f32 = 10.0;
const MAX_RESIST: f32 = 90.0;
const RESIST_FLOOR: f32 = -200.0;
const BLOCK_CAP: f32 = 90.0;
const DEFLECT_CHANCE_CAP: f64 = 95.0;
const DEFLECT_EFFECT_BASE: f32 = 40.0;
const EVADE_CHANCE_CAP: f64 = 95.0;
const POISON_PERCENT_BASE: f32 = 0.20;
const BLEED_PERCENT_BASE: f32 = 0.15;
const POISON_DURATION_BASE: f32 = 2.0;
const BLEED_DURATION_BASE: f32 = 5.0;
const IMPALE_STORED_BASE: f32 = 0.10;
const MAX_DELTA_DYNAMIC: usize = 32;
/// PoB2 `data.misc.EnemyPhysicalDamageReductionCap` (monster constant).
const ENEMY_PHYS_REDUCTION_CAP: f32 = 75.0;
/// PoB2 `data.misc.NegArmourDmgBonusCap`.
const NEG_ARMOUR_DAMAGE_BONUS_CAP: f32 = 100.0;

/// A resolved main skill.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SkillSnapshot {
    /// Display name.
    pub name: String,
    /// Base critical strike chance for spells (attacks use the weapon).
    pub base_crit: f64,
    /// Attack speed multiplier in percent.
    pub attack_speed_multiplier: f32,
    /// Damage multiplier (`baseMultiplier`) as a ratio.
    pub damage_multiplier: f64,
    /// Cast time for spells.
    pub cast_time: f32,
    /// Mana cost.
    pub mana_cost: f32,
    /// Spirit reservation.
    pub spirit_cost: f32,
    /// Gem level used.
    pub level: u16,
    /// Required character level.
    pub req_level: u16,
    /// Flat added minimum damage per type.
    pub base_min: [f32; 5],
    /// Flat added maximum damage per type.
    pub base_max: [f32; 5],
    /// Conversion percentages `[from][to]`.
    pub conversion: [[f32; 5]; 5],
    /// Gain-as-extra percentages `[from][to]`.
    pub gain: [[f32; 5]; 5],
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
    pub support_mana_multiplier: f32,
    /// Violations that do not depend on the final stats.
    pub static_legality: LegalityReport,
}

/// Final calculator output.
///
/// Field names match `pob_oracle::OracleOutput`; `legality` and `keystones`
/// carry the Phase 2A build-validation data.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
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
        multipliers.set_name(ir, "Level", f32::from(level as u16));
        multipliers.set_name(ir, "enemyDistance", input.enemy_config.enemy_distance);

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
        let mut support_mana_multiplier = 1.0_f32;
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
                support_mana_multiplier *= 1.0 + level.mana_multiplier / 100.0;
            }
        }
        let support_mana_multiplier = lua_round_dec(support_mana_multiplier, 2);
        let mut static_legality = LegalityReport::new();
        validate_affix_counts(&input.items, &mut static_legality);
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

        for dynamic in &snapshot.dense.dynamic {
            apply_dynamic(scratch, dynamic, &snapshot.dense.multipliers);
        }
        for dynamic in delta_dynamic.iter().take(delta_dynamic_len) {
            apply_dynamic(scratch, dynamic, &snapshot.dense.multipliers);
        }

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
    db.arrays.add_base(StatId::Str, f32::from(base_str));
    db.arrays.add_base(StatId::Dex, f32::from(base_dex));
    db.arrays.add_base(StatId::Int, f32::from(base_int));

    let level_f = level as f32;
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
        if let Some(level) = find_level(stat_set, input.main_skill.level) {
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
    let level = stat_set.and_then(|set| find_level(set, input.level));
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

    let mut base_min = [0.0_f32; 5];
    let mut base_max = [0.0_f32; 5];
    if let Some(level) = level {
        base_min[DamageType::Physical.index()] = level.flat_phys_min;
        base_max[DamageType::Physical.index()] = level.flat_phys_max;
        base_min[DamageType::Lightning.index()] = level.flat_lightning_min;
        base_max[DamageType::Lightning.index()] = level.flat_lightning_max;
        base_min[DamageType::Cold.index()] = level.flat_cold_min;
        base_max[DamageType::Cold.index()] = level.flat_cold_max;
        base_min[DamageType::Fire.index()] = level.flat_fire_min;
        base_max[DamageType::Fire.index()] = level.flat_fire_max;
        base_min[DamageType::Chaos.index()] = level.flat_chaos_min;
        base_max[DamageType::Chaos.index()] = level.flat_chaos_max;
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
    let cast_time = stat_set.map_or(1.0, |set| set.cast_time.max(0.0));
    let mana_cost = level.map_or_else(
        || stat_set.map_or(0.0, |set| set.mana_cost),
        |level| {
            if level.mana_cost > 0.0 {
                level.mana_cost
            } else {
                stat_set.map_or(0.0, |set| set.mana_cost)
            }
        },
    );
    let spirit_cost = stat_set.map_or(0.0, |set| set.spirit_cost);
    let req_level = level.map_or(0, |level| level.req_level);

    SkillSnapshot {
        name: skill.name.clone(),
        base_crit,
        attack_speed_multiplier: stat_set.map_or(0.0, |set| set.attack_speed_multiplier),
        damage_multiplier,
        cast_time,
        mana_cost,
        spirit_cost,
        level: input.level,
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

fn stat_base(_ir: &GameIr, arrays: &ModDbArrays, name: &str) -> f32 {
    StatId::from_name(name).map_or(0.0, |stat| arrays.base(stat))
}

fn build_conversion(ir: &GameIr, arrays: &ModDbArrays) -> [[f32; 5]; 5] {
    let mut conversion = [[0.0_f32; 5]; 5];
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
            let total: f32 = names.iter().map(|name| stat_base(ir, arrays, name)).sum();
            conversion[from.index()][to.index()] = total.max(0.0);
        }
        let total: f32 = conversion[from.index()].iter().sum();
        if total > 100.0 {
            let factor = 100.0 / total;
            for value in &mut conversion[from.index()] {
                *value *= factor;
            }
        }
    }
    conversion
}

fn build_gain(ir: &GameIr, arrays: &ModDbArrays) -> [[f32; 5]; 5] {
    let mut gain = [[0.0_f32; 5]; 5];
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
            let total: f32 = names.iter().map(|name| stat_base(ir, arrays, name)).sum();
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

fn apply_dynamic(scratch: &mut ScratchEval, dynamic: &DynamicMod, multipliers: &MultiplierTable) {
    let Some(value) = dynamic.evaluate(&scratch.arrays, multipliers) else {
        return;
    };
    let index = dynamic.stat as usize;
    scratch.apply_index(index, dynamic.mod_type, value);
}

fn combined_more(arrays: &ModDbArrays, stats: &[StatId]) -> f32 {
    let mut product = 1.0_f32;
    for stat in stats {
        product *= arrays.raw_more(*stat);
    }
    lua_round_dec(product, 2)
}

fn damage_inc(arrays: &ModDbArrays, damage_type: DamageType) -> f64 {
    let mut inc = f64::from(arrays.inc(StatId::Damage));
    inc += f64::from(match damage_type {
        DamageType::Physical => arrays.inc(StatId::PhysicalDamage),
        DamageType::Lightning => arrays.inc(StatId::LightningDamage),
        DamageType::Cold => arrays.inc(StatId::ColdDamage),
        DamageType::Fire => arrays.inc(StatId::FireDamage),
        DamageType::Chaos => arrays.inc(StatId::ChaosDamage),
    });
    if damage_type.is_elemental() {
        inc += f64::from(arrays.inc(StatId::ElementalDamage));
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
fn added_damage_multiplier(_arrays: &ModDbArrays, _damage_type: DamageType) -> f32 {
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
        product *= f64::from(lua_round_dec(arrays.raw_more(*stat), 2));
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

fn armour_reduction_f(armour: f32, raw: f32) -> f32 {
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
        -((-armour / (-armour + raw * f64::from(ARMOUR_RATIO))) * 100.0)
    } else {
        (armour / (armour + raw * f64::from(ARMOUR_RATIO))) * 100.0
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
            let reduction =
                f64::from(arrays.base(StatId::EnemyPhysicalDamageReduction)) + armour_reduction;
            reduction.clamp(
                -f64::from(NEG_ARMOUR_DAMAGE_BONUS_CAP),
                f64::from(ENEMY_PHYS_REDUCTION_CAP),
            )
        }
        DamageType::Fire => {
            let pen = f64::from(
                arrays.base(StatId::FirePenetration) + arrays.base(StatId::ElementalPenetration),
            );
            let min_pen = f64::from(arrays.base(StatId::ElementalPenetrationMinimum));
            calc_pen_resist_f64(f64::from(enemy.enemy_fire_res), min_pen, pen)
        }
        DamageType::Cold => {
            let pen = f64::from(
                arrays.base(StatId::ColdPenetration) + arrays.base(StatId::ElementalPenetration),
            );
            let min_pen = f64::from(arrays.base(StatId::ElementalPenetrationMinimum));
            calc_pen_resist_f64(f64::from(enemy.enemy_cold_res), min_pen, pen)
        }
        DamageType::Lightning => {
            let pen = f64::from(
                arrays.base(StatId::LightningPenetration)
                    + arrays.base(StatId::ElementalPenetration),
            );
            let min_pen = f64::from(arrays.base(StatId::ElementalPenetrationMinimum));
            calc_pen_resist_f64(f64::from(enemy.enemy_lightning_res), min_pen, pen)
        }
        DamageType::Chaos => calc_pen_resist_f64(
            f64::from(enemy.enemy_chaos_res),
            0.0,
            f64::from(arrays.base(StatId::ChaosPenetration)),
        ),
    };
    (1.0 - effective / 100.0).max(0.0)
}

fn resistance(arrays: &ModDbArrays, resist: StatId, max_resist: StatId, element: bool) -> f32 {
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

/// Evaluate a stat total in doubles, matching PoB2's Lua arithmetic.
fn total_f64(arrays: &ModDbArrays, stat: StatId) -> f64 {
    if let Some(value) = arrays.override_value(stat) {
        return f64::from(value);
    }
    f64::from(arrays.base(stat))
        * (1.0 + f64::from(arrays.inc(stat)) / 100.0)
        * f64::from(lua_round_dec(arrays.raw_more(stat), 2))
}

fn evaluate_all(snapshot: &CalcSnapshot, scratch: &ScratchEval) -> CalcOutput {
    let arrays = &scratch.arrays;
    let enemy = snapshot.enemy;

    // Attributes (PoB2 calculates them twice because of circular conditions;
    // the dense totals here do not depend on one another).
    let strength = lua_round(arrays.total(StatId::Str)).max(0.0);
    let dexterity = lua_round(arrays.total(StatId::Dex)).max(0.0);
    let intelligence = lua_round(arrays.total(StatId::Int)).max(0.0);

    // Pools.
    let life_base = arrays.base(StatId::Life)
        + if arrays.flag(StatId::NoStrBonusToLife) {
            0.0
        } else if arrays.flag(StatId::HalvesLifeFromStrength) {
            strength
        } else {
            strength * 2.0
        };
    let life = lua_round_f64(
        f64::from(life_base)
            * (1.0 + f64::from(arrays.inc(StatId::Life)) / 100.0)
            * f64::from(lua_round_dec(arrays.raw_more(StatId::Life), 2)),
    )
    .max(1.0) as f32;
    let mana_base = arrays.base(StatId::Mana)
        + if arrays.flag(StatId::NoIntBonusToMana) {
            0.0
        } else {
            intelligence * 2.0
        };
    let mana = lua_round_f64(
        f64::from(mana_base)
            * (1.0 + f64::from(arrays.inc(StatId::Mana)) / 100.0)
            * f64::from(lua_round_dec(arrays.raw_more(StatId::Mana), 2)),
    )
    .max(1.0) as f32;
    let energy_shield = arrays
        .override_value(StatId::EnergyShield)
        .unwrap_or_else(|| {
            lua_round_f64(
                f64::from(arrays.base(StatId::EnergyShield))
                    * (1.0 + f64::from(arrays.inc(StatId::EnergyShield)) / 100.0)
                    * f64::from(lua_round_dec(arrays.raw_more(StatId::EnergyShield), 2)),
            )
            .max(0.0) as f32
        });
    let spirit = lua_round_f64(
        f64::from(arrays.base(StatId::Spirit))
            * (1.0 + f64::from(arrays.inc(StatId::Spirit)) / 100.0)
            * f64::from(lua_round_dec(arrays.raw_more(StatId::Spirit), 2)),
    )
    .max(1.0) as f32;
    let reserved_spirit = snapshot.skill.spirit_cost + arrays.base(StatId::Reservation);
    let spirit_unreserved = spirit - reserved_spirit;

    let chaos_inoculation = arrays.flag(StatId::ChaosInoculation);
    let life = if chaos_inoculation { 1.0 } else { life };

    let armour = lua_round_f64(total_f64(arrays, StatId::Armour)).max(0.0) as f32;
    let evasion = lua_round_f64(total_f64(arrays, StatId::Evasion)).max(0.0) as f32;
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
        f64::from(
            arrays.base(StatId::DeflectionRating)
                + (evasion * arrays.base(StatId::EvasionGainAsDeflection) / 100.0
                    + armour * arrays.base(StatId::ArmourGainAsDeflection) / 100.0)
                    * modifier,
        )
    };
    let deflect = deflect_chance(deflect_rating, f64::from(enemy.enemy_accuracy));
    let deflect_effect =
        (DEFLECT_EFFECT_BASE + arrays.base(StatId::DeflectEffect)).clamp(0.0, 100.0);

    let fire_res = f64::from(resistance(
        arrays,
        StatId::FireResist,
        StatId::FireResistMax,
        true,
    ));
    let cold_res = f64::from(resistance(
        arrays,
        StatId::ColdResist,
        StatId::ColdResistMax,
        true,
    ));
    let lightning_res = f64::from(resistance(
        arrays,
        StatId::LightningResist,
        StatId::LightningResistMax,
        true,
    ));
    let chaos_res = f64::from(resistance(
        arrays,
        StatId::ChaosResist,
        StatId::ChaosResistMax,
        false,
    ));

    // Accuracy and hit chance.
    let accuracy_base = arrays.base(StatId::Accuracy) + dexterity * ACCURACY_PER_DEX;
    let accuracy = (accuracy_base
        * (1.0 + arrays.inc(StatId::Accuracy) / 100.0)
        * lua_round_dec(arrays.raw_more(StatId::Accuracy), 2))
    .floor()
    .max(0.0);
    let distance = enemy.enemy_distance / 10.0;
    let distance_capped = (distance * 10.0).clamp(20.0, 90.0);
    let accuracy_penalty_mod = (1.0 + arrays.inc(StatId::AccuracyPenalty) / 100.0)
        * lua_round_dec(arrays.raw_more(StatId::AccuracyPenalty), 2);
    let max_penalty = (90.0 * accuracy_penalty_mod).floor();
    let accuracy_penalty = 1.0 - ((distance_capped - 20.0) / (90.0 - 20.0)) * max_penalty / 100.0;
    let accuracy_vs_enemy = (accuracy * accuracy_penalty).floor().max(0.0);
    let chance_to_hit = if snapshot.skill.cannot_be_evaded {
        100.0
    } else {
        hit_chance(f64::from(enemy.enemy_evasion), f64::from(accuracy_vs_enemy))
    };

    // Critical strikes.
    let crit = compute_crit(snapshot, arrays, chance_to_hit);

    // Mana regeneration.
    let mana_regen = lua_round_dec_f64(
        (f64::from(mana) * 0.04 + f64::from(arrays.base(StatId::ManaRegen)))
            * (1.0 + f64::from(arrays.inc(StatId::ManaRegen)) / 100.0)
            * f64::from(lua_round_dec(arrays.raw_more(StatId::ManaRegen), 2)),
        1,
    ) as f32;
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
            f64::from(weapon.min[index])
        } else {
            0.0
        };
        let weapon_max = if snapshot.skill.is_attack {
            f64::from(weapon.max[index])
        } else {
            0.0
        };
        let added_mult = f64::from(added_damage_multiplier(arrays, damage_type));
        let added_min =
            f64::from(arrays.base(damage_min_stat(damage_type)) + snapshot.skill.base_min[index]);
        let added_max =
            f64::from(arrays.base(damage_max_stat(damage_type)) + snapshot.skill.base_max[index]);
        let multiplier = snapshot.skill.damage_multiplier;
        base_min[index] = (weapon_min + added_min * added_mult) * multiplier;
        base_max[index] = (weapon_max + added_max * added_mult) * multiplier;
    }

    let (summed_min, summed_max) = apply_conversion(&base_min, &base_max, &snapshot.skill);
    let mut stored_hit_avg = [0.0_f32; 5];
    let mut stored_crit_avg = [0.0_f32; 5];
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
        let crit_avg = non_crit_avg * f64::from(crit.multiplier);
        stored_hit_avg[index] = non_crit_avg as f32;
        stored_crit_avg[index] = crit_avg as f32;
        // PoB2 evaluates the critical and non-critical passes separately because
        // enemy armour mitigation depends on the size of the hit. `Stored*Avg`
        // above deliberately keeps the pre-mitigation values for ailments.
        total_hit_avg += non_crit_avg * hit_mitigation(arrays, enemy, damage_type, non_crit_avg);
        total_crit_avg += crit_avg * hit_mitigation(arrays, enemy, damage_type, crit_avg);
    }
    let crit_fraction = f64::from(crit.chance) / 100.0;
    let average_hit = total_hit_avg * (1.0 - crit_fraction) + total_crit_avg * crit_fraction;
    let average_hit = if snapshot.skill.is_hit {
        average_hit
    } else {
        0.0
    };
    let average_damage = (average_hit * chance_to_hit / 100.0) as f32;

    let speed = compute_speed(snapshot, arrays, weapon_set);
    let total_dps = average_damage * speed;
    let (poison_dps, bleed_dps, impale_dps) = compute_ailments(
        snapshot,
        arrays,
        &stored_hit_avg,
        &stored_crit_avg,
        crit.chance,
        chance_to_hit as f32,
        speed,
        total_hit_avg as f32,
    );
    let ignite_dps = 0.0_f32;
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

    // Maximum hits and EHP.
    let pools = HitPools {
        life: f64::from(life),
        energy_shield: f64::from(energy_shield),
        ward: f64::from(arrays.total(StatId::Ward).max(0.0)),
        chaos_inoculation,
    };
    let phys_max_hit = max_hit_physical(pools, f64::from(armour), arrays);
    let ele_pen = f64::from(enemy.enemy_ele_pen);
    let fire_max_hit = max_hit_elemental(pools, incoming_resistance(fire_res, ele_pen));
    let cold_max_hit = max_hit_elemental(pools, incoming_resistance(cold_res, ele_pen));
    let lightning_max_hit = max_hit_elemental(pools, incoming_resistance(lightning_res, ele_pen));
    let chaos_max_hit = max_hit_chaos(
        pools,
        incoming_resistance(chaos_res, f64::from(enemy.enemy_chaos_pen)),
    );
    let evade_chance = (100.0
        - monster_hit_chance(f64::from(evasion), f64::from(enemy.enemy_accuracy)))
    .clamp(0.0, EVADE_CHANCE_CAP);
    let total_ehp = compute_ehp(
        pools,
        f64::from(armour),
        fire_res,
        cold_res,
        lightning_res,
        chaos_res,
        block_chance as f64,
        100.0,
        deflect,
        f64::from(deflect_effect),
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
    validate_spirit(spirit_unreserved, &mut legality);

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
    CalcOutput {
        life: f64::from(life),
        mana: f64::from(mana),
        energy_shield: f64::from(energy_shield),
        spirit: f64::from(spirit),
        spirit_unreserved: f64::from(spirit_unreserved),
        str: f64::from(strength),
        dex: f64::from(dexterity),
        int: f64::from(intelligence),
        armour: f64::from(armour),
        evasion: f64::from(evasion),
        block_chance: f64::from(block_chance),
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
        hit_chance: chance_to_hit,
        crit_chance: crit.chance as f64,
        crit_multiplier: crit.multiplier as f64,
        speed: speed as f64,
        average_damage: average_damage as f64,
        total_dps: total_dps as f64,
        combined_dps: combined_dps as f64,
        full_dps: full_dps as f64,
        poison_dps: poison_dps as f64,
        bleed_dps: bleed_dps as f64,
        impale_dps: impale_dps as f64,
        ignite_dps: f64::from(ignite_dps),
        mana_cost: f64::from(mana_cost),
        mana_regen: f64::from(mana_regen),
        legality,
        keystones,
    }
}

struct CritResult {
    chance: f32,
    multiplier: f32,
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
        let base = base_crit + f64::from(arrays.base(StatId::CritChance));
        let inc = f64::from(arrays.inc(StatId::CritChance));
        let more = f64::from(combined_more(arrays, &[StatId::CritChance]));
        lua_round_dec_f64(base * (1.0 + inc / 100.0) * more, 2) as f32
    };
    let cap = arrays
        .override_value(StatId::CritChanceCap)
        .unwrap_or_else(|| {
            let value = arrays.base(StatId::CritChanceCap);
            if value > 0.0 { value } else { 100.0 }
        });
    let mut chance = raw.min(cap).max(0.0);
    chance *= (hit_chance as f32) / 100.0;

    let pre_bifurcate = chance;
    if arrays.flag(StatId::BifurcateCrit) {
        chance = (bifurcated_crit_chance(f64::from(chance) / 100.0) * 100.0) as f32;
    }

    let mut extra = if let Some(override_value) = arrays.override_value(StatId::CritMultiplier) {
        f64::from(override_value) / 100.0
    } else {
        let mut extra = f64::from(arrays.base(StatId::CritMultiplier)) / 100.0;
        extra *= 1.0 + f64::from(arrays.inc(StatId::CritMultiplier)) / 100.0;
        extra *= f64::from(combined_more(arrays, &[StatId::CritMultiplier]));
        extra
    };

    let inevitable = arrays.flag(StatId::InevitableCriticalHits) && chance > 0.0;
    if inevitable {
        let bonus = pob2_inevitable_bonus(f64::from(chance) / 100.0);
        let less_crit_bonus = lua_round_f64((1.0 - bonus) * -100.0);
        extra *= 1.0 + less_crit_bonus / 100.0;
        chance = 100.0;
    } else if arrays.flag(StatId::BifurcateCrit) {
        let double_fraction =
            pob2_bifurcated_double_crit_fraction(f64::from(pre_bifurcate) / 100.0);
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
        multiplier: (1.0 + extra.max(0.0)) as f32,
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
        let mut total: f64 = skill.conversion[from_index]
            .iter()
            .map(|value| f64::from(*value))
            .sum();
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
                base_min[from_index] * f64::from(skill.conversion[from_index][to_index]) * factor
                    / 100.0;
            converted_max[to_index] +=
                base_max[from_index] * f64::from(skill.conversion[from_index][to_index]) * factor
                    / 100.0;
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
            gained_min[to_index] +=
                available_min * f64::from(skill.gain[from_index][to_index]) / 100.0;
            gained_max[to_index] +=
                available_max * f64::from(skill.gain[from_index][to_index]) / 100.0;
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
) -> f32 {
    let inc = arrays.inc(StatId::Speed);
    let more = combined_more(arrays, &[StatId::Speed]);
    if snapshot.skill.is_trap {
        let base_speed = 1.0 / snapshot.skill.cast_time.max(0.01);
        let trap_mod = (1.0 + arrays.inc(StatId::TrapThrowingSpeed) / 100.0)
            * lua_round_dec(arrays.raw_more(StatId::TrapThrowingSpeed), 2);
        return (base_speed * trap_mod).max(0.0);
    }
    let base_time = if snapshot.skill.is_attack {
        let asm = 1.0 + f64::from(snapshot.skill.attack_speed_multiplier) / 100.0;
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
        (1.0 / attack_rate + f64::from(arrays.base(StatId::Speed))) as f32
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
    stored_hit_avg: &[f32; 5],
    stored_crit_avg: &[f32; 5],
    crit_chance: f32,
    hit_chance: f32,
    speed: f32,
    total_hit_avg: f32,
) -> (f32, f32, f32) {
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
            POISON_DURATION_BASE,
        );
        let base_value = poison_source * POISON_PERCENT_BASE * magnitude;
        let effective = (1.0 - snapshot.enemy.enemy_chaos_res / 100.0).max(0.0);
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
            BLEED_DURATION_BASE,
        )
        .min(1.0);
        let phys_reduction =
            armour_reduction_f(snapshot.enemy.enemy_armour, total_hit_avg.max(1.0)) / 100.0;
        let base_value = bleed_source * BLEED_PERCENT_BASE * magnitude;
        base_value * (1.0 - phys_reduction).max(0.0) * stacks
    } else {
        0.0
    };

    let impale_chance = arrays.base(StatId::ImpaleChance).clamp(0.0, 100.0);
    let impale_dps = if impale_chance > 0.0 {
        let stored = IMPALE_STORED_BASE
            * (1.0 + arrays.inc(StatId::ImpaleEffect) / 100.0)
            * lua_round_dec(arrays.raw_more(StatId::ImpaleEffect), 2);
        let stacks = 5.0_f32;
        let physical_stored = stored_hit_avg[DamageType::Physical.index()];
        let impale_resist = armour_reduction_f(
            snapshot.enemy.enemy_armour,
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

fn poison_chance(arrays: &ModDbArrays) -> f32 {
    let base = arrays.base(StatId::PoisonChance) + arrays.base(StatId::AilmentChance);
    let inc = arrays.inc(StatId::PoisonChance) + arrays.inc(StatId::AilmentChance);
    let more = combined_more(arrays, &[StatId::PoisonChance, StatId::AilmentChance]);
    (base * (1.0 + inc / 100.0) * more).clamp(0.0, 100.0)
}

fn ailment_stacks(
    arrays: &ModDbArrays,
    can_stack: StatId,
    stacks_stat: StatId,
    hit_chance: f32,
    ailment_chance: f32,
    speed: f32,
    duration_base: f32,
) -> f32 {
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

fn max_hit_physical(pools: HitPools, armour: f64, arrays: &ModDbArrays) -> f64 {
    let total_pool = hit_pool(pools);
    if total_pool <= 0.0 {
        return 0.0;
    }
    let flat_reduction =
        f64::from((arrays.base(StatId::PhysicalDamageReduction) / 100.0).clamp(0.0, 1.0));
    let one_minus_flat = 1.0 - flat_reduction;
    let hp = total_pool;
    let ratio = f64::from(ARMOUR_RATIO);
    let a = ratio * one_minus_flat;
    let b = armour * one_minus_flat - armour - hp * ratio;
    let c = -hp * armour;
    let raw = if a.abs() > f64::EPSILON {
        (((b * b - 4.0 * a * c).max(0.0)).sqrt() - b) / (2.0 * a)
    } else {
        hp / one_minus_flat.max(0.01)
    };
    raw.floor()
}

fn max_hit_elemental(pools: HitPools, resist: f64) -> f64 {
    let total_pool = hit_pool(pools);
    let multiplier = (1.0 - resist / 100.0).max(0.0);
    if multiplier <= 0.0 {
        return f64::INFINITY;
    }
    (total_pool / multiplier).round()
}

fn max_hit_chaos(pools: HitPools, resist: f64) -> f64 {
    if pools.chaos_inoculation {
        return 1.0e9;
    }
    let total_pool = pools.life + pools.energy_shield / 2.0 + pools.ward;
    let multiplier = (1.0 - resist / 100.0).max(0.0);
    if multiplier <= 0.0 {
        return f64::INFINITY;
    }
    (total_pool / multiplier).round()
}

/// Effective character resistance against an incoming enemy hit.
fn incoming_resistance(resist: f64, penetration: f64) -> f64 {
    if resist > 0.0 {
        (resist - penetration).max(0.0)
    } else {
        resist
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_ehp(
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
) -> f64 {
    let enemy_crit_chance =
        (f64::from(enemy.enemy_crit_chance) * (1.0 - evade_chance / 100.0)).clamp(0.0, 100.0);
    let enemy_crit_effect =
        1.0 + enemy_crit_chance / 100.0 * f64::from(enemy.enemy_crit_dmg) / 100.0;
    // PoB2's `TakenHit` applies the rounded armour reduction to the critical
    // adjusted enemy hit, then resistance. Negative resistances ignore enemy
    // penetration.
    let phys_damage = f64::from(enemy.enemy_phys_dmg) * enemy_crit_effect;
    let phys_reduction = f64::from(armour_reduction_f(armour as f32, phys_damage as f32)).round();
    let ele_pen = f64::from(enemy.enemy_ele_pen);
    let taken = [
        phys_damage * (1.0 - phys_reduction / 100.0).max(0.0),
        f64::from(enemy.enemy_ele_dmg)
            * enemy_crit_effect
            * (1.0 - incoming_resistance(lightning_res, ele_pen) / 100.0).max(0.0),
        f64::from(enemy.enemy_ele_dmg)
            * enemy_crit_effect
            * (1.0 - incoming_resistance(cold_res, ele_pen) / 100.0).max(0.0),
        f64::from(enemy.enemy_ele_dmg)
            * enemy_crit_effect
            * (1.0 - incoming_resistance(fire_res, ele_pen) / 100.0).max(0.0),
        if pools.chaos_inoculation {
            0.0
        } else {
            f64::from(enemy.enemy_chaos_dmg)
                * enemy_crit_effect
                * (1.0 - incoming_resistance(chaos_res, f64::from(enemy.enemy_chaos_pen)) / 100.0)
                    .max(0.0)
        },
    ];
    let total_incoming =
        f64::from(enemy.enemy_phys_dmg + 3.0 * enemy.enemy_ele_dmg + enemy.enemy_chaos_dmg);

    let block_multiplier = (1.0 - block_chance / 100.0 * block_effect / 100.0).max(0.0);
    let deflect_multiplier = if deflect_chance >= 100.0 {
        1.0
    } else {
        (1.0 - deflect_chance * deflect_effect / 10000.0).max(0.0)
    };
    let damage = taken.map(|value| value * block_multiplier * deflect_multiplier);

    let hits = mitigated_hits_to_die(pools, damage);
    if !hits.is_finite() {
        return f64::INFINITY;
    }
    let not_hit_chance = (evade_chance / 100.0).clamp(0.0, 1.0);
    if not_hit_chance >= 1.0 {
        return f64::INFINITY;
    }
    hits / (1.0 - not_hit_chance) * total_incoming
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
pub fn stat_sum(_ir: &GameIr, db: &ModDb, name: &str) -> f32 {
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
            },
            skills: Vec::new(),
            bases: Vec::new(),
            uniques: Vec::new(),
            affixes: Vec::new(),
            runes: Vec::new(),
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
        assert!((actual - expected.round()).abs() < 1e-6);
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
}
