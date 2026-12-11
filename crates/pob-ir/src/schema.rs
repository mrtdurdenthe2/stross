//! The compiled IR schema and the raw JSON schema emitted by the Lua extractor.

use std::collections::BTreeSet;

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::graph::{
    AscendancyInfo, ClassInfo, HighwayAttributePool, PassiveGraph, PassiveNode, PassiveNodeType,
    PassiveSwitchOption,
};
use crate::mod_types::{CompiledMod, ModType, Tag, slot_mask_from_names};
use crate::stat_ids;

/// The complete compiled game IR.
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct GameIr {
    /// Path of Building data version, for example `0_5`.
    pub pob_version: String,
    /// Stat names indexed by [`crate::stat_ids::StatId`].
    pub stat_names: Vec<String>,
    /// Interned strings used by [`Tag`].
    pub tag_strings: Vec<String>,
    /// Flat modifier arena.
    pub mods: Vec<CompiledMod>,
    /// Flat tag arena.
    pub tags: Vec<Tag>,
    /// Passive tree.
    pub passive_graph: PassiveGraph,
    /// Active and support skills.
    pub skills: Vec<SkillIr>,
    /// Item bases.
    pub bases: Vec<BaseItemIr>,
    /// Unique items.
    pub uniques: Vec<UniqueItemIr>,
    /// Item affixes.
    pub affixes: Vec<AffixIr>,
    /// Runes and soul cores.
    pub runes: Vec<RuneIr>,
    /// Patch-volatile numeric constants extracted from PoB2 data.
    pub patch_constants: PatchConstantsIr,
    /// Enemy ailment thresholds indexed by level minus one.
    pub ailment_thresholds: Vec<f64>,
    /// Verified PoB2 mod text templates (`{}` placeholders), harvested at
    /// IR-compile time so the exporter can render any mod from the IR
    /// generically instead of hand-coded per-stat arms.
    pub mod_templates: Vec<ModTemplateIr>,
    /// Skills granted by allocated passive/ascendancy nodes.
    pub granted_skills: Vec<GrantedSkillIr>,
}

/// A skill granted by a passive or ascendancy node (`ExtraSkill` LIST mod).
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct GrantedSkillIr {
    /// Passive node that grants the skill.
    pub node_id: u32,
    /// Granted skill id.
    pub skill_id: String,
    /// Granted gem level.
    pub level: u8,
}

/// A raw granted-skill entry emitted by the extractor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawGrantedSkill {
    /// Passive node that grants the skill.
    pub node_id: u32,
    /// Granted skill id.
    pub skill_id: String,
    /// Granted gem level.
    #[serde(default = "one_level")]
    pub level: u8,
}

fn one_level() -> u8 {
    1
}

/// Patch-volatile constants that must come from the compiled IR rather than
/// being hardcoded in the calculation or simulation crates.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
    Serialize,
    Deserialize,
)]
pub struct PatchConstantsIr {
    /// Probability penalty applied on each non-crit inevitable-crit reroll.
    pub inevitable_crit_miss_penalty: f64,
    /// Maximum per-roll critical chance under Bifurcated Critical Hits.
    pub bifurcated_crit_cap: f64,
    /// Combo count required by finishers such as Garukhan's Resolve.
    pub combo_finisher_gate: u32,
    /// Flat critical chance granted per Critical Weakness stack.
    pub critical_weakness_flat_crit_per_stack: f64,
    /// Maximum Critical Weakness stacks.
    pub critical_weakness_max_stacks: u32,
    /// Maximum impale stacks.
    pub impale_max_stacks: u32,
    /// Fraction of physical damage stored by each impale stack.
    pub impale_stored_fraction: f64,
    /// Base arming time for hazards in seconds.
    pub hazard_base_arming_time_s: f64,
    /// Boss immobilise consumption multiplier for Freeze and Pin.
    pub boss_immobilise_consumption_mult: f64,
    /// Poison damage per second as a fraction of the base hit.
    pub poison_base_dps_fraction: f64,
    /// Base poison duration in seconds.
    pub poison_base_duration_s: f64,
    /// Bleed damage per second as a fraction of the base hit.
    pub bleed_base_dps_fraction: f64,
    /// Base bleed duration in seconds.
    pub bleed_base_duration_s: f64,
    /// Ignite damage per second as a fraction of the base hit.
    pub ignite_base_dps_fraction: f64,
    /// Base ignite duration in seconds.
    pub ignite_base_duration_s: f64,
    /// Flammability duration in seconds.
    pub flammability_duration_s: f64,
    /// Flammability per unit of damage divided by enemy threshold.
    pub ignite_chance_multiplier: f64,
    /// Weapon-swap animation time in seconds.
    pub weapon_swap_time_s: f64,
}

impl Default for PatchConstantsIr {
    fn default() -> Self {
        Self {
            inevitable_crit_miss_penalty: 0.30,
            bifurcated_crit_cap: 0.50,
            combo_finisher_gate: 12,
            critical_weakness_flat_crit_per_stack: 0.5,
            critical_weakness_max_stacks: 10,
            impale_max_stacks: 20,
            impale_stored_fraction: 0.30,
            hazard_base_arming_time_s: 0.5,
            boss_immobilise_consumption_mult: 3.0,
            poison_base_dps_fraction: 0.20,
            poison_base_duration_s: 2.0,
            bleed_base_dps_fraction: 0.15,
            bleed_base_duration_s: 5.0,
            ignite_base_dps_fraction: 0.20,
            ignite_base_duration_s: 4.0,
            flammability_duration_s: 8.0,
            ignite_chance_multiplier: 20.0,
            weapon_swap_time_s: 0.25,
        }
    }
}

impl PatchConstantsIr {
    /// Build constants from the raw extractor payload, filling any omitted
    /// values with the documented defaults.
    #[must_use]
    pub fn from_raw(raw: &RawPatchConstants) -> Self {
        let defaults = Self::default();
        Self {
            inevitable_crit_miss_penalty: sanitize_float64(
                raw.inevitable_crit_miss_penalty
                    .unwrap_or(defaults.inevitable_crit_miss_penalty),
            ),
            bifurcated_crit_cap: sanitize_float64(
                raw.bifurcated_crit_cap
                    .unwrap_or(defaults.bifurcated_crit_cap),
            ),
            combo_finisher_gate: raw
                .combo_finisher_gate
                .unwrap_or(defaults.combo_finisher_gate),
            critical_weakness_flat_crit_per_stack: sanitize_float64(
                raw.critical_weakness_flat_crit_per_stack
                    .unwrap_or(defaults.critical_weakness_flat_crit_per_stack),
            ),
            critical_weakness_max_stacks: raw
                .critical_weakness_max_stacks
                .unwrap_or(defaults.critical_weakness_max_stacks),
            impale_max_stacks: raw.impale_max_stacks.unwrap_or(defaults.impale_max_stacks),
            impale_stored_fraction: sanitize_float64(
                raw.impale_stored_fraction
                    .unwrap_or(defaults.impale_stored_fraction),
            ),
            hazard_base_arming_time_s: sanitize_float64(
                raw.hazard_base_arming_time_s
                    .unwrap_or(defaults.hazard_base_arming_time_s),
            ),
            boss_immobilise_consumption_mult: sanitize_float64(
                raw.boss_immobilise_consumption_mult
                    .unwrap_or(defaults.boss_immobilise_consumption_mult),
            ),
            poison_base_dps_fraction: sanitize_float64(
                raw.poison_base_dps_fraction
                    .unwrap_or(defaults.poison_base_dps_fraction),
            ),
            poison_base_duration_s: sanitize_float64(
                raw.poison_base_duration_s
                    .unwrap_or(defaults.poison_base_duration_s),
            ),
            bleed_base_dps_fraction: sanitize_float64(
                raw.bleed_base_dps_fraction
                    .unwrap_or(defaults.bleed_base_dps_fraction),
            ),
            bleed_base_duration_s: sanitize_float64(
                raw.bleed_base_duration_s
                    .unwrap_or(defaults.bleed_base_duration_s),
            ),
            ignite_base_dps_fraction: sanitize_float64(
                raw.ignite_base_dps_fraction
                    .unwrap_or(defaults.ignite_base_dps_fraction),
            ),
            ignite_base_duration_s: sanitize_float64(
                raw.ignite_base_duration_s
                    .unwrap_or(defaults.ignite_base_duration_s),
            ),
            flammability_duration_s: sanitize_float64(
                raw.flammability_duration_s
                    .unwrap_or(defaults.flammability_duration_s),
            ),
            ignite_chance_multiplier: sanitize_float64(
                raw.ignite_chance_multiplier
                    .unwrap_or(defaults.ignite_chance_multiplier),
            ),
            weapon_swap_time_s: sanitize_float64(
                raw.weapon_swap_time_s
                    .unwrap_or(defaults.weapon_swap_time_s),
            ),
        }
    }
}

/// Raw optional patch constants emitted by `extract_ir.lua`.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(default)]
pub struct RawPatchConstants {
    /// See [`PatchConstantsIr::inevitable_crit_miss_penalty`].
    pub inevitable_crit_miss_penalty: Option<f64>,
    /// See [`PatchConstantsIr::bifurcated_crit_cap`].
    pub bifurcated_crit_cap: Option<f64>,
    /// See [`PatchConstantsIr::combo_finisher_gate`].
    pub combo_finisher_gate: Option<u32>,
    /// See [`PatchConstantsIr::critical_weakness_flat_crit_per_stack`].
    pub critical_weakness_flat_crit_per_stack: Option<f64>,
    /// See [`PatchConstantsIr::critical_weakness_max_stacks`].
    pub critical_weakness_max_stacks: Option<u32>,
    /// See [`PatchConstantsIr::impale_max_stacks`].
    pub impale_max_stacks: Option<u32>,
    /// See [`PatchConstantsIr::impale_stored_fraction`].
    pub impale_stored_fraction: Option<f64>,
    /// See [`PatchConstantsIr::hazard_base_arming_time_s`].
    pub hazard_base_arming_time_s: Option<f64>,
    /// See [`PatchConstantsIr::boss_immobilise_consumption_mult`].
    pub boss_immobilise_consumption_mult: Option<f64>,
    /// See [`PatchConstantsIr::poison_base_dps_fraction`].
    pub poison_base_dps_fraction: Option<f64>,
    /// See [`PatchConstantsIr::poison_base_duration_s`].
    pub poison_base_duration_s: Option<f64>,
    /// See [`PatchConstantsIr::bleed_base_dps_fraction`].
    pub bleed_base_dps_fraction: Option<f64>,
    /// See [`PatchConstantsIr::bleed_base_duration_s`].
    pub bleed_base_duration_s: Option<f64>,
    /// See [`PatchConstantsIr::ignite_base_dps_fraction`].
    pub ignite_base_dps_fraction: Option<f64>,
    /// See [`PatchConstantsIr::ignite_base_duration_s`].
    pub ignite_base_duration_s: Option<f64>,
    /// See [`PatchConstantsIr::flammability_duration_s`].
    pub flammability_duration_s: Option<f64>,
    /// See [`PatchConstantsIr::ignite_chance_multiplier`].
    pub ignite_chance_multiplier: Option<f64>,
    /// See [`PatchConstantsIr::weapon_swap_time_s`].
    pub weapon_swap_time_s: Option<f64>,
}

/// Where a granted skill comes from.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Default,
    Serialize,
    Deserialize,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
pub enum GrantedSkillSource {
    /// A normal uncut gem whose level is chosen directly.
    #[default]
    UncutGem,
    /// A skill granted by an item, scaled by the item level.
    ItemGranted {
        /// Item level of the granting item.
        item_level: u32,
    },
    /// A skill granted by an ascendancy.
    AscendancyGranted,
}

/// Convert an item level into the effective gem level of an item-granted
/// skill using PoE 2's uncut-gem item-level tiers.
#[must_use]
pub fn effective_gem_level_for_item_level(item_level: u32) -> u16 {
    const TIERS: &[(u32, u16)] = &[
        (1, 1),
        (5, 2),
        (11, 3),
        (18, 4),
        (26, 5),
        (34, 6),
        (42, 7),
        (50, 8),
        (58, 9),
        (66, 10),
        (72, 11),
        (76, 12),
        (79, 13),
        (82, 14),
        (85, 15),
        (88, 16),
        (91, 17),
        (94, 18),
        (97, 19),
        (100, 20),
    ];
    let mut level = 1;
    for &(minimum_item_level, gem_level) in TIERS {
        if item_level >= minimum_item_level {
            level = gem_level;
        } else {
            break;
        }
    }
    level
}

impl GrantedSkillSource {
    /// Effective gem level for this source.
    #[must_use]
    pub fn effective_level(self, requested_level: u16) -> u16 {
        match self {
            Self::ItemGranted { item_level } => effective_gem_level_for_item_level(item_level),
            Self::UncutGem | Self::AscendancyGranted => requested_level,
        }
    }
}

/// A skill gem and its stat sets.
#[derive(Debug, Clone, Default, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct SkillIr {
    /// Internal skill id.
    pub id: String,
    /// Gem game id (`gameId` in PoB2 `Gems.lua`).
    pub gem_id: String,
    /// Gem variant id (`variantId` in PoB2 `Gems.lua`).
    pub variant_id: String,
    /// Display name.
    pub name: String,
    /// Whether this is a support gem.
    pub is_support: bool,
    /// Support tier.
    pub support_tier: u16,
    /// Whether this is a lineage support.
    pub is_lineage: bool,
    /// Whether this active skill cannot be supported.
    pub cannot_be_supported: bool,
    /// Whether this support triggers another skill.
    pub is_trigger: bool,
    /// Whether this support only applies to skill gems (not item/tree skills).
    pub support_gems_only: bool,
    /// Whether this skill/support is hidden, from an item, or from a tree node.
    pub hidden: bool,
    /// Mutually exclusive gem families (e.g. `Rapid Attacks`).
    pub gem_families: Vec<String>,
    /// Skill tags.
    pub tags: Vec<String>,
    /// PoB2 skill type ids.
    pub skill_types: Vec<u16>,
    /// RPN skill type expression required by this support.
    pub require_skill_types: Vec<u16>,
    /// RPN skill type expression excluded by this support.
    pub exclude_skill_types: Vec<u16>,
    /// Requiring weapon types.
    pub weapon_types: Vec<String>,
    /// Base strength requirement of the gem.
    pub req_str: u16,
    /// Base dexterity requirement of the gem.
    pub req_dex: u16,
    /// Base intelligence requirement of the gem.
    pub req_int: u16,
    /// Start index in `GameIr::mods`.
    pub mod_offset: u32,
    /// Number of mods in `GameIr::mods`.
    pub mod_len: u16,
    /// Stat sets.
    pub stat_sets: Vec<StatSetIr>,
}

/// PoB2 `SkillType` logical operators used in `require_skill_types` / `exclude_skill_types`.
const SKILL_TYPE_OR: u16 = 73;
const SKILL_TYPE_AND: u16 = 74;
const SKILL_TYPE_NOT: u16 = 75;
const SKILL_TYPE_META: u16 = 122;

/// Evaluate a PoB2 `SkillType` RPN expression against `active_types`.
#[must_use]
pub fn does_type_expression_match(expr: &[u16], active_types: &[u16]) -> bool {
    let mut stack = [false; 64];
    let mut sp = 0_usize;
    for &op in expr {
        match op {
            SKILL_TYPE_OR => {
                if sp >= 2 {
                    sp -= 1;
                    stack[sp - 1] = stack[sp - 1] || stack[sp];
                }
            }
            SKILL_TYPE_AND => {
                if sp >= 2 {
                    sp -= 1;
                    stack[sp - 1] = stack[sp - 1] && stack[sp];
                }
            }
            SKILL_TYPE_NOT => {
                if sp >= 1 {
                    stack[sp - 1] = !stack[sp - 1];
                }
            }
            ty => {
                if sp < stack.len() {
                    stack[sp] = active_types.contains(&ty);
                    sp += 1;
                }
            }
        }
    }
    stack[..sp].iter().any(|&v| v)
}

impl SkillIr {
    /// Returns `true` when `self` (a support gem) can legally support `active` in PoB2.
    #[must_use]
    pub fn can_support(&self, active: &SkillIr) -> bool {
        if !self.is_support || active.cannot_be_supported || self.is_trigger || self.hidden {
            return false;
        }
        if self.support_gems_only && active.gem_id.is_empty() {
            return false;
        }
        if self.skill_types.contains(&SKILL_TYPE_META) {
            return false;
        }
        if !self.exclude_skill_types.is_empty()
            && does_type_expression_match(&self.exclude_skill_types, &active.skill_types)
        {
            return false;
        }
        if !self.require_skill_types.is_empty()
            && !does_type_expression_match(&self.require_skill_types, &active.skill_types)
        {
            return false;
        }
        if !active.weapon_types.is_empty() && !self.weapon_types.is_empty() {
            let shares_weapon = self.weapon_types.iter().any(|wt| {
                active
                    .weapon_types
                    .iter()
                    .any(|mw| mw.eq_ignore_ascii_case(wt))
            });
            if !shares_weapon {
                return false;
            }
        }
        true
    }
}

/// One stat set of a skill.
#[derive(Debug, Clone, Default, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct StatSetIr {
    /// Stat set label.
    pub label: String,
    /// Base effect effectiveness.
    pub base_effectiveness: f32,
    /// Base critical strike chance.
    pub crit_chance: f32,
    /// Base cast time.
    pub cast_time: f32,
    /// Attack speed multiplier.
    pub attack_speed_multiplier: f32,
    /// Damage effectiveness.
    pub damage_effectiveness: f32,
    /// Cooldown in seconds.
    pub cooldown: f32,
    /// Number of stored cooldown uses (<= 1 snaps cooldown to server ticks).
    pub stored_uses: u16,
    /// Multiplier from attack/cast time to hit time (e.g. `1.33` for Snipe).
    pub hit_time_multiplier: f32,
    /// Minimum channel duration in seconds (`0` if none).
    pub min_channel_time: f32,
    /// Base mana cost.
    pub mana_cost: f32,
    /// Base spirit cost.
    pub spirit_cost: f32,
    /// Whether the stat set deals area damage.
    pub is_area: bool,
    /// Whether the skill always hits (`global_always_hit`).
    pub cannot_be_evaded: bool,
    /// Whether the skill can cull enemies (`kill_enemy_on_hit_if_under_10%_life`).
    pub can_cull: bool,
    /// Whether the skill displays average damage instead of DPS.
    pub show_average: bool,
    /// Start index in `GameIr::mods`.
    pub mod_offset: u32,
    /// Number of mods in `GameIr::mods`.
    pub mod_len: u16,
    /// Per-level data.
    pub levels: Vec<SkillLevelIr>,
    /// Per-1%-quality stats for this stat set.
    pub quality_stats: Vec<QualityStatIr>,
}

/// One per-quality stat entry compiled for a skill stat set.
#[derive(Debug, Clone, Default, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct QualityStatIr {
    /// Stat increment per 1% gem quality.
    pub per_quality: f32,
    /// Start index in `GameIr::mods` (unit mods at `statValue = 1.0`).
    pub mod_offset: u32,
    /// Number of unit mods in `GameIr::mods`.
    pub mod_len: u16,
    /// Optional base stat values (empty unless this quality stat overlaps a
    /// `MORE` mod in `stats` or `constantStats`; indexed by `level - 1`, or
    /// length 1 for `constantStats`).
    pub base_stat_values: Vec<f32>,
}

/// One level of a skill stat set.
#[derive(Debug, Clone, Default, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct SkillLevelIr {
    /// Gem level.
    pub level: u16,
    /// Required character level.
    pub req_level: u16,
    /// Damage multiplier.
    pub damage_multiplier: f64,
    /// Mana cost at this level.
    pub mana_cost: f32,
    /// Spirit reservation at this level.
    pub spirit_cost: f32,
    /// Support reservation multiplier at this level (100 = no change, e.g. 20 = +20%).
    pub reservation_multiplier: f32,
    /// Critical strike chance at this level.
    pub crit_chance: f32,
    /// Support mana-cost multiplier at this level (100 = no change).
    pub mana_multiplier: f32,
    /// Minimum physical damage.
    pub flat_phys_min: f32,
    /// Maximum physical damage.
    pub flat_phys_max: f32,
    /// Minimum chaos damage.
    pub flat_chaos_min: f32,
    /// Maximum chaos damage.
    pub flat_chaos_max: f32,
    /// Minimum fire damage.
    pub flat_fire_min: f32,
    /// Maximum fire damage.
    pub flat_fire_max: f32,
    /// Minimum cold damage.
    pub flat_cold_min: f32,
    /// Maximum cold damage.
    pub flat_cold_max: f32,
    /// Minimum lightning damage.
    pub flat_lightning_min: f32,
    /// Maximum lightning damage.
    pub flat_lightning_max: f32,
    /// Start index in `GameIr::mods`.
    pub mod_offset: u32,
    /// Number of mods in `GameIr::mods`.
    pub mod_len: u16,
}

/// An item base.
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct BaseItemIr {
    /// Display name.
    pub name: String,
    /// Item class, for example `Quarterstaff`.
    pub item_type: String,
    /// Base subtype.
    pub sub_type: String,
    /// Spawn tags used by PoB2's first-match affix rules.
    pub spawn_tags: Vec<String>,
    /// Required level.
    pub req_level: u16,
    /// Required strength.
    pub req_str: u16,
    /// Required dexterity.
    pub req_dex: u16,
    /// Required intelligence.
    pub req_int: u16,
    /// Minimum physical damage.
    pub phys_min: f32,
    /// Maximum physical damage.
    pub phys_max: f32,
    /// Minimum lightning damage.
    pub lightning_min: f32,
    /// Maximum lightning damage.
    pub lightning_max: f32,
    /// Minimum cold damage.
    pub cold_min: f32,
    /// Maximum cold damage.
    pub cold_max: f32,
    /// Minimum fire damage.
    pub fire_min: f32,
    /// Maximum fire damage.
    pub fire_max: f32,
    /// Minimum chaos damage.
    pub chaos_min: f32,
    /// Maximum chaos damage.
    pub chaos_max: f32,
    /// Base critical strike chance.
    pub crit_base: f64,
    /// Base attacks per second.
    pub aps_base: f64,
    /// Weapon range.
    pub range: f32,
    /// Base armour.
    pub armour: f32,
    /// Base evasion.
    pub evasion: f32,
    /// Base energy shield.
    pub energy_shield: f32,
    /// Base runic ward.
    pub ward: f32,
    /// Base block chance.
    pub block_chance: f32,
    /// Base spirit.
    pub spirit: f32,
    /// PoB2 base flask or charm properties, if applicable.
    pub consumable: Option<ConsumableIr>,
    /// Start index in `GameIr::mods`.
    pub implicit_mod_offset: u32,
    /// Number of implicit mods in `GameIr::mods`.
    pub implicit_mod_len: u16,
}

/// Base recovery and charge economy of a flask or charm.
#[derive(
    Debug, Clone, Copy, PartialEq, Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct ConsumableIr {
    pub recovery: f32,
    pub duration: f32,
    pub charges_used: u16,
    pub charges_max: u16,
}

/// A unique item.
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct UniqueItemIr {
    /// Unique name.
    pub name: String,
    /// Base item name.
    pub base_name: String,
    /// Item class.
    pub item_type: String,
    /// Start index in `GameIr::mods`.
    pub mod_offset: u32,
    /// Number of mods in `GameIr::mods`.
    pub mod_len: u16,
}

/// An item affix.
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct AffixIr {
    /// Affix id.
    pub id: String,
    /// `Prefix`, `Suffix`, `Corrupted`, or `Other`.
    pub affix_type: String,
    /// Affix group used for exclusivity.
    pub group: String,
    /// Item level requirement.
    pub level: u16,
    /// Weight keys.
    pub weight_keys: Vec<String>,
    /// Ordered spawn weights, including zero-weight overrides.
    pub spawn_weights: Vec<(String, f64)>,
    /// Ordered weight multipliers, in percent.
    pub spawn_multipliers: Vec<(String, f64)>,
    /// Canonical rolled text and the number of consecutive mods per line.
    pub canonical_lines: Vec<(String, u16)>,
    /// Start index in `GameIr::mods`.
    pub mod_offset: u32,
    /// Number of mods in `GameIr::mods`.
    pub mod_len: u16,
}

impl AffixIr {
    /// Whether PoB2 allows this affix to spawn on the given base.
    #[must_use]
    pub fn can_spawn_on(&self, base: &BaseItemIr) -> bool {
        let matching_weight = |weights: &[(String, f64)]| {
            weights
                .iter()
                .find(|(key, _)| base.spawn_tags.contains(key))
                .map(|(_, weight)| *weight)
        };
        matching_weight(&self.spawn_weights).unwrap_or(0.0) > 0.0
            && matching_weight(&self.spawn_multipliers).unwrap_or(100.0) > 0.0
    }
}

/// A rune or soul core.
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct RuneIr {
    /// Rune name.
    pub name: String,
    /// Slot type.
    pub slot_type: String,
    /// Start index in `GameIr::mods`.
    pub mod_offset: u32,
    /// Number of mods in `GameIr::mods`.
    pub mod_len: u16,
    /// Start index of bonded mods in `GameIr::mods`.
    pub bonded_mod_offset: u32,
    /// Number of bonded mods in `GameIr::mods`.
    pub bonded_mod_len: u16,
}

/// One value placeholder in a [`ModTemplateIr`] text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct TemplatePlaceholderIr {
    /// Fractional digits to format the value with.
    pub decimals: u8,
    /// The template's wording negates its displayed magnitude, e.g. "reduced".
    pub negate: bool,
}

impl TemplatePlaceholderIr {
    /// A fixed-sign PoB line can represent this value without rounding it.
    #[must_use]
    pub fn accepts(self, value: f64) -> bool {
        let scaled = value * 10f64.powi(i32::from(self.decimals));
        scaled.is_finite()
            && (scaled - scaled.round()).abs() <= 1e-3
            && (value < 0.0) == self.negate
    }
}

/// Signature of one mod covered by a [`ModTemplateIr`].
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct TemplateModIr {
    /// Stat id.
    pub stat: u16,
    /// Modifier type.
    pub mod_type: crate::mod_types::ModType,
    /// Required mod flags.
    pub flags: u64,
    /// Keyword flags.
    pub keyword_flags: u64,
    /// Attached tags (inline; not arena offsets).
    pub tags: Vec<Tag>,
}

/// A verified PoB2 item-mod text template with `{}` placeholders in
/// occurrence order. Rendering substitutes placeholder values (one per
/// numeric mod, in order) to reproduce the exact line PoB parses back to
/// `mods`.
#[derive(Debug, Clone, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct ModTemplateIr {
    /// Canonical line text with `{}` placeholders.
    pub text: String,
    /// Placeholder formatting metadata, aligned with numeric mods in order.
    pub values: Vec<TemplatePlaceholderIr>,
    /// Mods this template renders (ordered signature, values excluded).
    pub mods: Vec<TemplateModIr>,
    /// Whether the source affix is a prefix (render ordering metadata).
    pub is_prefix: bool,
    /// PoB `statOrder` of the source affix (render ordering metadata).
    pub sort_order: u32,
}

impl ModTemplateIr {
    /// A pair of untagged flat modifiers with matching scope.
    #[must_use]
    pub fn flat_pair(&self) -> Option<(&TemplateModIr, &TemplateModIr)> {
        let [a, b] = self.mods.as_slice() else {
            return None;
        };
        (self.values.len() == 2
            && a.mod_type == ModType::Base
            && b.mod_type == ModType::Base
            && a.tags.is_empty()
            && b.tags.is_empty()
            && a.flags == b.flags
            && a.keyword_flags == b.keyword_flags)
            .then_some((a, b))
    }
}

/// Counts produced while compiling a [`RawIrDump`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct CompileStats {
    /// Number of classes.
    pub classes: usize,
    /// Number of ascendancies.
    pub ascendancies: usize,
    /// Number of passive nodes.
    pub nodes: usize,
    /// Number of passive graph edges (directed).
    pub edges: usize,
    /// Number of skills.
    pub skills: usize,
    /// Number of item bases.
    pub bases: usize,
    /// Number of uniques.
    pub uniques: usize,
    /// Number of affixes.
    pub affixes: usize,
    /// Number of runes.
    pub runes: usize,
    /// Number of compiled mods.
    pub mods: usize,
    /// Number of compiled tags.
    pub tags: usize,
    /// Number of stat ids (including `Unknown`).
    pub stat_ids: usize,
    /// Number of interned tag strings.
    pub tag_strings: usize,
    /// Number of raw unparsed entries.
    pub unparsed: usize,
    /// Number of verified mod text templates.
    pub mod_templates: usize,
}

impl GameIr {
    /// Compile a raw dump into a [`GameIr`].
    #[must_use]
    pub fn compile(raw: &RawIrDump) -> Self {
        Self::compile_with_stats(raw).0
    }

    /// Compile a raw dump and return the counts used for reporting.
    #[must_use]
    pub fn compile_with_stats(raw: &RawIrDump) -> (Self, CompileStats) {
        let stat_names = collect_stat_names(raw);
        let stat_lookup = build_stat_lookup(&stat_names);
        let tag_strings = collect_tag_strings(raw);
        let tag_lookup = build_tag_lookup(&tag_strings);

        let mut mods = Vec::new();
        let mut tags = Vec::new();

        let passive_graph =
            compile_passive_graph(raw, &stat_lookup, &tag_lookup, &mut mods, &mut tags);
        let skills = compile_skills(raw, &stat_lookup, &tag_lookup, &mut mods, &mut tags);
        let bases = compile_bases(raw, &stat_lookup, &tag_lookup, &mut mods, &mut tags);
        let uniques = compile_uniques(raw, &stat_lookup, &tag_lookup, &mut mods, &mut tags);
        let affixes = compile_affixes(raw, &stat_lookup, &tag_lookup, &mut mods, &mut tags);
        let runes = compile_runes(raw, &stat_lookup, &tag_lookup, &mut mods, &mut tags);

        let mod_templates = compile_mod_templates(raw, &stat_lookup, &tag_lookup);
        let granted_skills: Vec<GrantedSkillIr> = raw
            .granted_skills
            .iter()
            .map(|granted| GrantedSkillIr {
                node_id: granted.node_id,
                skill_id: granted.skill_id.clone(),
                level: granted.level,
            })
            .collect();

        let stats = CompileStats {
            classes: passive_graph.classes.len(),
            ascendancies: passive_graph
                .classes
                .iter()
                .map(|class| class.ascendancies.len())
                .sum(),
            nodes: passive_graph.nodes.len(),
            edges: passive_graph.adjacency.len(),
            skills: skills.len(),
            bases: bases.len(),
            uniques: uniques.len(),
            affixes: affixes.len(),
            runes: runes.len(),
            mods: mods.len(),
            tags: tags.len(),
            stat_ids: stat_names.len(),
            tag_strings: tag_strings.len(),
            unparsed: raw.unparsed.len(),
            mod_templates: mod_templates.len(),
        };

        let ir = Self {
            pob_version: raw.pob_version.clone(),
            stat_names,
            tag_strings,
            mods,
            tags,
            passive_graph,
            skills,
            bases,
            uniques,
            affixes,
            runes,
            patch_constants: PatchConstantsIr::from_raw(&raw.patch_constants),
            ailment_thresholds: raw.ailment_thresholds.clone(),
            mod_templates,
            granted_skills,
        };
        (ir, stats)
    }

    /// Look up a stat id by its exact name.
    #[must_use]
    pub fn stat_id_of(&self, name: &str) -> Option<u16> {
        self.stat_names
            .iter()
            .position(|candidate| candidate == name)
            .and_then(|index| u16::try_from(index).ok())
    }

    /// Return a stat name, falling back to `Unknown` for invalid ids.
    #[must_use]
    pub fn stat_name(&self, stat: u16) -> &str {
        self.stat_names
            .get(stat as usize)
            .map_or("Unknown", String::as_str)
    }

    /// Return a compiled mod's tag slice.
    #[must_use]
    pub fn tags_for<'a>(&'a self, compiled: &CompiledMod) -> &'a [Tag] {
        compiled.tags(&self.tags)
    }
}

fn collect_stat_names(raw: &RawIrDump) -> Vec<String> {
    let baseline = stat_ids::baseline_stat_names();
    let baseline_set: FxHashSet<&str> = baseline.iter().copied().collect();
    let mut discovered = BTreeSet::new();

    visit_mods(raw, &mut |raw_mod| {
        if !raw_mod.name.is_empty() && raw_mod.name != "Unknown" {
            discovered.insert(raw_mod.name.clone());
        }
    });
    visit_tags(raw, &mut |tag| {
        if matches!(
            tag.tag_type.as_str(),
            "StatThreshold" | "PerStat" | "PercentStat"
        ) && !tag.var.is_empty()
            && tag.var != "Unknown"
        {
            for part in tag.var.split(',') {
                let trimmed = part.trim();
                if !trimmed.is_empty() && trimmed != "Unknown" {
                    discovered.insert(trimmed.to_string());
                }
            }
        }
    });

    let mut names = Vec::with_capacity(
        1 + baseline.len()
            + discovered
                .iter()
                .filter(|name| !baseline_set.contains(name.as_str()))
                .count(),
    );
    names.push("Unknown".to_string());
    names.extend(baseline.iter().map(|name| (*name).to_string()));
    names.extend(
        discovered
            .into_iter()
            .filter(|name| !baseline_set.contains(name.as_str())),
    );
    names
}

fn collect_tag_strings(raw: &RawIrDump) -> Vec<String> {
    let mut interned = BTreeSet::new();
    visit_tags(raw, &mut |tag| match tag.tag_type.as_str() {
        "Condition" => {
            for part in tag.var.split(',') {
                interned.insert(part.trim().to_string());
            }
        }
        "ActorCondition" => {
            interned.insert(tag.actor.clone());
            for part in tag.var.split(',') {
                interned.insert(part.trim().to_string());
            }
        }
        "Multiplier" => {
            interned.insert(tag.var.clone());
            if !tag.limit_var.is_empty() {
                interned.insert(tag.limit_var.clone());
            }
        }
        "MultiplierThreshold" => {
            if !tag.actor.is_empty() {
                interned.insert(tag.actor.clone());
            }
            interned.insert(tag.var.clone());
        }
        "GlobalEffect" => {
            interned.insert(tag.effect_type.clone());
        }
        "Unsupported" => {
            interned.insert(tag.var.clone());
        }
        other => {
            if !other.is_empty() {
                interned.insert(other.to_string());
            }
        }
    });
    interned.into_iter().collect()
}

fn build_stat_lookup(stat_names: &[String]) -> FxHashMap<String, u16> {
    stat_names
        .iter()
        .enumerate()
        .filter_map(|(index, name)| u16::try_from(index).ok().map(|id| (name.clone(), id)))
        .collect()
}

fn build_tag_lookup(tag_strings: &[String]) -> FxHashMap<String, u32> {
    tag_strings
        .iter()
        .enumerate()
        .filter_map(|(index, value)| u32::try_from(index).ok().map(|id| (value.clone(), id)))
        .collect()
}

fn stat_id(lookup: &FxHashMap<String, u16>, name: &str) -> u16 {
    lookup
        .get(name)
        .copied()
        .unwrap_or_else(|| stat_ids::StatId::Unknown.as_u16())
}

fn tag_id(lookup: &FxHashMap<String, u32>, value: &str) -> u32 {
    lookup.get(value).copied().unwrap_or(0)
}

fn sanitize_float(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

fn sanitize_float64(value: f64) -> f64 {
    if value.is_finite() { value } else { 0.0 }
}

/// Compile verified templates, deduping by (text, mod signature, placeholder
/// metadata): affix-sourced templates win (they carry prefix/sort metadata),
/// then the lowest statOrder.
fn compile_mod_templates(
    raw: &RawIrDump,
    stat_lookup: &FxHashMap<String, u16>,
    tag_lookup: &FxHashMap<String, u32>,
) -> Vec<ModTemplateIr> {
    let mut by_key: std::collections::BTreeMap<String, (bool, u32, ModTemplateIr)> =
        std::collections::BTreeMap::new();
    for raw_template in &raw.mod_templates {
        if raw_template.text.is_empty() || raw_template.mods.is_empty() {
            continue;
        }
        let mods: Vec<TemplateModIr> = raw_template
            .mods
            .iter()
            .map(|raw_mod| TemplateModIr {
                stat: stat_id(stat_lookup, &raw_mod.name),
                mod_type: ModType::from_pob_str(&raw_mod.mod_type).unwrap_or_default(),
                flags: raw_mod.flags,
                keyword_flags: raw_mod.keyword_flags,
                tags: raw_mod
                    .tags
                    .iter()
                    .map(|raw_tag| compile_tag(raw_tag, stat_lookup, tag_lookup))
                    .collect(),
            })
            .collect();
        let values: Vec<TemplatePlaceholderIr> = raw_template
            .values
            .iter()
            .map(|v| TemplatePlaceholderIr {
                decimals: v.decimals,
                negate: v.negate,
            })
            .collect();
        let signature = mods
            .iter()
            .map(|m| {
                format!(
                    "{}|{:?}|{}|{}|{:?}",
                    m.stat, m.mod_type, m.flags, m.keyword_flags, m.tags
                )
            })
            .collect::<Vec<_>>()
            .join(";");
        let value_sig = values
            .iter()
            .map(|v| format!("{}:{}", v.decimals, v.negate as u8))
            .collect::<Vec<_>>()
            .join(",");
        let key = format!("{}|{}|{}", raw_template.text, signature, value_sig);
        let is_affix = raw_template.source_kind == "affix";
        let candidate = ModTemplateIr {
            text: raw_template.text.clone(),
            values,
            mods,
            is_prefix: raw_template.is_prefix,
            sort_order: raw_template.sort_order,
        };
        match by_key.get(&key) {
            Some((existing_affix, existing_order, _)) => {
                let replace = (is_affix && !*existing_affix)
                    || (is_affix == *existing_affix && raw_template.sort_order < *existing_order);
                if replace {
                    by_key.insert(key, (is_affix, raw_template.sort_order, candidate));
                }
            }
            None => {
                by_key.insert(key, (is_affix, raw_template.sort_order, candidate));
            }
        }
    }
    by_key.into_values().map(|(_, _, t)| t).collect()
}

fn compile_mods(
    raw_mods: &[RawMod],
    stat_lookup: &FxHashMap<String, u16>,
    tag_lookup: &FxHashMap<String, u32>,
    mods: &mut Vec<CompiledMod>,
    tags: &mut Vec<Tag>,
) -> (u32, u16) {
    let offset = u32::try_from(mods.len()).unwrap_or(u32::MAX);
    for raw_mod in raw_mods {
        let tag_start = tags.len();
        for raw_tag in &raw_mod.tags {
            tags.push(compile_tag(raw_tag, stat_lookup, tag_lookup));
        }
        let tag_len = u16::try_from(tags.len().saturating_sub(tag_start)).unwrap_or(u16::MAX);
        let tag_offset = u32::try_from(tag_start).unwrap_or(u32::MAX);
        mods.push(CompiledMod {
            stat: stat_id(stat_lookup, &raw_mod.name),
            mod_type: ModType::from_pob_str(&raw_mod.mod_type).unwrap_or_default(),
            value: sanitize_float(raw_mod.value),
            flags: raw_mod.flags,
            keyword_flags: raw_mod.keyword_flags,
            tag_offset,
            tag_len,
        });
    }
    let len = u16::try_from(mods.len().saturating_sub(offset as usize)).unwrap_or(u16::MAX);
    (offset, len)
}

fn compile_tag(
    raw_tag: &RawTag,
    stat_lookup: &FxHashMap<String, u16>,
    tag_lookup: &FxHashMap<String, u32>,
) -> Tag {
    match raw_tag.tag_type.as_str() {
        "Condition" => {
            if raw_tag.var.contains(',') {
                let mut var_ids = [u32::MAX; 8];
                for (slot, part) in var_ids.iter_mut().zip(
                    raw_tag
                        .var
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty()),
                ) {
                    *slot = tag_id(tag_lookup, part);
                }
                Tag::ConditionAny {
                    actor_id: u32::MAX,
                    var_ids,
                    neg: raw_tag.neg,
                }
            } else {
                Tag::Condition {
                    var_id: tag_id(tag_lookup, &raw_tag.var),
                    neg: raw_tag.neg,
                }
            }
        }
        "ActorCondition" => {
            if raw_tag.var.contains(',') {
                let mut var_ids = [u32::MAX; 8];
                for (slot, part) in var_ids.iter_mut().zip(
                    raw_tag
                        .var
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty()),
                ) {
                    *slot = tag_id(tag_lookup, part);
                }
                Tag::ConditionAny {
                    actor_id: tag_id(tag_lookup, &raw_tag.actor),
                    var_ids,
                    neg: raw_tag.neg,
                }
            } else {
                Tag::ActorCondition {
                    actor_id: tag_id(tag_lookup, &raw_tag.actor),
                    var_id: tag_id(tag_lookup, &raw_tag.var),
                    neg: raw_tag.neg,
                }
            }
        }
        "SkillType" => Tag::SkillType {
            skill_type: raw_tag.skill_type,
            neg: raw_tag.neg,
        },
        "SkillTypeList" => {
            let mut skill_types = [0_u16; 4];
            for (slot, part) in skill_types.iter_mut().zip(
                raw_tag
                    .var
                    .split(',')
                    .filter_map(|s| s.trim().parse::<u16>().ok()),
            ) {
                *slot = part;
            }
            if skill_types == [0; 4] && raw_tag.skill_type > 0 {
                skill_types[0] = raw_tag.skill_type;
            }
            Tag::SkillTypeList {
                skill_types,
                neg: raw_tag.neg,
            }
        }
        "SlotName" => {
            let slot_mask = slot_mask_from_names(&raw_tag.var);
            if slot_mask == 0 {
                Tag::Unsupported {
                    kind_id: tag_id(tag_lookup, "SlotName"),
                }
            } else {
                Tag::SlotName {
                    slot_mask,
                    neg: raw_tag.neg,
                }
            }
        }
        "ModFlagOr" => Tag::ModFlagOr {
            flags: raw_tag.flags,
        },
        "StatThreshold" => Tag::StatThreshold {
            stat: stat_id(stat_lookup, &raw_tag.var),
            threshold: sanitize_float(raw_tag.threshold),
            neg: raw_tag.neg,
        },
        "PerStat" => {
            if raw_tag.var.contains(',') {
                let mut stats = [0_u16; 3];
                for (slot, part) in stats.iter_mut().zip(
                    raw_tag
                        .var
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty()),
                ) {
                    *slot = stat_id(stat_lookup, part);
                }
                Tag::PerStatList {
                    stats,
                    div: sanitize_float(raw_tag.div),
                    limit: sanitize_float(raw_tag.limit),
                }
            } else {
                Tag::PerStat {
                    stat: stat_id(stat_lookup, &raw_tag.var),
                    div: sanitize_float(raw_tag.div),
                    limit: sanitize_float(raw_tag.limit),
                }
            }
        }
        "DistanceRamp" => {
            let mut dists = [0.0_f32; 3];
            let mut mults = [0.0_f32; 3];
            let mut len = 0_u8;
            for part in raw_tag.var.split(',').take(3) {
                if let Some((d_str, m_str)) = part.split_once(':')
                    && let (Ok(d), Ok(m)) =
                        (d_str.trim().parse::<f32>(), m_str.trim().parse::<f32>())
                {
                    let idx = usize::from(len);
                    dists[idx] = sanitize_float(d);
                    mults[idx] = sanitize_float(m);
                    len += 1;
                }
            }
            Tag::DistanceRamp { dists, mults, len }
        }
        "PercentStat" => Tag::PercentStat {
            stat: stat_id(stat_lookup, &raw_tag.var),
            percent: sanitize_float(raw_tag.threshold),
            limit: sanitize_float(raw_tag.limit),
            floor: raw_tag.neg,
        },
        "Multiplier" => Tag::Multiplier {
            var_id: tag_id(tag_lookup, &raw_tag.var),
            div: sanitize_float(raw_tag.div),
            limit: sanitize_float(raw_tag.limit),
            limit_var_id: if raw_tag.limit_var.is_empty() {
                u32::MAX
            } else {
                tag_id(tag_lookup, &raw_tag.limit_var)
            },
        },
        "MultiplierThreshold" => Tag::MultiplierThreshold {
            actor_id: if raw_tag.actor.is_empty() {
                u32::MAX
            } else {
                tag_id(tag_lookup, &raw_tag.actor)
            },
            var_id: tag_id(tag_lookup, &raw_tag.var),
            threshold: sanitize_float(raw_tag.threshold),
            upper: raw_tag.neg,
        },
        "WeaponSet" => Tag::WeaponSet {
            set: raw_tag.weapon_set,
        },
        "Global" => Tag::Global,
        "GlobalEffect" => Tag::GlobalEffect {
            effect_type_id: tag_id(tag_lookup, &raw_tag.effect_type),
        },
        "Unsupported" => Tag::Unsupported {
            kind_id: tag_id(tag_lookup, &raw_tag.var),
        },
        other => Tag::Unsupported {
            kind_id: tag_id(tag_lookup, other),
        },
    }
}

fn compile_passive_graph(
    raw: &RawIrDump,
    stat_lookup: &FxHashMap<String, u16>,
    tag_lookup: &FxHashMap<String, u32>,
    mods: &mut Vec<CompiledMod>,
    tags: &mut Vec<Tag>,
) -> PassiveGraph {
    let valid_ids: FxHashSet<u32> = raw.nodes.iter().map(|node| node.id).collect();
    let mut ascendancy_lookup: FxHashMap<&str, u16> = FxHashMap::default();
    for class in &raw.classes {
        for ascendancy in &class.ascendancies {
            let Ok(ascend_id) = u16::try_from(ascendancy.ascend_id) else {
                continue;
            };
            ascendancy_lookup
                .entry(ascendancy.name.as_str())
                .or_insert(ascend_id);
        }
    }

    let classes: Vec<ClassInfo> = raw
        .classes
        .iter()
        .map(|class| ClassInfo {
            class_id: class.class_id,
            name: class.name.clone(),
            base_str: class.base_str,
            base_dex: class.base_dex,
            base_int: class.base_int,
            start_node_id: class.start_node_id,
            ascendancies: class
                .ascendancies
                .iter()
                .map(|ascendancy| AscendancyInfo {
                    ascend_id: u16::try_from(ascendancy.ascend_id).unwrap_or(0),
                    class_id: class.class_id,
                    name: ascendancy.name.clone(),
                    start_node_id: ascendancy.start_node_id,
                })
                .collect(),
        })
        .collect();

    let mut nodes = Vec::with_capacity(raw.nodes.len());
    let mut adjacency = Vec::new();
    let mut switch_options = Vec::new();
    for raw_node in &raw.nodes {
        let mut neighbours: Vec<u32> = raw_node
            .neighbors
            .iter()
            .copied()
            .filter(|node_id| *node_id != raw_node.id && valid_ids.contains(node_id))
            .collect();
        neighbours.sort_unstable();
        neighbours.dedup();

        let adj_offset = u32::try_from(adjacency.len()).unwrap_or(u32::MAX);
        let adj_len = u16::try_from(neighbours.len()).unwrap_or(u16::MAX);
        adjacency.extend_from_slice(&neighbours);
        let (mod_offset, mod_len) =
            compile_mods(&raw_node.mods, stat_lookup, tag_lookup, mods, tags);

        for opt in &raw_node.switch_options {
            let (opt_off, opt_len) = compile_mods(&opt.mods, stat_lookup, tag_lookup, mods, tags);
            switch_options.push(PassiveSwitchOption {
                node_id: raw_node.id,
                option_name: opt.name.clone(),
                mod_offset: opt_off,
                mod_len: opt_len,
            });
        }

        nodes.push(PassiveNode {
            id: raw_node.id,
            name: raw_node.name.clone(),
            node_type: PassiveNodeType::from_raw_str(&raw_node.node_type),
            ascendancy_id: raw_node
                .ascendancy_name
                .as_deref()
                .and_then(|name| ascendancy_lookup.get(name).copied()),
            is_attribute_node: raw_node.is_attribute_node,
            mod_offset,
            mod_len,
            adj_offset,
            adj_len,
            x: sanitize_float(raw_node.x),
            y: sanitize_float(raw_node.y),
        });
    }
    switch_options.sort_by(|a, b| {
        a.node_id
            .cmp(&b.node_id)
            .then_with(|| a.option_name.cmp(&b.option_name))
    });

    let mut dense_index: Vec<(u32, u32)> = nodes
        .iter()
        .enumerate()
        .filter_map(|(index, node)| {
            u32::try_from(index)
                .ok()
                .map(|dense_index| (node.id, dense_index))
        })
        .collect();
    dense_index.sort_unstable_by_key(|entry| entry.0);

    let attribute_pool = HighwayAttributePool {
        available_nodes: raw
            .nodes
            .iter()
            .filter(|node| node.is_attribute_node)
            .map(|node| node.id)
            .collect(),
        ..HighwayAttributePool::default()
    };

    PassiveGraph {
        nodes,
        adjacency,
        dense_index,
        classes,
        attribute_pool,
        switch_options,
    }
}

fn compile_skills(
    raw: &RawIrDump,
    stat_lookup: &FxHashMap<String, u16>,
    tag_lookup: &FxHashMap<String, u32>,
    mods: &mut Vec<CompiledMod>,
    tags: &mut Vec<Tag>,
) -> Vec<SkillIr> {
    raw.skills
        .iter()
        .map(|skill| {
            let (mod_offset, mod_len) =
                compile_mods(&skill.mods, stat_lookup, tag_lookup, mods, tags);
            let stat_sets = skill
                .stat_sets
                .iter()
                .map(|stat_set| {
                    let (set_mod_offset, set_mod_len) =
                        compile_mods(&stat_set.mods, stat_lookup, tag_lookup, mods, tags);
                    let levels = stat_set
                        .levels
                        .iter()
                        .map(|level| {
                            let (level_mod_offset, level_mod_len) =
                                compile_mods(&level.mods, stat_lookup, tag_lookup, mods, tags);
                            SkillLevelIr {
                                level: level.level,
                                req_level: level.req_level,
                                damage_multiplier: sanitize_float64(level.damage_multiplier),
                                mana_cost: sanitize_float(level.mana_cost),
                                spirit_cost: sanitize_float(level.spirit_cost),
                                reservation_multiplier: sanitize_float(
                                    level.reservation_multiplier,
                                ),
                                crit_chance: sanitize_float(level.crit_chance),
                                mana_multiplier: sanitize_float(level.mana_multiplier),
                                flat_phys_min: sanitize_float(level.flat_phys_min),
                                flat_phys_max: sanitize_float(level.flat_phys_max),
                                flat_chaos_min: sanitize_float(level.flat_chaos_min),
                                flat_chaos_max: sanitize_float(level.flat_chaos_max),
                                flat_fire_min: sanitize_float(level.flat_fire_min),
                                flat_fire_max: sanitize_float(level.flat_fire_max),
                                flat_cold_min: sanitize_float(level.flat_cold_min),
                                flat_cold_max: sanitize_float(level.flat_cold_max),
                                flat_lightning_min: sanitize_float(level.flat_lightning_min),
                                flat_lightning_max: sanitize_float(level.flat_lightning_max),
                                mod_offset: level_mod_offset,
                                mod_len: level_mod_len,
                            }
                        })
                        .collect();
                    let quality_stats = stat_set
                        .quality_stats
                        .iter()
                        .map(|q| {
                            let (q_offset, q_len) =
                                compile_mods(&q.mods, stat_lookup, tag_lookup, mods, tags);
                            QualityStatIr {
                                per_quality: sanitize_float(q.per_quality),
                                mod_offset: q_offset,
                                mod_len: q_len,
                                base_stat_values: q
                                    .base_stat_values
                                    .iter()
                                    .copied()
                                    .map(sanitize_float)
                                    .collect(),
                            }
                        })
                        .collect();
                    StatSetIr {
                        is_area: stat_set.is_area,
                        label: stat_set.label.clone(),
                        base_effectiveness: sanitize_float(stat_set.base_effectiveness),
                        crit_chance: sanitize_float(stat_set.crit_chance),
                        cast_time: sanitize_float(stat_set.cast_time),
                        attack_speed_multiplier: sanitize_float(stat_set.attack_speed_multiplier),
                        damage_effectiveness: sanitize_float(stat_set.damage_effectiveness),
                        cooldown: sanitize_float(stat_set.cooldown),
                        stored_uses: stat_set.stored_uses,
                        hit_time_multiplier: sanitize_float(stat_set.hit_time_multiplier),
                        min_channel_time: sanitize_float(stat_set.min_channel_time),
                        mana_cost: sanitize_float(stat_set.mana_cost),
                        spirit_cost: sanitize_float(stat_set.spirit_cost),
                        cannot_be_evaded: stat_set.cannot_be_evaded,
                        can_cull: stat_set.can_cull,
                        show_average: stat_set.show_average,
                        mod_offset: set_mod_offset,
                        mod_len: set_mod_len,
                        levels,
                        quality_stats,
                    }
                })
                .collect();
            SkillIr {
                id: skill.id.clone(),
                gem_id: skill.gem_id.clone(),
                variant_id: skill.variant_id.clone(),
                name: skill.name.clone(),
                is_support: skill.is_support,
                support_tier: skill.support_tier,
                is_lineage: skill.is_lineage,
                cannot_be_supported: skill.cannot_be_supported,
                is_trigger: skill.is_trigger,
                support_gems_only: skill.support_gems_only,
                hidden: skill.hidden,
                gem_families: skill.gem_families.clone(),
                tags: skill.tags.clone(),
                skill_types: skill.skill_types.clone(),
                require_skill_types: skill.require_skill_types.clone(),
                exclude_skill_types: skill.exclude_skill_types.clone(),
                weapon_types: skill.weapon_types.clone(),
                req_str: skill.req_str,
                req_dex: skill.req_dex,
                req_int: skill.req_int,
                mod_offset,
                mod_len,
                stat_sets,
            }
        })
        .collect()
}

fn compile_bases(
    raw: &RawIrDump,
    stat_lookup: &FxHashMap<String, u16>,
    tag_lookup: &FxHashMap<String, u32>,
    mods: &mut Vec<CompiledMod>,
    tags: &mut Vec<Tag>,
) -> Vec<BaseItemIr> {
    raw.bases
        .iter()
        .map(|base| {
            let (implicit_mod_offset, implicit_mod_len) =
                compile_mods(&base.implicit_mods, stat_lookup, tag_lookup, mods, tags);
            BaseItemIr {
                name: base.name.clone(),
                item_type: base.item_type.clone(),
                sub_type: base.sub_type.clone(),
                spawn_tags: base.spawn_tags.clone(),
                req_level: base.req_level,
                req_str: base.req_str,
                req_dex: base.req_dex,
                req_int: base.req_int,
                phys_min: sanitize_float(base.phys_min),
                phys_max: sanitize_float(base.phys_max),
                lightning_min: sanitize_float(base.lightning_min),
                lightning_max: sanitize_float(base.lightning_max),
                cold_min: sanitize_float(base.cold_min),
                cold_max: sanitize_float(base.cold_max),
                fire_min: sanitize_float(base.fire_min),
                fire_max: sanitize_float(base.fire_max),
                chaos_min: sanitize_float(base.chaos_min),
                chaos_max: sanitize_float(base.chaos_max),
                crit_base: sanitize_float64(base.crit_base),
                aps_base: sanitize_float64(base.aps_base),
                range: sanitize_float(base.range),
                armour: sanitize_float(base.armour),
                evasion: sanitize_float(base.evasion),
                energy_shield: sanitize_float(base.energy_shield),
                ward: sanitize_float(base.ward),
                block_chance: sanitize_float(base.block_chance),
                spirit: sanitize_float(base.spirit),
                consumable: base.consumable,
                implicit_mod_offset,
                implicit_mod_len,
            }
        })
        .collect()
}

fn compile_uniques(
    raw: &RawIrDump,
    stat_lookup: &FxHashMap<String, u16>,
    tag_lookup: &FxHashMap<String, u32>,
    mods: &mut Vec<CompiledMod>,
    tags: &mut Vec<Tag>,
) -> Vec<UniqueItemIr> {
    raw.uniques
        .iter()
        .map(|unique| {
            let (mod_offset, mod_len) =
                compile_mods(&unique.mods, stat_lookup, tag_lookup, mods, tags);
            UniqueItemIr {
                name: unique.name.clone(),
                base_name: unique.base_name.clone(),
                item_type: unique.item_type.clone(),
                mod_offset,
                mod_len,
            }
        })
        .collect()
}

fn compile_affixes(
    raw: &RawIrDump,
    stat_lookup: &FxHashMap<String, u16>,
    tag_lookup: &FxHashMap<String, u32>,
    mods: &mut Vec<CompiledMod>,
    tags: &mut Vec<Tag>,
) -> Vec<AffixIr> {
    raw.affixes
        .iter()
        .map(|affix| {
            let (mod_offset, mod_len) =
                compile_mods(&affix.mods, stat_lookup, tag_lookup, mods, tags);
            AffixIr {
                id: affix.id.clone(),
                affix_type: affix.affix_type.clone(),
                group: affix.group.clone(),
                level: affix.level,
                weight_keys: affix.weight_keys.clone(),
                spawn_weights: affix.spawn_weights.clone(),
                spawn_multipliers: affix.spawn_multipliers.clone(),
                canonical_lines: affix.canonical_lines.clone(),
                mod_offset,
                mod_len,
            }
        })
        .collect()
}

fn compile_runes(
    raw: &RawIrDump,
    stat_lookup: &FxHashMap<String, u16>,
    tag_lookup: &FxHashMap<String, u32>,
    mods: &mut Vec<CompiledMod>,
    tags: &mut Vec<Tag>,
) -> Vec<RuneIr> {
    raw.runes
        .iter()
        .map(|rune| {
            let (mod_offset, mod_len) =
                compile_mods(&rune.mods, stat_lookup, tag_lookup, mods, tags);
            let (bonded_mod_offset, bonded_mod_len) =
                compile_mods(&rune.bonded_mods, stat_lookup, tag_lookup, mods, tags);
            RuneIr {
                name: rune.name.clone(),
                slot_type: rune.slot_type.clone(),
                mod_offset,
                mod_len,
                bonded_mod_offset,
                bonded_mod_len,
            }
        })
        .collect()
}

fn visit_mods(raw: &RawIrDump, visitor: &mut impl FnMut(&RawMod)) {
    for node in &raw.nodes {
        for raw_mod in &node.mods {
            visitor(raw_mod);
        }
        for opt in &node.switch_options {
            for raw_mod in &opt.mods {
                visitor(raw_mod);
            }
        }
    }
    for skill in &raw.skills {
        for raw_mod in &skill.mods {
            visitor(raw_mod);
        }
        for stat_set in &skill.stat_sets {
            for raw_mod in &stat_set.mods {
                visitor(raw_mod);
            }
            for level in &stat_set.levels {
                for raw_mod in &level.mods {
                    visitor(raw_mod);
                }
            }
            for q in &stat_set.quality_stats {
                for raw_mod in &q.mods {
                    visitor(raw_mod);
                }
            }
        }
    }
    for base in &raw.bases {
        for raw_mod in &base.implicit_mods {
            visitor(raw_mod);
        }
    }
    for unique in &raw.uniques {
        for raw_mod in &unique.mods {
            visitor(raw_mod);
        }
    }
    for affix in &raw.affixes {
        for raw_mod in &affix.mods {
            visitor(raw_mod);
        }
    }
    for rune in &raw.runes {
        for raw_mod in &rune.mods {
            visitor(raw_mod);
        }
        for raw_mod in &rune.bonded_mods {
            visitor(raw_mod);
        }
    }
    for template in &raw.mod_templates {
        for raw_mod in &template.mods {
            visitor(raw_mod);
        }
    }
}

fn visit_tags(raw: &RawIrDump, visitor: &mut impl FnMut(&RawTag)) {
    visit_mods(raw, &mut |raw_mod| {
        for raw_tag in &raw_mod.tags {
            visitor(raw_tag);
        }
    });
}

/// Root object emitted by `extract_ir.lua`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RawIrDump {
    /// Path of Building data version.
    pub pob_version: String,
    /// Classes and ascendancies.
    pub classes: Vec<RawClass>,
    /// Passive tree nodes.
    pub nodes: Vec<RawNode>,
    /// Skills.
    pub skills: Vec<RawSkill>,
    /// Item bases.
    pub bases: Vec<RawBase>,
    /// Unique items.
    pub uniques: Vec<RawUnique>,
    /// Item affixes.
    pub affixes: Vec<RawAffix>,
    /// Runes and soul cores.
    pub runes: Vec<RawRune>,
    /// Patch-volatile constants.
    pub patch_constants: RawPatchConstants,
    /// Enemy ailment thresholds indexed by level minus one.
    pub ailment_thresholds: Vec<f64>,
    /// Verified mod text templates harvested by the extractor.
    #[serde(default)]
    pub mod_templates: Vec<RawModTemplate>,
    /// Skills granted by passive or ascendancy nodes.
    #[serde(default)]
    pub granted_skills: Vec<RawGrantedSkill>,
    /// Lines or tags the extractor could not represent.
    pub unparsed: Vec<RawUnparsed>,
}

/// A raw class entry.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RawClass {
    /// PoB2 class id.
    pub class_id: u32,
    /// Display name.
    pub name: String,
    /// Base strength.
    pub base_str: u16,
    /// Base dexterity.
    pub base_dex: u16,
    /// Base intelligence.
    pub base_int: u16,
    /// Class start node id.
    pub start_node_id: u32,
    /// Ascendancies.
    pub ascendancies: Vec<RawAscendancy>,
}

/// A raw ascendancy entry.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RawAscendancy {
    /// PoB2 ascendancy id.
    pub ascend_id: u32,
    /// Display name.
    pub name: String,
    /// Ascendancy start node id.
    pub start_node_id: u32,
}

/// A class/ascendancy switch variant on a raw passive node.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RawNodeSwitchOption {
    /// Class or ascendancy name.
    pub name: String,
    /// Replacement mods.
    pub mods: Vec<RawMod>,
}

/// A raw passive node.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RawNode {
    /// PoB2 node id.
    pub id: u32,
    /// Display name.
    pub name: String,
    /// `Small`, `Notable`, `Keystone`, `JewelSocket`, `ClassStart`,
    /// `Ascendancy`, `AscendancyStart`, or `Mastery`.
    pub node_type: String,
    /// Owning ascendancy, if any.
    pub ascendancy_name: Option<String>,
    /// Whether this is an attribute node.
    pub is_attribute_node: bool,
    /// Horizontal tree coordinate.
    pub x: f32,
    /// Vertical tree coordinate.
    pub y: f32,
    /// Symmetric neighbour ids.
    pub neighbors: Vec<u32>,
    /// Class/ascendancy switch options.
    pub switch_options: Vec<RawNodeSwitchOption>,
    /// Parsed mods.
    pub mods: Vec<RawMod>,
}

/// A raw skill entry.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RawSkill {
    /// Internal id.
    pub id: String,
    /// Gem id (`gameId`).
    pub gem_id: String,
    /// Variant id (`variantId`).
    pub variant_id: String,
    /// Display name.
    pub name: String,
    /// Whether this is a support gem.
    pub is_support: bool,
    /// Support tier.
    pub support_tier: u16,
    /// Whether this is a lineage support.
    pub is_lineage: bool,
    /// Whether this active skill cannot be supported.
    pub cannot_be_supported: bool,
    /// Whether this support triggers another skill.
    pub is_trigger: bool,
    /// Whether this support only applies to skill gems.
    pub support_gems_only: bool,
    /// Whether this skill/support is hidden, item-granted, or tree-granted.
    pub hidden: bool,
    /// Mutually exclusive gem families.
    pub gem_families: Vec<String>,
    /// Skill tags.
    pub tags: Vec<String>,
    /// PoB2 skill type ids.
    pub skill_types: Vec<u16>,
    /// Required skill type expression.
    pub require_skill_types: Vec<u16>,
    /// Excluded skill type expression.
    pub exclude_skill_types: Vec<u16>,
    /// Required weapon types.
    pub weapon_types: Vec<String>,
    /// Base strength requirement of the gem.
    pub req_str: u16,
    /// Base dexterity requirement of the gem.
    pub req_dex: u16,
    /// Base intelligence requirement of the gem.
    pub req_int: u16,
    /// Stat sets.
    pub stat_sets: Vec<RawStatSet>,
    /// Skill mods.
    pub mods: Vec<RawMod>,
}

/// A raw skill stat set.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RawStatSet {
    /// Label.
    pub label: String,
    /// Base effect effectiveness.
    pub base_effectiveness: f32,
    /// Critical strike chance.
    pub crit_chance: f32,
    /// Cast time.
    pub cast_time: f32,
    /// Attack speed multiplier.
    pub attack_speed_multiplier: f32,
    /// Damage effectiveness.
    pub damage_effectiveness: f32,
    /// Cooldown.
    pub cooldown: f32,
    /// Stored cooldown uses.
    pub stored_uses: u16,
    /// Hit time multiplier.
    pub hit_time_multiplier: f32,
    /// Minimum channel time in seconds.
    pub min_channel_time: f32,
    /// Mana cost.
    pub mana_cost: f32,
    /// Spirit cost.
    pub spirit_cost: f32,
    /// Whether the stat set deals area damage.
    pub is_area: bool,
    /// Whether the skill always hits.
    pub cannot_be_evaded: bool,
    /// Whether the skill can cull enemies.
    pub can_cull: bool,
    /// Whether the skill displays average damage.
    pub show_average: bool,
    /// Per-level rows.
    pub levels: Vec<RawSkillLevel>,
    /// Quality stats.
    pub quality_stats: Vec<RawQualityStat>,
    /// Stat set mods.
    pub mods: Vec<RawMod>,
}

/// A raw per-quality stat entry.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RawQualityStat {
    /// Value per 1% quality.
    pub per_quality: f32,
    /// Unit mods.
    pub mods: Vec<RawMod>,
    /// Base stat values if overlapping a `MORE` stat.
    pub base_stat_values: Vec<f32>,
}

/// A raw skill level row.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RawSkillLevel {
    /// Gem level.
    pub level: u16,
    /// Required character level.
    pub req_level: u16,
    /// Damage multiplier.
    pub damage_multiplier: f64,
    /// Mana cost.
    pub mana_cost: f32,
    /// Spirit reservation.
    pub spirit_cost: f32,
    /// Support reservation multiplier.
    pub reservation_multiplier: f32,
    /// Critical strike chance.
    pub crit_chance: f32,
    /// Support mana-cost multiplier at this level (100 = no change).
    pub mana_multiplier: f32,
    /// Minimum physical damage.
    pub flat_phys_min: f32,
    /// Maximum physical damage.
    pub flat_phys_max: f32,
    /// Minimum chaos damage.
    pub flat_chaos_min: f32,
    /// Maximum chaos damage.
    pub flat_chaos_max: f32,
    /// Minimum fire damage.
    pub flat_fire_min: f32,
    /// Maximum fire damage.
    pub flat_fire_max: f32,
    /// Minimum cold damage.
    pub flat_cold_min: f32,
    /// Maximum cold damage.
    pub flat_cold_max: f32,
    /// Minimum lightning damage.
    pub flat_lightning_min: f32,
    /// Maximum lightning damage.
    pub flat_lightning_max: f32,
    /// Level mods.
    pub mods: Vec<RawMod>,
}

/// A raw item base.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RawBase {
    /// Display name.
    pub name: String,
    /// Item class.
    pub item_type: String,
    /// Subtype.
    pub sub_type: String,
    /// PoB2 base spawn tags.
    pub spawn_tags: Vec<String>,
    /// Required level.
    pub req_level: u16,
    /// Required strength.
    pub req_str: u16,
    /// Required dexterity.
    pub req_dex: u16,
    /// Required intelligence.
    pub req_int: u16,
    /// Minimum physical damage.
    pub phys_min: f32,
    /// Maximum physical damage.
    pub phys_max: f32,
    /// Minimum lightning damage.
    pub lightning_min: f32,
    /// Maximum lightning damage.
    pub lightning_max: f32,
    /// Minimum cold damage.
    pub cold_min: f32,
    /// Maximum cold damage.
    pub cold_max: f32,
    /// Minimum fire damage.
    pub fire_min: f32,
    /// Maximum fire damage.
    pub fire_max: f32,
    /// Minimum chaos damage.
    pub chaos_min: f32,
    /// Maximum chaos damage.
    pub chaos_max: f32,
    /// Base critical strike chance.
    pub crit_base: f64,
    /// Base attacks per second.
    pub aps_base: f64,
    /// Weapon range.
    pub range: f32,
    /// Base armour.
    pub armour: f32,
    /// Base evasion.
    pub evasion: f32,
    /// Base energy shield.
    pub energy_shield: f32,
    /// Base runic ward.
    pub ward: f32,
    /// Base block chance.
    pub block_chance: f32,
    /// Base spirit.
    pub spirit: f32,
    /// PoB2 base flask or charm properties, if applicable.
    pub consumable: Option<ConsumableIr>,
    /// Implicit mods.
    pub implicit_mods: Vec<RawMod>,
}

/// A raw unique item.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RawUnique {
    /// Unique name.
    pub name: String,
    /// Base item name.
    pub base_name: String,
    /// Item class.
    pub item_type: String,
    /// Mods.
    pub mods: Vec<RawMod>,
}

/// A raw affix.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RawAffix {
    /// Affix id.
    pub id: String,
    /// `Prefix`, `Suffix`, `Corrupted`, or `Other`.
    pub affix_type: String,
    /// Affix group.
    pub group: String,
    /// Item level.
    pub level: u16,
    /// Weight keys.
    pub weight_keys: Vec<String>,
    /// Ordered PoB2 spawn weights.
    pub spawn_weights: Vec<(String, f64)>,
    /// Ordered PoB2 spawn weight percentages.
    pub spawn_multipliers: Vec<(String, f64)>,
    /// Canonical rolled text and the number of consecutive mods per line.
    pub canonical_lines: Vec<(String, u16)>,
    /// Mods.
    pub mods: Vec<RawMod>,
}

/// A raw rune or soul core.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RawRune {
    /// Name.
    pub name: String,
    /// Slot type.
    pub slot_type: String,
    /// Mods.
    pub mods: Vec<RawMod>,
    /// Mods unlocked when the rune is bonded.
    pub bonded_mods: Vec<RawMod>,
}

/// A raw parsed modifier.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RawMod {
    /// PoB2 stat name.
    pub name: String,
    /// `BASE`, `INC`, `MORE`, `OVERRIDE`, `FLAG`, `LIST`, `MAX`, or `MIN`.
    pub mod_type: String,
    /// Numeric value.
    pub value: f32,
    /// Required mod flags.
    pub flags: u64,
    /// Keyword flags.
    pub keyword_flags: u64,
    /// Tags.
    pub tags: Vec<RawTag>,
}

/// A raw verified mod text template from the extractor.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RawModTemplate {
    /// Canonical line text with `{}` placeholders.
    pub text: String,
    /// Placeholder formatting metadata.
    pub values: Vec<RawTemplatePlaceholder>,
    /// Mods covered by the template.
    pub mods: Vec<RawMod>,
    /// Whether the source affix is a prefix.
    pub is_prefix: bool,
    /// PoB statOrder of the source affix.
    pub sort_order: u32,
    /// Extractor source kind (`affix`, `unique`, `rune`, ...).
    pub source_kind: String,
}

/// Raw placeholder formatting metadata.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(default)]
pub struct RawTemplatePlaceholder {
    /// Fractional digits.
    pub decimals: u8,
    /// RED/LESS negate form.
    pub negate: bool,
}

/// A raw tag on a modifier.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RawTag {
    /// Tag kind.
    pub tag_type: String,
    /// Primary interned string (usually a condition or stat name).
    pub var: String,
    /// Optional multiplier variable name supplying the limit.
    pub limit_var: String,
    /// Whether the condition is negated.
    pub neg: bool,
    /// Divisor.
    pub div: f32,
    /// Limit.
    pub limit: f32,
    /// Threshold.
    pub threshold: f32,
    /// Flag mask for `ModFlagOr`.
    pub flags: u64,
    /// Skill type id.
    pub skill_type: u16,
    /// Weapon set number.
    pub weapon_set: u8,
    /// Actor name for actor conditions.
    pub actor: String,
    /// Effect type for global effects.
    pub effect_type: String,
}

/// A raw unparsed line or tag.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct RawUnparsed {
    /// Source category, for example `node`, `base`, or `skill`.
    pub source_kind: String,
    /// Source identifier.
    pub source_id: String,
    /// Original line.
    pub line: String,
    /// Why it could not be represented.
    pub reason: String,
}

#[cfg(test)]
mod tests {
    use super::{GameIr, RawIrDump};
    use crate::graph::PassiveNodeType;
    use crate::mod_types::{ModType, Tag};
    use crate::stat_ids::StatId;

    const SYNTHETIC_JSON: &str = r#"
    {
      "pob_version": "0_5",
      "classes": [
        {
          "class_id": 2,
          "name": "Ranger",
          "base_str": 7,
          "base_dex": 15,
          "base_int": 7,
          "start_node_id": 1,
          "ascendancies": [
            {"ascend_id": 3, "name": "Deadeye", "start_node_id": 2}
          ]
        }
      ],
      "nodes": [
        {
          "id": 1,
          "name": "Ranger Start",
          "node_type": "ClassStart",
          "ascendancy_name": null,
          "is_attribute_node": false,
          "neighbors": [10],
          "mods": []
        },
        {
          "id": 2,
          "name": "Deadeye Start",
          "node_type": "AscendancyStart",
          "ascendancy_name": "Deadeye",
          "is_attribute_node": false,
          "neighbors": [10],
          "mods": []
        },
        {
          "id": 10,
          "name": "Custom Notable",
          "node_type": "Notable",
          "ascendancy_name": null,
          "is_attribute_node": false,
          "neighbors": [1, 2, 11],
          "mods": [
            {
              "name": "ZzzSyntheticStat",
              "mod_type": "INC",
              "value": 25.0,
              "flags": 1,
              "keyword_flags": 16,
              "tags": [
                {"tag_type": "Condition", "var": "enemy_near", "neg": false},
                {"tag_type": "StatThreshold", "var": "Life", "threshold": 500.0}
              ]
            }
          ]
        },
        {
          "id": 11,
          "name": "Disconnected Jewel",
          "node_type": "JewelSocket",
          "is_attribute_node": false,
          "neighbors": [],
          "mods": []
        }
      ],
      "skills": [
        {
          "id": "IceStrike",
          "gem_id": "Metadata/Items/Gems/SkillGemIceStrike",
          "name": "Ice Strike",
          "is_support": false,
          "support_tier": 0,
          "is_lineage": false,
          "tags": ["Attack", "Melee"],
          "skill_types": [1, 20],
          "weapon_types": ["Quarterstaff"],
          "stat_sets": [
            {
              "label": "Ice Strike",
              "base_effectiveness": 1.0,
              "crit_chance": 8.0,
              "cast_time": 0.8,
              "attack_speed_multiplier": 1.0,
              "damage_effectiveness": 1.0,
              "cooldown": 0.0,
              "mana_cost": 6.0,
              "spirit_cost": 0.0,
              "levels": [
                {
                  "level": 1,
                  "req_level": 1,
                  "damage_multiplier": 1.0,
                  "mana_cost": 6.0,
                  "crit_chance": 8.0,
                  "flat_phys_min": 1.0,
                  "flat_phys_max": 3.0,
                  "flat_chaos_min": 0.0,
                  "flat_chaos_max": 0.0,
                  "flat_fire_min": 0.0,
                  "flat_fire_max": 0.0,
                  "flat_cold_min": 4.0,
                  "flat_cold_max": 7.0,
                  "flat_lightning_min": 0.0,
                  "flat_lightning_max": 0.0,
                  "mods": []
                }
              ],
              "mods": []
            }
          ],
          "mods": []
        }
      ],
      "bases": [
        {
          "name": "Sturdy Quarterstaff",
          "item_type": "Quarterstaff",
          "sub_type": "Quarterstaff",
          "req_level": 12,
          "req_str": 0,
          "req_dex": 30,
          "req_int": 0,
          "phys_min": 10.0,
          "phys_max": 20.0,
          "crit_base": 5.0,
          "aps_base": 1.5,
          "range": 1.3,
          "armour": 0.0,
          "evasion": 0.0,
          "energy_shield": 0.0,
          "block_chance": 0.0,
          "spirit": 0.0,
          "implicit_mods": [
            {"name": "FireResist", "mod_type": "BASE", "value": 10.0, "flags": 0, "keyword_flags": 0, "tags": []}
          ]
        }
      ],
      "uniques": [
        {
          "name": "Test Unique",
          "base_name": "Sturdy Quarterstaff",
          "item_type": "Quarterstaff",
          "mods": [
            {"name": "AttackSpeed", "mod_type": "INC", "value": 10.0, "flags": 0, "keyword_flags": 0, "tags": []}
          ]
        }
      ],
      "affixes": [
        {
          "id": "TestPrefix1",
          "affix_type": "Prefix",
          "group": "Test",
          "level": 10,
          "weight_keys": ["weapon"],
          "mods": [
            {"name": "PhysicalDamage", "mod_type": "INC", "value": 20.0, "flags": 0, "keyword_flags": 0, "tags": []}
          ]
        }
      ],
      "runes": [
        {
          "name": "Test Rune",
          "slot_type": "SoulCore",
          "mods": [
            {"name": "Life", "mod_type": "BASE", "value": 15.0, "flags": 0, "keyword_flags": 0, "tags": []}
          ]
        }
      ],
      "unparsed": [
        {"source_kind": "node", "source_id": "10", "line": "unsupported line", "reason": "parse_failed"}
      ]
    }
    "#;

    #[test]
    fn compiles_synthetic_raw_dump() {
        let raw: RawIrDump = serde_json::from_str(SYNTHETIC_JSON).expect("synthetic JSON parses");
        let (ir, stats) = GameIr::compile_with_stats(&raw);

        assert_eq!(ir.pob_version, "0_5");
        assert_eq!(stats.classes, 1);
        assert_eq!(stats.ascendancies, 1);
        assert_eq!(stats.nodes, 4);
        assert_eq!(stats.skills, 1);
        assert_eq!(stats.bases, 1);
        assert_eq!(stats.uniques, 1);
        assert_eq!(stats.affixes, 1);
        assert_eq!(stats.runes, 1);
        assert_eq!(stats.unparsed, 1);
        assert_eq!(stats.mods, 5);
        assert_eq!(stats.tags, 2);

        assert_eq!(ir.stat_names.first().map(String::as_str), Some("Unknown"));
        assert_eq!(ir.stat_id_of("Life"), Some(StatId::Life.as_u16()));
        let custom = ir
            .stat_id_of("ZzzSyntheticStat")
            .expect("custom stat is discovered");
        assert_eq!(ir.stat_name(custom), "ZzzSyntheticStat");

        let node = ir.passive_graph.node(10).expect("node exists");
        assert_eq!(node.node_type, PassiveNodeType::Notable);
        assert_eq!(ir.passive_graph.neighbours(10), &[1, 2, 11]);
        assert_eq!(
            ir.passive_graph.node(2).and_then(|node| node.ascendancy_id),
            Some(3)
        );
        assert_eq!(ir.passive_graph.shortest_path(1, 11), Some(vec![1, 10, 11]));
        assert!(!ir.passive_graph.is_connected(1, &[11]));

        let compiled = ir.mods[node.mod_offset as usize];
        assert_eq!(ir.stat_name(compiled.stat), "ZzzSyntheticStat");
        assert_eq!(compiled.mod_type, ModType::Inc);
        assert_eq!(compiled.value, 25.0);
        assert_eq!(compiled.flags, 1);
        assert_eq!(compiled.keyword_flags, 16);

        let tags = ir.tags_for(&compiled);
        assert_eq!(tags.len(), 2);
        assert!(matches!(tags[0], Tag::Condition { neg: false, .. }));
        assert!(matches!(
            tags[1],
            Tag::StatThreshold {
                stat,
                threshold: 500.0,
                neg: false
            } if stat == StatId::Life.as_u16()
        ));
        assert!(ir.tag_strings.iter().any(|value| value == "enemy_near"));
    }

    #[test]
    fn raw_defaults_are_resilient() {
        let raw: RawIrDump = serde_json::from_str("{}").expect("empty object parses");
        let ir = GameIr::compile(&raw);
        assert_eq!(
            ir.stat_names.len(),
            1 + crate::stat_ids::baseline_stat_names().len()
        );
        assert!(ir.stat_names.iter().any(|name| name == "Life"));
        assert!(ir.passive_graph.nodes.is_empty());
        assert!(ir.mods.is_empty());
    }

    #[test]
    fn non_finite_values_are_sanitized() {
        let mut raw = RawIrDump::default();
        raw.runes.push(super::RawRune {
            name: String::from("odd"),
            slot_type: String::new(),
            mods: vec![super::RawMod {
                name: String::from("Life"),
                mod_type: String::from("BASE"),
                value: f32::NAN,
                ..super::RawMod::default()
            }],
            bonded_mods: Vec::new(),
        });
        let ir = GameIr::compile(&raw);
        assert_eq!(ir.mods[0].value, 0.0);
    }

    #[test]
    fn granted_skill_source_resolves_item_level_tiers() {
        use super::{GrantedSkillSource, effective_gem_level_for_item_level};

        assert_eq!(effective_gem_level_for_item_level(1), 1);
        assert_eq!(effective_gem_level_for_item_level(10), 2);
        assert_eq!(effective_gem_level_for_item_level(50), 8);
        assert_eq!(effective_gem_level_for_item_level(82), 14);
        assert_eq!(effective_gem_level_for_item_level(100), 20);
        assert_eq!(GrantedSkillSource::UncutGem.effective_level(17), 17);
        assert_eq!(
            GrantedSkillSource::AscendancyGranted.effective_level(12),
            12
        );
        assert_eq!(
            GrantedSkillSource::ItemGranted { item_level: 85 }.effective_level(1),
            15
        );
    }

    #[test]
    fn patch_constants_and_bonded_runes_compile() {
        let mut raw = RawIrDump::default();
        raw.patch_constants.poison_base_duration_s = Some(2.5);
        raw.patch_constants.impale_max_stacks = Some(15);
        raw.runes.push(super::RawRune {
            name: String::from("Fire Rune"),
            slot_type: String::from("weapon"),
            mods: vec![super::RawMod {
                name: String::from("FireMin"),
                mod_type: String::from("BASE"),
                value: 7.0,
                ..super::RawMod::default()
            }],
            bonded_mods: vec![super::RawMod {
                name: String::from("Life"),
                mod_type: String::from("BASE"),
                value: 20.0,
                ..super::RawMod::default()
            }],
        });
        let ir = GameIr::compile(&raw);
        assert_eq!(ir.patch_constants.poison_base_duration_s, 2.5);
        assert_eq!(ir.patch_constants.impale_max_stacks, 15);
        assert_eq!(ir.runes.len(), 1);
        assert_eq!(ir.runes[0].mod_len, 1);
        assert_eq!(ir.runes[0].bonded_mod_len, 1);
        let bonded = ir.mods[ir.runes[0].bonded_mod_offset as usize];
        assert_eq!(ir.stat_name(bonded.stat), "Life");
        assert_eq!(bonded.value, 20.0);
    }
}
