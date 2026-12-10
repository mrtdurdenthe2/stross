//! Owned calculator input model.

use pob_ir::{CompiledMod, DisconnectedAllocations, GrantedSkillSource, HighwayAttributePool};

use crate::weapon::{DualWieldMode, EquipmentSet};

/// Maximum number of equipped utility charms in PoE 2.
pub const MAX_CHARMS: usize = 6;

/// Enemy configuration defaults mirroring PoB2's level 82 boss baseline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnemyConfig {
    /// Enemy level.
    pub enemy_level: u32,
    /// Enemy armour.
    pub enemy_armour: f32,
    /// Enemy evasion.
    pub enemy_evasion: f32,
    /// Enemy accuracy (PoB2 `monsterAccuracyTable[82]`).
    pub enemy_accuracy: f32,
    /// Enemy fire resistance.
    pub enemy_fire_res: f32,
    /// Enemy cold resistance.
    pub enemy_cold_res: f32,
    /// Enemy lightning resistance.
    pub enemy_lightning_res: f32,
    /// Enemy chaos resistance.
    pub enemy_chaos_res: f32,
    /// Enemy physical damage per hit.
    pub enemy_phys_dmg: f32,
    /// Enemy elemental damage per element.
    pub enemy_ele_dmg: f32,
    /// Enemy chaos damage per hit.
    pub enemy_chaos_dmg: f32,
    /// Enemy elemental penetration (default 3%).
    pub enemy_ele_pen: f32,
    /// Enemy chaos penetration.
    pub enemy_chaos_pen: f32,
    /// Distance to enemy in game units (10 units = 1 metre).
    pub enemy_distance: f32,
    /// Enemy critical strike chance.
    pub enemy_crit_chance: f32,
    /// Enemy critical strike damage bonus.
    pub enemy_crit_dmg: f32,
    /// Whether the configured enemy is a unique boss.
    pub enemy_is_unique: bool,
}

impl Default for EnemyConfig {
    fn default() -> Self {
        Self {
            enemy_level: 82,
            enemy_armour: 8063.0,
            enemy_evasion: 1175.0,
            enemy_accuracy: 2114.0,
            enemy_fire_res: 50.0,
            enemy_cold_res: 50.0,
            enemy_lightning_res: 50.0,
            enemy_chaos_res: 0.0,
            enemy_phys_dmg: 965.0,
            enemy_ele_dmg: 965.0,
            enemy_chaos_dmg: 386.0,
            enemy_ele_pen: 3.0,
            enemy_chaos_pen: 0.0,
            enemy_distance: 20.0,
            enemy_crit_chance: 5.0,
            enemy_crit_dmg: 30.0,
            enemy_is_unique: true,
        }
    }
}

/// One support gem socketed into the main skill.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SupportGemInput {
    /// Skill or gem id looked up in the IR.
    pub skill_id: String,
    /// Gem level.
    pub level: u16,
    /// Gem quality.
    pub quality: u8,
}

impl SupportGemInput {
    /// Construct a support gem input.
    #[must_use]
    pub fn new(skill_id: impl Into<String>, level: u16) -> Self {
        Self {
            skill_id: skill_id.into(),
            level,
            quality: 0,
        }
    }
}

/// The active main skill.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ActiveSkillInput {
    /// Skill id or display name looked up in the IR.
    pub skill_id: String,
    /// Gem level (used directly for uncut and ascendancy-granted skills).
    pub level: u16,
    /// Gem quality.
    pub quality: u8,
    /// Stat-set index.
    pub stat_set_idx: usize,
    /// Dual-wield strike mode.
    pub dual_wield_mode: DualWieldMode,
    /// Where the skill is granted from (uncut gem, item-granted, or ascendancy).
    pub source: GrantedSkillSource,
    /// Enabled supports.
    pub supports: Vec<SupportGemInput>,
}

impl ActiveSkillInput {
    /// Construct a main skill input.
    #[must_use]
    pub fn new(skill_id: impl Into<String>, level: u16) -> Self {
        Self {
            skill_id: skill_id.into(),
            level,
            quality: 0,
            stat_set_idx: 0,
            dual_wield_mode: DualWieldMode::Alternating,
            source: GrantedSkillSource::UncutGem,
            supports: Vec::new(),
        }
    }

    /// Return the effective gem level after resolving [`Self::source`].
    #[must_use]
    pub fn effective_level(&self) -> u16 {
        self.source.effective_level(self.level)
    }

    /// Set the granted skill source.
    #[must_use]
    pub fn with_source(mut self, source: GrantedSkillSource) -> Self {
        self.source = source;
        self
    }

    /// Add a support gem.
    #[must_use]
    pub fn with_support(mut self, support: SupportGemInput) -> Self {
        self.supports.push(support);
        self
    }
}

/// An equipped utility charm (up to [`MAX_CHARMS`] slots).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CharmInput {
    /// Charm base or unique name.
    pub name: String,
    /// Whether the charm's active effect is enabled during evaluation.
    pub active: bool,
    /// Modifiers granted while the charm is active.
    pub mods: Vec<CompiledMod>,
    /// Charges consumed per trigger.
    pub charges_used: u16,
    /// Maximum charge capacity.
    pub max_charges: u16,
    /// Base duration in seconds.
    pub duration_s: f64,
}

/// Kind of PoE 2 flask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlaskKind {
    /// Life recovery flask.
    #[default]
    Life,
    /// Mana recovery flask.
    Mana,
}

/// An equipped Life or Mana flask.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FlaskInput {
    /// Flask name.
    pub name: String,
    /// Life or Mana flask.
    pub kind: FlaskKind,
    /// Whether the flask effect is active during evaluation.
    pub active: bool,
    /// Total life or mana recovered over the duration.
    pub recovery_amount: f64,
    /// Duration in seconds.
    pub duration_s: f64,
    /// Fraction of recovery applied immediately (0.0..=1.0).
    pub instant_fraction: f64,
    /// Maximum flask charge capacity (0.0 = unknown/not tracked).
    pub max_charges: f64,
    /// Charges consumed per flask use (0.0 = not tracked).
    pub charges_per_use: f64,
    /// Passive charge generation per second while equipped (mana flasks feed
    /// flask-charge-consuming skills such as Concoctions).
    pub charges_per_s: f64,
    /// Additional modifiers granted while active.
    pub mods: Vec<CompiledMod>,
}

impl FlaskInput {
    /// Sustained recovery per second contributed while this flask is active.
    #[must_use]
    pub fn recovery_per_sec(&self) -> f64 {
        if !self.active || self.recovery_amount <= 0.0 {
            return 0.0;
        }
        let duration = self.duration_s.max(0.1);
        self.recovery_amount / duration
    }
}

/// A jewel socketed into a passive-tree jewel socket node.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SocketedJewel {
    /// Passive node id of the jewel socket this jewel occupies.
    pub node_id: u32,
    /// Jewel display name (rare/unique name line).
    pub name: String,
    /// Jewel base name (`Sapphire`, `Ruby`, `Emerald`, `Diamond`,
    /// `Time-Lost Sapphire`, ...).
    pub base_name: String,
    /// Unconditional (global) modifiers granted by the jewel.
    pub mods: Vec<CompiledMod>,
    /// Modifiers granted to each allocated Small passive within [`Self::radius`]
    /// (radius jewels such as Time-Lost Sapphire).
    pub radius_small_mods: Vec<CompiledMod>,
    /// Modifiers granted to each allocated Notable passive within [`Self::radius`].
    pub radius_notable_mods: Vec<CompiledMod>,
    /// Radius in passive-tree coordinate units (0 disables radius effects).
    pub radius: f32,
}

/// A persistent Spirit-reserving buff/aura bound to weapon set 1, 2, or both.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PersistentSpiritSkill {
    /// Skill id or label.
    pub skill_id: String,
    /// Spirit reserved while active.
    pub spirit_cost: f64,
    /// Whether this persistent skill is enabled in weapon set 1.
    pub active_in_ws1: bool,
    /// Whether this persistent skill is enabled in weapon set 2.
    pub active_in_ws2: bool,
    /// Modifiers granted while enabled in the active weapon set.
    pub mods: Vec<CompiledMod>,
}

/// Campaign quest rewards applied to the character.
///
/// PoB2 enables every fixed campaign reward by default. Optional side-quest
/// choices default to "Nothing" in PoB2 as well, so they are not modelled here
/// until the calculator can represent that choice explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuestRewards {
    /// Apply the fixed stat rewards from completing the campaign.
    pub campaign: bool,
}

impl QuestRewards {
    /// Apply the fixed campaign rewards (PoB2's default).
    #[must_use]
    pub const fn campaign() -> Self {
        Self { campaign: true }
    }

    /// Apply no quest rewards.
    #[must_use]
    pub const fn none() -> Self {
        Self { campaign: false }
    }
}

impl Default for QuestRewards {
    fn default() -> Self {
        Self::campaign()
    }
}

/// Conditions explicitly earned by the equipped build.
///
/// The calculator never enables a condition that was not requested here or
/// produced by an equipped skill/passive/unique. This prevents the optimizer
/// from inventing buffs to inflate DPS.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EarnedConditions {
    /// Condition names, matched against the IR's interned tag strings.
    pub conditions: Vec<String>,
    /// Whether the build generates and uses Power Charges (`false` by default).
    pub use_power_charges: bool,
    /// Whether the build generates and uses Frenzy Charges (`false` by default).
    pub use_frenzy_charges: bool,
    /// Whether the build generates and uses Endurance Charges (`false` by default).
    pub use_endurance_charges: bool,
    /// Optional explicit Power Charge count override when `use_power_charges` is true.
    pub power_charges_override: Option<u32>,
    /// Optional explicit Frenzy Charge count override when `use_frenzy_charges` is true.
    pub frenzy_charges_override: Option<u32>,
    /// Optional explicit Endurance Charge count override when `use_endurance_charges` is true.
    pub endurance_charges_override: Option<u32>,
    /// Whether an Elemental Infusion was consumed recently (`false` by default).
    pub infusion_consumed_recently: bool,
    /// Optional explicit Wind Dancer stage count (`None` -> 0 stages by default).
    pub wind_dancer_stacks: Option<u32>,
}

impl EarnedConditions {
    /// Construct an empty set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a condition.
    pub fn insert(&mut self, condition: impl Into<String>) {
        self.conditions.push(condition.into());
    }

    /// Add a condition and return `self`.
    #[must_use]
    pub fn with(mut self, condition: impl Into<String>) -> Self {
        self.insert(condition);
        self
    }

    /// Whether a condition was requested.
    #[must_use]
    pub fn contains(&self, condition: &str) -> bool {
        self.conditions
            .iter()
            .any(|candidate| candidate == condition)
    }
}

/// Complete calculator input.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CalcBuildInput {
    /// Character level (1-100).
    pub level: u32,
    /// PoB2 class id.
    pub class_id: u32,
    /// PoB2 ascendancy id.
    pub ascendancy_id: u32,
    /// Passive nodes shared by both weapon sets.
    pub shared_nodes: Vec<u32>,
    /// Passive nodes only active with weapon set 1.
    pub weapon_set1_nodes: Vec<u32>,
    /// Passive nodes only active with weapon set 2.
    pub weapon_set2_nodes: Vec<u32>,
    /// Ascendancy subtree node ids allocated for `(class_id, ascendancy_id)`.
    pub ascendancy_nodes: Vec<u32>,
    /// Flexible `+5 STR/DEX/INT` highway attribute node assignments.
    pub attribute_pool: HighwayAttributePool,
    /// Disconnected allocations (anoints, From Nothing, Controlled Metamorphosis, Megalomaniac).
    pub disconnected_allocations: DisconnectedAllocations,
    /// Active weapon set (1 or 2).
    pub active_weapon_set: u8,
    /// Equipped items.
    pub items: EquipmentSet,
    /// Equipped utility charms (at most [`MAX_CHARMS`]).
    pub charms: Vec<CharmInput>,
    /// Equipped life/mana flasks.
    pub flasks: Vec<FlaskInput>,
    /// Jewels socketed into allocated passive-tree jewel socket nodes.
    pub jewels: Vec<SocketedJewel>,
    /// Persistent Spirit-reserving skills across weapon sets 1 and 2.
    pub persistent_spirit_skills: Vec<PersistentSpiritSkill>,
    /// Main skill.
    pub main_skill: ActiveSkillInput,
    /// Auxiliary active/buff/herald/curse/mark skills (Spirit buffs, Charge Regulation, Curses, Marks).
    pub auxiliary_skills: Vec<ActiveSkillInput>,
    /// Enemy configuration.
    pub enemy_config: EnemyConfig,
    /// Campaign quest rewards.
    pub quest_rewards: QuestRewards,
    /// Explicitly earned conditions.
    pub earned_conditions: EarnedConditions,
}

impl CalcBuildInput {
    /// Construct a minimal input with PoB2's default enemy configuration.
    #[must_use]
    pub fn new(level: u32, class_id: u32) -> Self {
        Self {
            level,
            class_id,
            enemy_config: EnemyConfig::default(),
            active_weapon_set: 1,
            ..Self::default()
        }
    }

    /// Return the clamped character level.
    #[must_use]
    pub fn effective_level(&self) -> u32 {
        self.level.clamp(1, 100)
    }

    /// Return the active weapon set as 1 or 2.
    #[must_use]
    pub fn effective_weapon_set(&self) -> u8 {
        if self.active_weapon_set == 2 { 2 } else { 1 }
    }

    /// Return the passive node ids active for a weapon set (including ascendancy nodes).
    #[must_use]
    pub fn nodes_for_set(&self, set: u8) -> Vec<u32> {
        let mut nodes = self.shared_nodes.clone();
        let set_nodes = if set == 2 {
            &self.weapon_set2_nodes
        } else {
            &self.weapon_set1_nodes
        };
        for &node_id in set_nodes {
            if !nodes.contains(&node_id) {
                nodes.push(node_id);
            }
        }
        for &node_id in &self.ascendancy_nodes {
            if !nodes.contains(&node_id) {
                nodes.push(node_id);
            }
        }
        nodes
    }
}

#[cfg(test)]
mod tests {
    use super::{CalcBuildInput, EarnedConditions, EnemyConfig};

    #[test]
    fn enemy_defaults_match_the_level_82_baseline() {
        let enemy = EnemyConfig::default();
        assert_eq!(enemy.enemy_level, 82);
        assert_eq!(enemy.enemy_armour, 8063.0);
        assert_eq!(enemy.enemy_evasion, 1175.0);
        assert_eq!(enemy.enemy_fire_res, 50.0);
        assert_eq!(enemy.enemy_distance, 20.0);
    }

    #[test]
    fn conditions_are_opt_in() {
        let conditions = EarnedConditions::new();
        assert!(!conditions.contains("LowLife"));
        let conditions = conditions.with("LowLife");
        assert!(conditions.contains("LowLife"));
    }

    #[test]
    fn weapon_sets_select_their_nodes() {
        let mut input = CalcBuildInput::new(90, 10);
        input.shared_nodes = vec![1, 2];
        input.weapon_set1_nodes = vec![10];
        input.weapon_set2_nodes = vec![20, 21];
        assert_eq!(input.nodes_for_set(1), vec![1, 2, 10]);
        assert_eq!(input.nodes_for_set(2), vec![1, 2, 20, 21]);
        assert_eq!(input.effective_weapon_set(), 1);
    }
}
