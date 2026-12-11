#![deny(clippy::all)]

//! Deterministic PoE 2 calculation core for poe2-forge.
//!
//! The crate is built around an allocation-free dense modifier database:
//! preparation allocates once, while [`mod_db::ScratchEval`] evaluates tree
//! deltas with zero heap allocations.

pub mod crit;
pub mod input;
pub mod legality;
pub mod mod_db;
pub mod pipeline;
pub mod weapon;

pub use crit::{
    bifurcated_crit_chance, bifurcated_crit_chance_with_cap, combined_inevitable_bifurcated_crit,
    inevitable_crit_chance, inevitable_crit_chance_with_penalty, pob2_bifurcated_chance,
    pob2_bifurcated_double_crit_fraction, pob2_inevitable_bonus,
    pob2_inevitable_bonus_with_penalty,
};
pub use input::{
    ActiveSkillInput, CalcBuildInput, CharmInput, EarnedConditions, EnemyConfig, FlaskInput,
    FlaskKind, MAX_CHARMS, PersistentSpiritSkill, QuestRewards, SocketedJewel, SupportGemInput,
};
pub use legality::{
    GemAttributeReq, ItemRequirement, KeystoneDownside, KeystoneState, LegalityReport,
    LegalityViolation, MAX_VIOLATIONS, get_gem_stat_requirement,
    validate_gem_attribute_requirements,
};
pub use mod_db::{
    ConditionTable, DenseSnapshot, DynamicMod, EvalContext, ModApplier, ModDb, ModDbArrays,
    ModDisposition, MultiplierTable, ScratchEval, SkillTypes, lua_round, lua_round_dec, lua_trunc,
};
pub use pipeline::{
    AilmentCapability, CalcEngine, CalcOutput, CalcSnapshot, SkillSnapshot,
    main_skill_ailment_capability, normalize_defence_conversion_row,
};
pub use pob_ir::{
    CompiledMod, DisconnectedAllocations, GrantedSkillSource, HighwayAttributePool, KeywordFlags,
    ModFlags, ModType, PatchConstantsIr, StatId, Tag,
};
pub use weapon::{
    ArmourBaseStats, CatalystKind, CatalystQuality, DamageType, DualWieldMode, EquipmentResolution,
    EquipmentSet, GearDefences, ItemProvenance, ItemSlot, MAX_CATALYST_QUALITY, ParsedItem,
    ResolvedWeapon, RuneSocket, Sanctification, WeaponBaseStats, WeaponSetResolution,
    resolve_equipment, resolve_equipment_for_set, resolve_weapon, resolve_weapon_set,
};

/// Return the crate name. Kept for Phase 0 compatibility.
#[must_use]
pub fn crate_name() -> &'static str {
    "pob-calc"
}
