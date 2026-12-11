//! Allocation-free dense modifier database with incremental delta evaluation.
//!
//! Every stat known to the compiler gets one slot in a struct-of-arrays layout.
//! A [`ScratchEval`] keeps a working copy of a [`DenseSnapshot`] and records
//! exactly which slots it modified so a tree delta can be rolled back in
//! `O(|delta|)` instead of `O(StatId::COUNT)`.

use pob_ir::{
    CompiledMod, GameIr, KeywordFlags, ModFlags, ModType, SLOT_BODY_ARMOUR, SLOT_BOOTS,
    SLOT_GLOVES, SLOT_HELMET, SLOT_WEAPON_2, StatId, Tag, match_keyword_flags, match_mod_flags,
};

/// Number of dense stat slots.
pub const STAT_COUNT: usize = StatId::COUNT;

const WORD_BITS: usize = 64;
const WORD_COUNT: usize = STAT_COUNT.div_ceil(WORD_BITS);

/// Final derived resource pools used when resolving `PerStat`/`PercentStat`
/// tags the way PoB2's `GetStat` reads the actor output.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ResourcePools {
    /// Final maximum life.
    pub life: f64,
    /// Final maximum mana.
    pub mana: f64,
    /// Final maximum energy shield.
    pub energy_shield: f64,
    /// Armour-data armour on equipped armour items (after local item mods).
    pub armour_on_armour_items: f64,
    /// Armour-data evasion on equipped armour items (after local item mods).
    pub evasion_on_armour_items: f64,
    /// Armour-data energy shield on equipped armour items (after local item mods).
    pub energy_shield_on_armour_items: f64,
}

/// Lua's `round()` helper: `floor(value + 0.5)`.
#[inline]
#[must_use]
pub fn lua_round(value: f64) -> f64 {
    (value + 0.5).floor()
}

/// Lua's `round(value, dec)` helper.
#[inline]
#[must_use]
pub fn lua_round_dec(value: f64, decimals: i32) -> f64 {
    let power = 10.0_f64.powi(decimals);
    ((value * power) + 0.5).floor() / power
}

/// Lua's `m_modf()` truncation (towards zero).
#[inline]
#[must_use]
pub fn lua_trunc(value: f64) -> f64 {
    value.trunc()
}

#[inline]
fn bit_get(words: &[u64], index: usize) -> bool {
    words[index / WORD_BITS] & (1_u64 << (index % WORD_BITS)) != 0
}

#[inline]
fn bit_set(words: &mut [u64], index: usize) {
    words[index / WORD_BITS] |= 1_u64 << (index % WORD_BITS);
}

#[inline]
fn bit_clear(words: &mut [u64], index: usize) {
    words[index / WORD_BITS] &= !(1_u64 << (index % WORD_BITS));
}

/// Dense struct-of-arrays modifier storage.
#[derive(Debug, Clone)]
pub struct ModDbArrays {
    /// Additive base values.
    pub base: Box<[f64]>,
    /// Additive increased/reduced percentages.
    pub inc: Box<[f64]>,
    /// Multiplicative product (`1.0` when untouched).
    pub more: Box<[f64]>,
    /// Replacement values.
    pub override_val: Box<[f64]>,
    /// Upper bounds.
    pub max_val: Box<[f64]>,
    /// Lower bounds.
    pub min_val: Box<[f64]>,
    /// One boolean bit per stat.
    pub flags: Box<[u64]>,
    /// Whether the corresponding `override_val` slot is populated.
    pub override_set: Box<[u64]>,
    /// Whether the corresponding `max_val` slot is populated.
    pub max_set: Box<[u64]>,
    /// Whether the corresponding `min_val` slot is populated.
    pub min_set: Box<[u64]>,
    /// Per-slot increased defence modifiers `[slot][def]` where
    /// `slot`: `0=Helmet, 1=BodyArmour, 2=Gloves, 3=Boots, 4=Weapon2` and
    /// `def`: `0=Armour, 1=Evasion, 2=EnergyShield, 3=Ward`.
    pub slot_inc: [[f64; 4]; 5],
    /// Per-slot more defence multipliers `[slot][def]`.
    pub slot_more: [[f64; 4]; 5],
    /// Ailment-specific increased magnitude `[0=Poison, 1=Bleed, 2=Ignite]`.
    pub ailment_mag_inc: [f64; 3],
    /// Ailment-specific more magnitude multipliers `[0=Poison, 1=Bleed, 2=Ignite]`.
    pub ailment_mag_more: [f64; 3],
}

impl Default for ModDbArrays {
    fn default() -> Self {
        Self::new()
    }
}

impl ModDbArrays {
    /// Allocate every dense array exactly once.
    #[must_use]
    pub fn new() -> Self {
        Self {
            base: vec![0.0; STAT_COUNT].into_boxed_slice(),
            inc: vec![0.0; STAT_COUNT].into_boxed_slice(),
            more: vec![1.0; STAT_COUNT].into_boxed_slice(),
            override_val: vec![0.0; STAT_COUNT].into_boxed_slice(),
            max_val: vec![0.0; STAT_COUNT].into_boxed_slice(),
            min_val: vec![0.0; STAT_COUNT].into_boxed_slice(),
            flags: vec![0; WORD_COUNT].into_boxed_slice(),
            override_set: vec![0; WORD_COUNT].into_boxed_slice(),
            max_set: vec![0; WORD_COUNT].into_boxed_slice(),
            min_set: vec![0; WORD_COUNT].into_boxed_slice(),
            slot_inc: [[0.0; 4]; 5],
            slot_more: [[1.0; 4]; 5],
            ailment_mag_inc: [0.0; 3],
            ailment_mag_more: [1.0; 3],
        }
    }

    /// Reset every slot in place without allocating.
    pub fn reset(&mut self) {
        self.base.fill(0.0);
        self.inc.fill(0.0);
        self.more.fill(1.0);
        self.override_val.fill(0.0);
        self.max_val.fill(0.0);
        self.min_val.fill(0.0);
        self.flags.fill(0);
        self.override_set.fill(0);
        self.max_set.fill(0);
        self.min_set.fill(0);
        self.slot_inc = [[0.0; 4]; 5];
        self.slot_more = [[1.0; 4]; 5];
        self.ailment_mag_inc = [0.0; 3];
        self.ailment_mag_more = [1.0; 3];
    }

    /// Copy another set of dense arrays into this one.
    pub fn copy_from(&mut self, other: &Self) {
        self.base.copy_from_slice(&other.base);
        self.inc.copy_from_slice(&other.inc);
        self.more.copy_from_slice(&other.more);
        self.override_val.copy_from_slice(&other.override_val);
        self.max_val.copy_from_slice(&other.max_val);
        self.min_val.copy_from_slice(&other.min_val);
        self.flags.copy_from_slice(&other.flags);
        self.override_set.copy_from_slice(&other.override_set);
        self.max_set.copy_from_slice(&other.max_set);
        self.min_set.copy_from_slice(&other.min_set);
        self.slot_inc = other.slot_inc;
        self.slot_more = other.slot_more;
        self.ailment_mag_inc = other.ailment_mag_inc;
        self.ailment_mag_more = other.ailment_mag_more;
    }

    /// Reset a single slot to its pristine defaults.
    #[inline]
    pub fn clear_slot(&mut self, index: usize) {
        self.base[index] = 0.0;
        self.inc[index] = 0.0;
        self.more[index] = 1.0;
        self.override_val[index] = 0.0;
        self.max_val[index] = 0.0;
        self.min_val[index] = 0.0;
        bit_clear(&mut self.flags, index);
        bit_clear(&mut self.override_set, index);
        bit_clear(&mut self.max_set, index);
        bit_clear(&mut self.min_set, index);
    }

    /// Restore one slot from a snapshot.
    #[inline]
    pub fn restore_slot(&mut self, source: &Self, index: usize) {
        self.base[index] = source.base[index];
        self.inc[index] = source.inc[index];
        self.more[index] = source.more[index];
        self.override_val[index] = source.override_val[index];
        self.max_val[index] = source.max_val[index];
        self.min_val[index] = source.min_val[index];
        let word = index / WORD_BITS;
        let mask = 1_u64 << (index % WORD_BITS);
        self.flags[word] = (self.flags[word] & !mask) | (source.flags[word] & mask);
        self.override_set[word] =
            (self.override_set[word] & !mask) | (source.override_set[word] & mask);
        self.max_set[word] = (self.max_set[word] & !mask) | (source.max_set[word] & mask);
        self.min_set[word] = (self.min_set[word] & !mask) | (source.min_set[word] & mask);
    }

    /// Add a flat base value to a stat.
    #[inline]
    pub fn add_base(&mut self, stat: StatId, value: f64) {
        self.base[stat.as_u16() as usize] += value;
    }

    /// Add a flat base value by dense index.
    #[inline]
    pub fn add_base_index(&mut self, index: usize, value: f64) {
        self.base[index] += value;
    }

    /// Add an increased/reduced percentage.
    #[inline]
    pub fn add_inc(&mut self, stat: StatId, value: f64) {
        self.inc[stat.as_u16() as usize] += value;
    }

    /// Add an increased/reduced percentage by dense index.
    #[inline]
    pub fn add_inc_index(&mut self, index: usize, value: f64) {
        self.inc[index] += value;
    }

    /// Multiply a stat's more/less product.
    #[inline]
    pub fn mul_more(&mut self, stat: StatId, factor: f64) {
        self.more[stat.as_u16() as usize] *= factor;
    }

    /// Multiply a stat's more/less product by dense index.
    #[inline]
    pub fn mul_more_index(&mut self, index: usize, factor: f64) {
        self.more[index] *= factor;
    }

    /// Set an override value.
    #[inline]
    pub fn set_override(&mut self, stat: StatId, value: f64) {
        let index = stat.as_u16() as usize;
        self.override_val[index] = value;
        bit_set(&mut self.override_set, index);
    }

    /// Set a maximum value.
    #[inline]
    pub fn set_max(&mut self, stat: StatId, value: f64) {
        let index = stat.as_u16() as usize;
        self.max_val[index] = value;
        bit_set(&mut self.max_set, index);
    }

    /// Set a minimum value.
    #[inline]
    pub fn set_min(&mut self, stat: StatId, value: f64) {
        let index = stat.as_u16() as usize;
        self.min_val[index] = value;
        bit_set(&mut self.min_set, index);
    }

    /// Set a boolean flag.
    #[inline]
    pub fn set_flag(&mut self, stat: StatId, value: bool) {
        let index = stat.as_u16() as usize;
        if value {
            bit_set(&mut self.flags, index);
        } else {
            bit_clear(&mut self.flags, index);
        }
    }

    /// Read a boolean flag.
    #[inline]
    #[must_use]
    pub fn flag(&self, stat: StatId) -> bool {
        bit_get(&self.flags, stat.as_u16() as usize)
    }

    /// Check whether the override slot is populated.
    #[inline]
    #[must_use]
    pub fn has_override(&self, stat: StatId) -> bool {
        bit_get(&self.override_set, stat.as_u16() as usize)
    }

    /// Return the additive base value.
    #[inline]
    #[must_use]
    pub fn base(&self, stat: StatId) -> f64 {
        self.base[stat.as_u16() as usize]
    }

    /// Return the additive increased percentage.
    #[inline]
    #[must_use]
    pub fn inc(&self, stat: StatId) -> f64 {
        self.inc[stat.as_u16() as usize]
    }

    /// Return the multiplicative more product, rounded like PoB2.
    #[inline]
    #[must_use]
    pub fn more(&self, stat: StatId) -> f64 {
        lua_round_dec(self.more[stat.as_u16() as usize], 2)
    }

    /// Return the raw, unrounded more product.
    #[inline]
    #[must_use]
    pub fn raw_more(&self, stat: StatId) -> f64 {
        self.more[stat.as_u16() as usize]
    }

    /// Return the override value, if any.
    #[inline]
    #[must_use]
    pub fn override_value(&self, stat: StatId) -> Option<f64> {
        let index = stat.as_u16() as usize;
        bit_get(&self.override_set, index).then_some(self.override_val[index])
    }

    /// Return the max value, if any.
    #[inline]
    #[must_use]
    pub fn max(&self, stat: StatId) -> Option<f64> {
        let index = stat.as_u16() as usize;
        bit_get(&self.max_set, index).then_some(self.max_val[index])
    }

    /// Return the min value, if any.
    #[inline]
    #[must_use]
    pub fn min(&self, stat: StatId) -> Option<f64> {
        let index = stat.as_u16() as usize;
        bit_get(&self.min_set, index).then_some(self.min_val[index])
    }

    /// PoB2-style total: `base * (1 + inc / 100) * more`, respecting
    /// override, max and min.
    #[inline]
    #[must_use]
    pub fn total(&self, stat: StatId) -> f64 {
        self.total_index(stat.as_u16() as usize)
    }

    /// PoB2 `GetStat` total: the final derived pool for resources, otherwise
    /// the dense total.
    ///
    /// PoB resolves `PerStat`/`PercentStat` tags lazily against the actor's
    /// final output, so `Mana` includes Intelligence and item-slot flat mana,
    /// and `Life` includes Strength and slot flat life.
    #[inline]
    #[must_use]
    pub fn stat_total(&self, index: u16, pools: &ResourcePools) -> f64 {
        match StatId::from_u16(index) {
            StatId::Life | StatId::LifeUnreserved if pools.life > 0.0 => pools.life,
            StatId::Mana if pools.mana > 0.0 => pools.mana,
            StatId::EnergyShield if pools.energy_shield > 0.0 => pools.energy_shield,
            // PoB2 publishes these as actor output in `CalcDefence.lua`
            // (summed raw armour-data values over equipped armour items), so
            // `PerStat` tags such as Hollow Palm Technique read them from
            // there rather than from the dense mod arrays.
            StatId::ArmourOnAllArmourItems => pools.armour_on_armour_items,
            StatId::EvasionOnAllArmourItems => pools.evasion_on_armour_items,
            StatId::EnergyShieldOnAllArmourItems => pools.energy_shield_on_armour_items,
            _ => self.total_index(index as usize),
        }
    }

    /// PoB2-style total by dense index.
    #[inline]
    #[must_use]
    pub fn total_index(&self, index: usize) -> f64 {
        if bit_get(&self.override_set, index) {
            return self.override_val[index];
        }
        let mut value =
            self.base[index] * (1.0 + self.inc[index] / 100.0) * lua_round_dec(self.more[index], 2);
        if bit_get(&self.max_set, index) {
            value = value.min(self.max_val[index]);
        }
        if bit_get(&self.min_set, index) {
            value = value.max(self.min_val[index]);
        }
        value
    }

    /// Apply a non-conditional modifier directly.
    pub fn apply_mod(&mut self, compiled: CompiledMod) {
        let value = f64::from(compiled.value);
        let stat = compiled.stat_id();
        if stat == StatId::Unknown {
            return;
        }
        match compiled.mod_type {
            ModType::Base => self.add_base(stat, value),
            ModType::Inc => self.add_inc(stat, value),
            ModType::More => self.mul_more(stat, 1.0 + value / 100.0),
            ModType::Override => self.set_override(stat, value),
            ModType::Max => self.set_max(stat, value),
            ModType::Min => self.set_min(stat, value),
            ModType::Flag => self.set_flag(stat, value != 0.0),
            ModType::List => {}
        }
    }

    /// Apply a modifier by dense index, marking the slot dirty.
    #[inline]
    pub fn apply_index(&mut self, index: usize, mod_type: ModType, value: f64) {
        match mod_type {
            ModType::Base => self.base[index] += value,
            ModType::Inc => self.inc[index] += value,
            ModType::More => self.more[index] *= 1.0 + value / 100.0,
            ModType::Override => {
                self.override_val[index] = value;
                bit_set(&mut self.override_set, index);
            }
            ModType::Max => {
                self.max_val[index] = value;
                bit_set(&mut self.max_set, index);
            }
            ModType::Min => {
                self.min_val[index] = value;
                bit_set(&mut self.min_set, index);
            }
            ModType::Flag => {
                if value != 0.0 {
                    bit_set(&mut self.flags, index);
                } else {
                    bit_clear(&mut self.flags, index);
                }
            }
            ModType::List => {}
        }
    }

    /// Undo a non-dynamic modifier. Used for tree-node removals.
    #[inline]
    pub fn remove_index(&mut self, index: usize, mod_type: ModType, value: f64) {
        match mod_type {
            ModType::Base => self.base[index] -= value,
            ModType::Inc => self.inc[index] -= value,
            ModType::More => {
                let factor = 1.0 + value / 100.0;
                if factor != 0.0 {
                    self.more[index] /= factor;
                }
            }
            ModType::Override | ModType::Max | ModType::Min => {
                // Removal restores through `restore_slot`; clearing here is safe.
                self.override_val[index] = 0.0;
                bit_clear(&mut self.override_set, index);
                self.max_val[index] = 0.0;
                bit_clear(&mut self.max_set, index);
                self.min_val[index] = 0.0;
                bit_clear(&mut self.min_set, index);
            }
            ModType::Flag => {
                if value != 0.0 {
                    bit_clear(&mut self.flags, index);
                }
            }
            ModType::List => {}
        }
    }

    /// Apply a slot-scoped defence modifier (`SlotName` tag).
    pub fn apply_slot_local(&mut self, compiled: CompiledMod, slot_mask: u8) {
        let def_mask = slot_defence_mask(compiled.stat_id());
        if def_mask == 0 {
            return;
        }
        let val = f64::from(compiled.value);
        for (slot_idx, bit) in [
            SLOT_HELMET,
            SLOT_BODY_ARMOUR,
            SLOT_GLOVES,
            SLOT_BOOTS,
            SLOT_WEAPON_2,
        ]
        .into_iter()
        .enumerate()
        {
            if (slot_mask & bit) == 0 {
                continue;
            }
            for def_idx in 0..4 {
                if (def_mask & (1 << def_idx)) == 0 {
                    continue;
                }
                match compiled.mod_type {
                    ModType::Inc => self.slot_inc[slot_idx][def_idx] += val,
                    ModType::More => self.slot_more[slot_idx][def_idx] *= 1.0 + val / 100.0,
                    _ => {}
                }
            }
        }
    }

    /// Remove a slot-scoped defence modifier (`SlotName` tag).
    pub fn remove_slot_local(&mut self, compiled: CompiledMod, slot_mask: u8) {
        let def_mask = slot_defence_mask(compiled.stat_id());
        if def_mask == 0 {
            return;
        }
        let val = f64::from(compiled.value);
        for (slot_idx, bit) in [
            SLOT_HELMET,
            SLOT_BODY_ARMOUR,
            SLOT_GLOVES,
            SLOT_BOOTS,
            SLOT_WEAPON_2,
        ]
        .into_iter()
        .enumerate()
        {
            if (slot_mask & bit) == 0 {
                continue;
            }
            for def_idx in 0..4 {
                if (def_mask & (1 << def_idx)) == 0 {
                    continue;
                }
                match compiled.mod_type {
                    ModType::Inc => self.slot_inc[slot_idx][def_idx] -= val,
                    ModType::More => {
                        let factor = 1.0 + val / 100.0;
                        if factor != 0.0 {
                            self.slot_more[slot_idx][def_idx] /= factor;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Apply an ailment-specific magnitude modifier (`0b001=Poison, 0b010=Bleed, 0b100=Ignite`).
    pub fn apply_ailment_mag(&mut self, mod_type: ModType, value: f64, ailment_mask: u8) {
        for idx in 0..3 {
            if (ailment_mask & (1 << idx)) == 0 {
                continue;
            }
            match mod_type {
                ModType::Inc => self.ailment_mag_inc[idx] += value,
                ModType::More => self.ailment_mag_more[idx] *= 1.0 + value / 100.0,
                _ => {}
            }
        }
    }

    /// Remove an ailment-specific magnitude modifier.
    pub fn remove_ailment_mag(&mut self, mod_type: ModType, value: f64, ailment_mask: u8) {
        for idx in 0..3 {
            if (ailment_mask & (1 << idx)) == 0 {
                continue;
            }
            match mod_type {
                ModType::Inc => self.ailment_mag_inc[idx] -= value,
                ModType::More => {
                    let factor = 1.0 + value / 100.0;
                    if factor != 0.0 {
                        self.ailment_mag_more[idx] /= factor;
                    }
                }
                _ => {}
            }
        }
    }
}

#[inline]
const fn slot_defence_mask(stat: StatId) -> u8 {
    match stat {
        StatId::Armour => 0b0001,
        StatId::Evasion => 0b0010,
        StatId::EnergyShield => 0b0100,
        StatId::Ward => 0b1000,
        StatId::ArmourAndEvasion => 0b0011,
        StatId::ArmourAndEnergyShield => 0b0101,
        StatId::EvasionAndEnergyShield => 0b0110,
        _ => 0,
    }
}

/// Dense bitset of PoE2 skill type ids used by `Tag::SkillType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SkillTypes {
    words: [u64; 5],
}

impl SkillTypes {
    /// Add a skill type id.
    pub fn insert(&mut self, id: u16) {
        let index = id as usize;
        if index / WORD_BITS < self.words.len() {
            self.words[index / WORD_BITS] |= 1_u64 << (index % WORD_BITS);
        }
    }

    /// Check whether a skill type id is present.
    #[must_use]
    pub fn contains(&self, id: u16) -> bool {
        let index = id as usize;
        index / WORD_BITS < self.words.len()
            && self.words[index / WORD_BITS] & (1_u64 << (index % WORD_BITS)) != 0
    }
}

/// Fixed evaluation context used to filter flag and keyword dependent mods.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvalContext {
    /// Active mod flags.
    pub mod_flags: ModFlags,
    /// Active keyword flags.
    pub keyword_flags: KeywordFlags,
    /// Active skill type ids.
    pub skill_types: SkillTypes,
    /// Weapon set (1 or 2).
    pub weapon_set: u8,
    /// Interned `tag_strings` index for `"enemy"` (`u32::MAX` if unused).
    pub enemy_actor_id: u32,
    /// Target enemy distance in tenths of a metre (PoB2 default = 15 = 1.5m).
    pub enemy_distance: u32,
    /// Whether the main skill is an attack.
    pub is_attack: bool,
    /// Whether the main skill is melee.
    pub is_melee: bool,
    /// Whether the main skill is a projectile.
    pub is_projectile: bool,
    /// Whether the main skill is a spell.
    pub is_spell: bool,
    /// Whether the main skill is a trap.
    pub is_trap: bool,
    /// Whether the main skill is a hit.
    pub is_hit: bool,
}

impl Default for EvalContext {
    fn default() -> Self {
        Self {
            mod_flags: ModFlags::empty(),
            keyword_flags: KeywordFlags::empty(),
            skill_types: SkillTypes::default(),
            weapon_set: 1,
            enemy_actor_id: u32::MAX,
            enemy_distance: 15,
            is_attack: false,
            is_melee: false,
            is_projectile: false,
            is_spell: false,
            is_trap: false,
            is_hit: true,
        }
    }
}

/// Look up an interned `tag_strings` id by name.
#[must_use]
pub fn tag_string_id(ir: &GameIr, name: &str) -> Option<u32> {
    let id = ir
        .tag_strings
        .binary_search_by(|candidate| candidate.as_str().cmp(name))
        .ok()
        .or_else(|| {
            (ir.tag_strings.len() <= 16)
                .then(|| {
                    ir.tag_strings
                        .iter()
                        .position(|candidate| candidate == name)
                })
                .flatten()
        })?;
    u32::try_from(id).ok()
}

/// A reusable condition lookup table indexed by interned tag string id.
#[derive(Debug, Clone)]
pub struct ConditionTable {
    values: Vec<u8>,
}

impl ConditionTable {
    /// Allocate an empty condition table.
    #[must_use]
    pub fn new(len: usize) -> Self {
        Self {
            values: vec![0; len],
        }
    }

    /// Pre-allocate an empty table with fixed capacity for zero-alloc copies.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            values: Vec::with_capacity(capacity),
        }
    }

    /// Read a condition by interned id.
    #[inline]
    #[must_use]
    pub fn get(&self, var_id: u32) -> bool {
        self.values
            .get(var_id as usize)
            .is_some_and(|value| *value != 0)
    }

    /// Set a condition by interned id.
    #[inline]
    pub fn set(&mut self, var_id: u32, value: bool) {
        if let Some(slot) = self.values.get_mut(var_id as usize) {
            *slot = u8::from(value);
        }
    }

    /// Set a condition by name.
    pub fn set_name(&mut self, ir: &GameIr, name: &str, value: bool) {
        let id = ir
            .tag_strings
            .binary_search_by(|candidate| candidate.as_str().cmp(name))
            .ok()
            .or_else(|| {
                (ir.tag_strings.len() <= 16)
                    .then(|| {
                        ir.tag_strings
                            .iter()
                            .position(|candidate| candidate == name)
                    })
                    .flatten()
            });
        let Some(id) = id else {
            return;
        };
        let Ok(id) = u32::try_from(id) else {
            return;
        };
        self.set(id, value);
    }

    /// Copy from another table (reuses pre-allocated capacity).
    pub fn copy_from(&mut self, other: &Self) {
        self.values.resize(other.values.len(), 0);
        self.values.copy_from_slice(&other.values);
    }
}

/// A reusable multiplier lookup table indexed by interned tag string id.
#[derive(Debug, Clone)]
pub struct MultiplierTable {
    values: Vec<f64>,
    /// Sparse stat overrides used by `StatThreshold` tags for stats that are
    /// computed outside the dense modifier arrays (e.g. the main skill's
    /// `ManaCost`, which PoB exposes through `cfg.skillStats`).
    stat_overrides: Vec<(u16, f64)>,
}

impl MultiplierTable {
    /// Allocate an empty multiplier table.
    #[must_use]
    pub fn new(len: usize) -> Self {
        Self {
            values: vec![0.0; len],
            stat_overrides: Vec::new(),
        }
    }

    /// Pre-allocate an empty table with fixed capacity for zero-alloc copies.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            values: Vec::with_capacity(capacity),
            stat_overrides: Vec::new(),
        }
    }

    /// Read a multiplier.
    #[inline]
    #[must_use]
    pub fn get(&self, var_id: u32) -> f64 {
        self.values.get(var_id as usize).copied().unwrap_or(0.0)
    }

    /// Set a multiplier by interned id.
    #[inline]
    pub fn set(&mut self, var_id: u32, value: f64) {
        if let Some(slot) = self.values.get_mut(var_id as usize) {
            *slot = value;
        }
    }

    /// Set a multiplier by name.
    pub fn set_name(&mut self, ir: &GameIr, name: &str, value: f64) {
        if let Some(id) = tag_string_id(ir, name) {
            self.set(id, value);
        }
    }

    /// Record a stat value for `StatThreshold` tags that cannot read it from
    /// the dense arrays (mirrors PoB's `cfg.skillStats` fallback).
    pub fn set_stat(&mut self, stat: u16, value: f64) {
        if let Some(entry) = self.stat_overrides.iter_mut().find(|(s, _)| *s == stat) {
            entry.1 = value;
        } else {
            self.stat_overrides.push((stat, value));
        }
    }

    /// Read a stat override, if one was recorded.
    #[inline]
    #[must_use]
    pub fn stat(&self, stat: u16) -> Option<f64> {
        self.stat_overrides
            .iter()
            .find(|(s, _)| *s == stat)
            .map(|(_, v)| *v)
    }

    /// Copy from another table (reuses pre-allocated capacity).
    pub fn copy_from(&mut self, other: &Self) {
        self.values.resize(other.values.len(), 0.0);
        self.values.copy_from_slice(&other.values);
        self.stat_overrides.clone_from(&other.stat_overrides);
    }
}

/// One scaling rule attached to a dynamic modifier.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ScaleTag {
    /// No scaling (unused array slot).
    #[default]
    None,
    /// Scale by a stat total.
    PerStat {
        /// Driver stat.
        stat: u16,
        /// Divisor applied before flooring.
        div: f64,
        /// Maximum multiplier (zero means unlimited).
        limit: f64,
    },
    /// Scale by the sum of up to 3 stats.
    PerStatList {
        /// Driver stats (`0` = unused).
        stats: [u16; 3],
        /// Divisor applied before flooring.
        div: f64,
        /// Maximum multiplier (zero means unlimited).
        limit: f64,
    },
    /// Scale by a percentage of a stat (`PercentStat`).
    PercentStat {
        /// Driver stat.
        stat: u16,
        /// Percentage applied (`percent / 100.0`).
        percent: f64,
        /// Maximum multiplier (`0.0` = unlimited).
        limit: f64,
        /// Whether to floor the intermediate multiplier.
        floor: bool,
    },
    /// Scale by a multiplier variable.
    Multiplier {
        /// Interned multiplier name.
        var_id: u32,
        /// Divisor applied before flooring.
        div: f64,
        /// Maximum multiplier (zero means unlimited).
        limit: f64,
        /// Optional interned multiplier variable providing the limit (`u32::MAX` = none).
        limit_var_id: u32,
    },
    /// Gate the modifier on a stat threshold.
    Threshold {
        /// Stat tested against the threshold.
        stat: u16,
        /// Threshold value.
        threshold: f64,
        /// When true the modifier applies at or below the threshold (`upper = true`).
        upper: bool,
    },
    /// Gate the modifier on a multiplier threshold.
    MultiplierThreshold {
        /// Interned actor name (`u32::MAX` for player).
        actor_id: u32,
        /// Interned multiplier variable name.
        var_id: u32,
        /// Threshold value.
        threshold: f64,
        /// When true, fails if multiplier > threshold (`upper = true`); otherwise `< threshold`.
        upper: bool,
    },
}

const MAX_SCALES: usize = 3;

/// A modifier whose value depends on the evolving stat totals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicMod {
    /// Target stat.
    pub stat: u16,
    /// How the value is applied.
    pub mod_type: ModType,
    /// Unscaled value.
    pub value: f64,
    /// Scaling rules.
    pub scales: [ScaleTag; MAX_SCALES],
    /// Number of populated scaling rules.
    pub scale_len: u8,
    /// Optional ailment-magnitude bitmask (`0` = normal dense stat array,
    /// `0b001` = Poison, `0b010` = Bleed, `0b100` = Ignite).
    pub ailment_mask: u8,
}

impl Default for DynamicMod {
    fn default() -> Self {
        Self {
            stat: 0,
            mod_type: ModType::Base,
            value: 0.0,
            scales: [ScaleTag::None; MAX_SCALES],
            scale_len: 0,
            ailment_mask: 0,
        }
    }
}

impl DynamicMod {
    fn push_scale(&mut self, scale: ScaleTag) {
        if (self.scale_len as usize) < MAX_SCALES {
            self.scales[self.scale_len as usize] = scale;
            self.scale_len += 1;
        }
    }

    /// Evaluate this modifier against the current arrays.
    ///
    /// Returns `false` when a threshold gate failed.
    pub fn evaluate(
        &self,
        arrays: &ModDbArrays,
        multipliers: &MultiplierTable,
        pools: &ResourcePools,
    ) -> Option<f64> {
        let mut value = self.value;
        for scale in self.scales.iter().take(self.scale_len as usize) {
            match *scale {
                ScaleTag::None => {}
                ScaleTag::PerStat { stat, div, limit } => {
                    let base = arrays.stat_total(stat, pools);
                    let divisor = if div == 0.0 { 1.0 } else { div };
                    let mut mult = (base / divisor + 0.0001).floor();
                    if limit > 0.0 {
                        mult = mult.min(limit);
                    }
                    value *= mult;
                }
                ScaleTag::PerStatList { stats, div, limit } => {
                    let base: f64 = stats
                        .iter()
                        .copied()
                        .filter(|&s| s != 0)
                        .map(|s| arrays.stat_total(s, pools))
                        .sum();
                    let divisor = if div == 0.0 { 1.0 } else { div };
                    let mut mult = (base / divisor + 0.0001).floor();
                    if limit > 0.0 {
                        mult = mult.min(limit);
                    }
                    value *= mult;
                }
                ScaleTag::PercentStat {
                    stat,
                    percent,
                    limit,
                    floor,
                } => {
                    let base = arrays.stat_total(stat, pools);
                    let mut mult = base * (percent / 100.0);
                    if floor {
                        mult = mult.floor();
                    }
                    if limit > 0.0 {
                        mult = mult.min(limit);
                    }
                    value = (value * mult).ceil();
                }
                ScaleTag::Multiplier {
                    var_id,
                    div,
                    limit,
                    limit_var_id,
                } => {
                    let base = multipliers.get(var_id);
                    let divisor = if div == 0.0 { 1.0 } else { div };
                    let mut mult = (base / divisor + 0.0001).floor();
                    if limit > 0.0 {
                        mult = mult.min(limit);
                    }
                    if limit_var_id != u32::MAX {
                        mult = mult.min(multipliers.get(limit_var_id));
                    }
                    value *= mult;
                }
                ScaleTag::Threshold {
                    stat,
                    threshold,
                    upper,
                } => {
                    let total = multipliers
                        .stat(stat)
                        .unwrap_or_else(|| arrays.total_index(stat as usize));
                    if (!upper && total < threshold) || (upper && total > threshold) {
                        return None;
                    }
                }
                ScaleTag::MultiplierThreshold {
                    actor_id,
                    var_id,
                    threshold,
                    upper,
                } => {
                    let val = if actor_id == u32::MAX {
                        multipliers.get(var_id)
                    } else {
                        0.0
                    };
                    if (!upper && val < threshold) || (upper && val > threshold) {
                        return None;
                    }
                }
            }
        }
        Some(value)
    }
}

/// Classification result for a compiled modifier.
#[derive(Debug, Clone, Copy)]
pub enum ModDisposition {
    /// Apply directly to the dense arrays.
    Apply(CompiledMod),
    /// Apply to per-slot defence buckets (`SlotName` tag).
    SlotLocal {
        /// Modifier to apply per slot.
        compiled: CompiledMod,
        /// Bitmask of `SLOT_*` targets.
        slot_mask: u8,
    },
    /// Apply to ailment-specific magnitude buckets (`Poison`/`Bleed`/`Ignite`).
    AilmentMag {
        /// Modifier to apply per matching damaging ailment.
        compiled: CompiledMod,
        /// Bitmask of `0b001=Poison, 0b010=Bleed, 0b100=Ignite`.
        ailment_mask: u8,
    },
    /// Apply after the static dense pass, using current stat totals.
    Dynamic(DynamicMod),
    /// Skip (filtered out or unsupported).
    Skip,
}

/// Evaluates flags, keywords and structural tags into either a dense
/// application or a dynamic (stat scaled) modifier.
#[derive(Debug, Clone, Copy)]
pub struct ModApplier<'a> {
    /// Evaluation context.
    pub ctx: EvalContext,
    /// Active player conditions.
    pub conditions: &'a ConditionTable,
    /// Active enemy conditions (for `ActorCondition` with `actor = "enemy"`).
    pub enemy_conditions: Option<&'a ConditionTable>,
    /// Allowed `GlobalEffect` interned effect type ids (`u32::MAX` = unused).
    pub global_effect_ids: [u32; 4],
}

impl<'a> ModApplier<'a> {
    /// Create a new applier.
    #[must_use]
    pub fn new(ctx: EvalContext, conditions: &'a ConditionTable) -> Self {
        Self {
            ctx,
            conditions,
            enemy_conditions: None,
            global_effect_ids: [u32::MAX; 4],
        }
    }

    /// Allow matching `GlobalEffect` tags (used for auxiliary buffs, auras, curses, marks).
    #[must_use]
    pub fn with_global_effect_ids(mut self, ids: [u32; 4]) -> Self {
        self.global_effect_ids = ids;
        self
    }

    /// Attach enemy conditions for evaluating `ActorCondition` with `actor = "enemy"`.
    #[must_use]
    pub fn with_enemy_conditions(mut self, enemy_conditions: &'a ConditionTable) -> Self {
        self.enemy_conditions = Some(enemy_conditions);
        self
    }

    /// Classify a compiled modifier.
    #[must_use]
    pub fn classify(&self, ir: &GameIr, compiled: CompiledMod) -> ModDisposition {
        if compiled.stat_id() == StatId::Unknown {
            return ModDisposition::Skip;
        }
        let matches_hit = match_mod_flags(
            self.ctx.mod_flags,
            ModFlags::from_bits_truncate(compiled.flags),
        ) && match_keyword_flags(
            self.ctx.keyword_flags,
            KeywordFlags::from_bits_truncate(compiled.keyword_flags),
        );
        let mut ailment_mask = 0_u8;
        if !matches_hit {
            if compiled.stat_id() != StatId::AilmentMagnitude {
                return ModDisposition::Skip;
            }
            let dot_flags = ModFlags::Dot
                | ModFlags::Ailment
                | (self.ctx.mod_flags & ModFlags::WeaponMask)
                | if self.ctx.mod_flags.contains(ModFlags::Melee) {
                    ModFlags::MeleeHit
                } else {
                    ModFlags::empty()
                };
            if !match_mod_flags(dot_flags, ModFlags::from_bits_truncate(compiled.flags)) {
                return ModDisposition::Skip;
            }
            let base_kw = self.ctx.keyword_flags - KeywordFlags::Hit;
            let mod_kw = KeywordFlags::from_bits_truncate(compiled.keyword_flags);
            let ailment_kws = [
                KeywordFlags::Poison | KeywordFlags::Ailment | KeywordFlags::ChaosDot,
                KeywordFlags::Bleed | KeywordFlags::Ailment | KeywordFlags::PhysicalDot,
                KeywordFlags::Ignite | KeywordFlags::Ailment | KeywordFlags::FireDot,
            ];
            for (idx, extra_kw) in ailment_kws.into_iter().enumerate() {
                if match_keyword_flags(base_kw | extra_kw, mod_kw) {
                    ailment_mask |= 1 << idx;
                }
            }
            if ailment_mask == 0 {
                return ModDisposition::Skip;
            }
        }

        let mut compiled = compiled;
        let mut dynamic = DynamicMod {
            stat: compiled.stat,
            mod_type: compiled.mod_type,
            value: f64::from(compiled.value),
            ailment_mask,
            ..DynamicMod::default()
        };
        let mut needs_dynamic = false;
        let mut slot_mask = 0_u8;

        for tag in compiled.tags(&ir.tags) {
            match *tag {
                Tag::Condition { var_id, neg } => {
                    if self.conditions.get(var_id) == neg {
                        return ModDisposition::Skip;
                    }
                }
                Tag::ActorCondition {
                    actor_id,
                    var_id,
                    neg,
                } => {
                    let active = if actor_id == self.ctx.enemy_actor_id {
                        self.enemy_conditions.is_some_and(|t| t.get(var_id))
                    } else {
                        self.conditions.get(var_id)
                    };
                    if active == neg {
                        return ModDisposition::Skip;
                    }
                }
                Tag::ConditionAny {
                    actor_id,
                    var_ids,
                    neg,
                } => {
                    let table = if actor_id == u32::MAX {
                        Some(self.conditions)
                    } else if actor_id == self.ctx.enemy_actor_id {
                        self.enemy_conditions
                    } else {
                        Some(self.conditions)
                    };
                    let any_match = var_ids
                        .iter()
                        .copied()
                        .any(|vid| vid != u32::MAX && table.is_some_and(|t| t.get(vid)));
                    if any_match == neg {
                        return ModDisposition::Skip;
                    }
                }
                Tag::SkillType { skill_type, neg } => {
                    if self.ctx.skill_types.contains(skill_type) == neg {
                        return ModDisposition::Skip;
                    }
                }
                Tag::SkillTypeList { skill_types, neg } => {
                    let any_match = skill_types
                        .iter()
                        .copied()
                        .any(|st| st != 0 && self.ctx.skill_types.contains(st));
                    if any_match == neg {
                        return ModDisposition::Skip;
                    }
                }
                Tag::SlotName {
                    slot_mask: tag_mask,
                    neg,
                } => {
                    let eff = if neg {
                        (!tag_mask) & 0b0001_1111
                    } else {
                        tag_mask & 0b0001_1111
                    };
                    if eff == 0 || slot_defence_mask(compiled.stat_id()) == 0 {
                        return ModDisposition::Skip;
                    }
                    slot_mask = if slot_mask == 0 { eff } else { slot_mask & eff };
                    if slot_mask == 0 {
                        return ModDisposition::Skip;
                    }
                }
                Tag::ModFlagOr { flags } => {
                    if self.ctx.mod_flags.bits() & flags == 0 {
                        return ModDisposition::Skip;
                    }
                }
                Tag::StatThreshold {
                    stat,
                    threshold,
                    neg,
                } => {
                    dynamic.push_scale(ScaleTag::Threshold {
                        stat,
                        threshold: f64::from(threshold),
                        upper: neg,
                    });
                    needs_dynamic = true;
                }
                Tag::PerStat { stat, div, limit } => {
                    dynamic.push_scale(ScaleTag::PerStat {
                        stat,
                        div: f64::from(div),
                        limit: f64::from(limit),
                    });
                    needs_dynamic = true;
                }
                Tag::PerStatList { stats, div, limit } => {
                    dynamic.push_scale(ScaleTag::PerStatList {
                        stats,
                        div: f64::from(div),
                        limit: f64::from(limit),
                    });
                    needs_dynamic = true;
                }
                Tag::DistanceRamp { dists, mults, len } => {
                    if len == 0 {
                        return ModDisposition::Skip;
                    }
                    let d = self.ctx.enemy_distance as f32;
                    let count = usize::from(len).min(3);
                    let factor = if d <= dists[0] {
                        mults[0]
                    } else if d >= dists[count - 1] {
                        mults[count - 1]
                    } else {
                        let mut f = mults[count - 1];
                        for i in 0..count - 1 {
                            if d <= dists[i + 1] {
                                let span = dists[i + 1] - dists[i];
                                f = if span.abs() > f32::EPSILON {
                                    mults[i] + (mults[i + 1] - mults[i]) * (d - dists[i]) / span
                                } else {
                                    mults[i]
                                };
                                break;
                            }
                        }
                        f
                    };
                    compiled.value *= factor;
                    dynamic.value *= f64::from(factor);
                }
                Tag::PercentStat {
                    stat,
                    percent,
                    limit,
                    floor,
                } => {
                    dynamic.push_scale(ScaleTag::PercentStat {
                        stat,
                        percent: f64::from(percent),
                        limit: f64::from(limit),
                        floor,
                    });
                    needs_dynamic = true;
                }
                Tag::Multiplier {
                    var_id,
                    div,
                    limit,
                    limit_var_id,
                } => {
                    dynamic.push_scale(ScaleTag::Multiplier {
                        var_id,
                        div: f64::from(div),
                        limit: f64::from(limit),
                        limit_var_id,
                    });
                    needs_dynamic = true;
                }
                Tag::MultiplierThreshold {
                    actor_id,
                    var_id,
                    threshold,
                    upper,
                } => {
                    dynamic.push_scale(ScaleTag::MultiplierThreshold {
                        actor_id,
                        var_id,
                        threshold: f64::from(threshold),
                        upper,
                    });
                    needs_dynamic = true;
                }
                Tag::WeaponSet { set } => {
                    if set != 0 && set != self.ctx.weapon_set {
                        return ModDisposition::Skip;
                    }
                }
                Tag::Global => {}
                Tag::GlobalEffect { effect_type_id } => {
                    if !self.global_effect_ids.contains(&effect_type_id) {
                        return ModDisposition::Skip;
                    }
                }
                Tag::Unsupported { .. } => {
                    // Do not pretend to support a tag we cannot honour.
                    return ModDisposition::Skip;
                }
            }
        }

        if slot_mask != 0 {
            ModDisposition::SlotLocal {
                compiled,
                slot_mask,
            }
        } else if needs_dynamic {
            ModDisposition::Dynamic(dynamic)
        } else if ailment_mask != 0 {
            ModDisposition::AilmentMag {
                compiled,
                ailment_mask,
            }
        } else {
            ModDisposition::Apply(compiled)
        }
    }

    /// Whether this modifier needs to live in the conditional buffer.
    #[must_use]
    pub fn needs_conditional_buffer(compiled: &CompiledMod) -> bool {
        compiled.flags != 0 || compiled.keyword_flags != 0 || compiled.tag_len > 0
    }
}

/// The build-time modifier database. Allocations happen here, never during
/// hot-path evaluation.
#[derive(Debug, Clone)]
pub struct ModDb {
    /// Dense arrays.
    pub arrays: ModDbArrays,
    /// Stat-scaled modifiers.
    pub dynamic: Vec<DynamicMod>,
    /// Flag/keyword/tag filtered modifier buffer.
    pub conditional: Vec<CompiledMod>,
}

impl Default for ModDb {
    fn default() -> Self {
        Self::new()
    }
}

impl ModDb {
    /// Pre-allocate the dense arrays and modifier buffers once.
    #[must_use]
    pub fn new() -> Self {
        Self {
            arrays: ModDbArrays::new(),
            dynamic: Vec::with_capacity(1024),
            conditional: Vec::with_capacity(4096),
        }
    }

    /// Remove all modifiers while keeping the allocations.
    pub fn clear(&mut self) {
        self.arrays.reset();
        self.dynamic.clear();
        self.conditional.clear();
    }

    /// Add a compiled modifier, evaluating flags, keywords and tags.
    pub fn add_mod(
        &mut self,
        ir: &GameIr,
        compiled: CompiledMod,
        ctx: EvalContext,
        conditions: &mut ConditionTable,
    ) {
        self.add_mod_with_enemy(ir, compiled, ctx, conditions, None);
    }

    /// Add a compiled modifier with explicit enemy conditions for `ActorCondition`.
    pub fn add_mod_with_enemy(
        &mut self,
        ir: &GameIr,
        compiled: CompiledMod,
        ctx: EvalContext,
        conditions: &mut ConditionTable,
        enemy_conditions: Option<&ConditionTable>,
    ) {
        if ModApplier::needs_conditional_buffer(&compiled) {
            self.conditional.push(compiled);
        }
        let mut applier = ModApplier::new(ctx, conditions);
        if let Some(enemy) = enemy_conditions {
            applier = applier.with_enemy_conditions(enemy);
        }
        let disposition = applier.classify(ir, compiled);
        self.apply_disposition(ir, disposition, conditions);
    }

    /// Add a compiled modifier allowing matching `GlobalEffect` tags (used for auxiliary buffs/auras).
    pub fn add_mod_with_global_effects(
        &mut self,
        ir: &GameIr,
        compiled: CompiledMod,
        ctx: EvalContext,
        conditions: &mut ConditionTable,
        enemy_conditions: Option<&ConditionTable>,
        global_effect_ids: [u32; 4],
    ) {
        let mut applier =
            ModApplier::new(ctx, conditions).with_global_effect_ids(global_effect_ids);
        if let Some(enemy) = enemy_conditions {
            applier = applier.with_enemy_conditions(enemy);
        }
        let disposition = applier.classify(ir, compiled);
        self.apply_disposition(ir, disposition, conditions);
    }

    fn apply_disposition(
        &mut self,
        ir: &GameIr,
        disposition: ModDisposition,
        conditions: &mut ConditionTable,
    ) {
        match disposition {
            ModDisposition::Apply(modifier) => {
                if modifier.stat_id() != StatId::Unknown {
                    self.arrays.apply_mod(modifier);
                    self.apply_condition_flag(ir, modifier, conditions);
                }
            }
            ModDisposition::SlotLocal {
                compiled: modifier,
                slot_mask,
            } => {
                self.arrays.apply_slot_local(modifier, slot_mask);
            }
            ModDisposition::AilmentMag {
                compiled: modifier,
                ailment_mask,
            } => {
                self.arrays.apply_ailment_mag(
                    modifier.mod_type,
                    f64::from(modifier.value),
                    ailment_mask,
                );
            }
            ModDisposition::Dynamic(modifier) => self.dynamic.push(modifier),
            ModDisposition::Skip => {}
        }
    }

    /// Add a modifier unconditionally to the dense arrays.
    pub fn add_mod_unconditional(&mut self, compiled: CompiledMod) {
        self.arrays.apply_mod(compiled);
    }

    fn apply_condition_flag(
        &self,
        ir: &GameIr,
        compiled: CompiledMod,
        conditions: &mut ConditionTable,
    ) {
        if compiled.mod_type != ModType::Flag || compiled.value == 0.0 {
            return;
        }
        let name = ir.stat_name(compiled.stat);
        if let Some(condition) = name.strip_prefix("Condition:") {
            conditions.set_name(ir, condition, true);
        }
    }

    /// Sum a base value.
    #[inline]
    #[must_use]
    pub fn sum_base(&self, stat: StatId) -> f64 {
        self.arrays.base(stat)
    }

    /// Sum an increased percentage.
    #[inline]
    #[must_use]
    pub fn sum_inc(&self, stat: StatId) -> f64 {
        self.arrays.inc(stat)
    }

    /// Return the rounded more product.
    #[inline]
    #[must_use]
    pub fn more(&self, stat: StatId) -> f64 {
        self.arrays.more(stat)
    }

    /// Return the raw more product.
    #[inline]
    #[must_use]
    pub fn raw_more(&self, stat: StatId) -> f64 {
        self.arrays.raw_more(stat)
    }

    /// Return a total value.
    #[inline]
    #[must_use]
    pub fn total(&self, stat: StatId) -> f64 {
        self.arrays.total(stat)
    }

    /// Return a boolean flag.
    #[inline]
    #[must_use]
    pub fn flag(&self, stat: StatId) -> bool {
        self.arrays.flag(stat)
    }
}

/// Immutable evaluated state produced by `prepare_snapshot`.
#[derive(Debug, Clone)]
pub struct DenseSnapshot {
    /// Unique snapshot id used by [`ScratchEval`] to decide between a full
    /// copy and an incremental reset.
    pub id: u64,
    /// Dense arrays.
    pub arrays: ModDbArrays,
    /// Stat-scaled modifiers.
    pub dynamic: Vec<DynamicMod>,
    /// Flag/keyword/tag filtered modifier buffer.
    pub conditional: Vec<CompiledMod>,
    /// Condition lookup.
    pub conditions: ConditionTable,
    /// Multiplier lookup.
    pub multipliers: MultiplierTable,
}

impl DenseSnapshot {
    /// Sum a base value.
    #[inline]
    #[must_use]
    pub fn sum_base(&self, stat: StatId) -> f64 {
        self.arrays.base(stat)
    }

    /// Sum an increased percentage.
    #[inline]
    #[must_use]
    pub fn sum_inc(&self, stat: StatId) -> f64 {
        self.arrays.inc(stat)
    }

    /// Return the rounded more product.
    #[inline]
    #[must_use]
    pub fn more(&self, stat: StatId) -> f64 {
        self.arrays.more(stat)
    }

    /// Return the raw more product.
    #[inline]
    #[must_use]
    pub fn raw_more(&self, stat: StatId) -> f64 {
        self.arrays.raw_more(stat)
    }

    /// Return a total value.
    #[inline]
    #[must_use]
    pub fn total(&self, stat: StatId) -> f64 {
        self.arrays.total(stat)
    }

    /// Return a boolean flag.
    #[inline]
    #[must_use]
    pub fn flag(&self, stat: StatId) -> bool {
        self.arrays.flag(stat)
    }

    /// Read a condition by interned id.
    #[inline]
    #[must_use]
    pub fn condition(&self, var_id: u32) -> bool {
        self.conditions.get(var_id)
    }

    /// Sum a modifier from the conditional buffer for an explicit context.
    ///
    /// This queries only flag/keyword/tag filtered mods. The main dense arrays
    /// already contain the snapshot context's contributions.
    #[must_use]
    pub fn sum_filtered(
        &self,
        ir: &GameIr,
        stat: StatId,
        mod_type: ModType,
        ctx: EvalContext,
        conditions: &ConditionTable,
    ) -> f64 {
        let applier = ModApplier::new(ctx, conditions);
        let mut total = 0.0;
        for compiled in &self.conditional {
            if compiled.stat_id() != stat || compiled.mod_type != mod_type {
                continue;
            }
            match applier.classify(ir, *compiled) {
                ModDisposition::Apply(modifier) => total += f64::from(modifier.value),
                ModDisposition::Dynamic(dynamic) => {
                    if let Some(value) =
                        dynamic.evaluate(&self.arrays, &self.multipliers, &ResourcePools::default())
                    {
                        total += value;
                    }
                }
                ModDisposition::SlotLocal { .. }
                | ModDisposition::AilmentMag { .. }
                | ModDisposition::Skip => {}
            }
        }
        total
    }

    /// Multiplicative product of a conditional-buffer modifier type.
    #[must_use]
    pub fn more_filtered(
        &self,
        ir: &GameIr,
        stat: StatId,
        ctx: EvalContext,
        conditions: &ConditionTable,
    ) -> f64 {
        let applier = ModApplier::new(ctx, conditions);
        let mut product = 1.0_f64;
        for compiled in &self.conditional {
            if compiled.stat_id() != stat || compiled.mod_type != ModType::More {
                continue;
            }
            if let ModDisposition::Apply(modifier) = applier.classify(ir, *compiled) {
                product *= 1.0 + f64::from(modifier.value) / 100.0;
            }
        }
        lua_round_dec(product, 2)
    }

    /// Check a conditional-buffer flag for an explicit context.
    #[must_use]
    pub fn flag_filtered(
        &self,
        ir: &GameIr,
        stat: StatId,
        ctx: EvalContext,
        conditions: &ConditionTable,
    ) -> bool {
        let applier = ModApplier::new(ctx, conditions);
        self.conditional.iter().any(|compiled| {
            compiled.stat_id() == stat
                && compiled.mod_type == ModType::Flag
                && compiled.value != 0.0
                && matches!(applier.classify(ir, *compiled), ModDisposition::Apply(_))
        })
    }
}

/// Reusable evaluation workspace with dirty-stat tracking.
///
/// Resetting from the same snapshot touches only the slots that were modified,
/// making incremental tree deltas `O(|delta|)`.
#[derive(Debug, Clone)]
pub struct ScratchEval {
    /// Working dense arrays.
    pub arrays: ModDbArrays,
    /// Dirty slot indices.
    pub dirty: Vec<u16>,
    /// Bitset mirror of `dirty`.
    pub dirty_bits: Box<[u64]>,
    /// Whether any slot-local defence modifiers were applied to this scratchpad.
    pub slot_dirty: bool,
    /// Whether any ailment-specific magnitude modifiers were applied to this scratchpad.
    pub ailment_dirty: bool,
    /// Whether `multipliers` was mutated during dynamic fixpoint evaluation.
    pub multipliers_dirty: bool,
    /// Snapshot this scratch was last synchronised with.
    pub snapshot_id: u64,
    /// Working condition table.
    pub conditions: ConditionTable,
    /// Working multiplier table.
    pub multipliers: MultiplierTable,
    /// Values applied by the current dynamic pass, in application order (`ailment_mask == 0` for normal).
    pub dynamic_trace: Vec<(u16, ModType, f64, u8)>,
    /// Reusable storage for pass-1 dynamic values.
    pub dynamic_values: Vec<f64>,
    /// Reusable storage for pass-2 fixpoint check dynamic values.
    pub dynamic_values_next: Vec<f64>,
}

impl Default for ScratchEval {
    fn default() -> Self {
        Self::new()
    }
}

impl ScratchEval {
    /// Pre-allocate the dense workspace once.
    #[must_use]
    pub fn new() -> Self {
        Self {
            arrays: ModDbArrays::new(),
            dirty: Vec::with_capacity(STAT_COUNT),
            dirty_bits: vec![0; WORD_COUNT].into_boxed_slice(),
            snapshot_id: u64::MAX,
            slot_dirty: false,
            ailment_dirty: false,
            multipliers_dirty: false,
            conditions: ConditionTable::with_capacity(512),
            multipliers: MultiplierTable::with_capacity(512),
            dynamic_trace: Vec::with_capacity(1024),
            dynamic_values: Vec::with_capacity(1024),
            dynamic_values_next: Vec::with_capacity(1024),
        }
    }

    /// Mark a slot dirty exactly once.
    #[inline]
    pub fn mark_dirty(&mut self, index: usize) {
        let word = index / WORD_BITS;
        let mask = 1_u64 << (index % WORD_BITS);
        if self.dirty_bits[word] & mask == 0 {
            self.dirty_bits[word] |= mask;
            if self.dirty.len() < STAT_COUNT {
                self.dirty.push(index as u16);
            }
        }
    }

    /// Restore the workspace from a snapshot.
    ///
    /// When the snapshot is unchanged this restores only the dirty slots. A
    /// different snapshot triggers a one-time full copy.
    pub fn reset_from_snapshot(&mut self, snapshot: &DenseSnapshot) {
        self.dynamic_trace.clear();
        if self.snapshot_id != snapshot.id {
            self.arrays.copy_from(&snapshot.arrays);
            self.conditions.copy_from(&snapshot.conditions);
            self.multipliers.copy_from(&snapshot.multipliers);
            self.snapshot_id = snapshot.id;
            let needed = snapshot.dynamic.len() + 64;
            if self.dynamic_trace.capacity() < needed {
                self.dynamic_trace
                    .reserve(needed - self.dynamic_trace.len());
            }
            if self.dynamic_values.capacity() < needed {
                self.dynamic_values
                    .reserve(needed - self.dynamic_values.len());
            }
            if self.dynamic_values_next.capacity() < needed {
                self.dynamic_values_next
                    .reserve(needed - self.dynamic_values_next.len());
            }
            for word in &mut self.dirty_bits {
                *word = 0;
            }
            self.dirty.clear();
            self.slot_dirty = false;
            self.ailment_dirty = false;
            self.multipliers_dirty = false;
            return;
        }
        if self.multipliers_dirty {
            self.multipliers.copy_from(&snapshot.multipliers);
            self.multipliers_dirty = false;
        }
        if self.slot_dirty {
            self.arrays.slot_inc = snapshot.arrays.slot_inc;
            self.arrays.slot_more = snapshot.arrays.slot_more;
            self.slot_dirty = false;
        }
        if self.ailment_dirty {
            self.arrays.ailment_mag_inc = snapshot.arrays.ailment_mag_inc;
            self.arrays.ailment_mag_more = snapshot.arrays.ailment_mag_more;
            self.ailment_dirty = false;
        }
        for index in 0..self.dirty.len() {
            let slot = self.dirty[index] as usize;
            self.arrays.restore_slot(&snapshot.arrays, slot);
            self.dirty_bits[slot / WORD_BITS] &= !(1_u64 << (slot % WORD_BITS));
        }
        self.dirty.clear();
    }

    /// Apply a modifier to the working arrays and mark its slot dirty.
    #[inline]
    pub fn apply_index(&mut self, index: usize, mod_type: ModType, value: f64) {
        self.arrays.apply_index(index, mod_type, value);
        self.mark_dirty(index);
    }

    /// Apply a dynamic value and remember it so the pass can be rolled back.
    #[inline]
    pub fn apply_dynamic_tracked(&mut self, index: usize, mod_type: ModType, value: f64) {
        self.apply_index(index, mod_type, value);
        if let Ok(index) = u16::try_from(index) {
            self.dynamic_trace.push((index, mod_type, value, 0));
        }
    }

    /// Apply a dynamic modifier (supporting `ailment_mask != 0`) and record it for rollback.
    #[inline]
    pub fn apply_dynamic_mod_tracked(&mut self, dynamic: &DynamicMod, value: f64) {
        if dynamic.ailment_mask != 0 {
            self.apply_ailment_mag(dynamic.mod_type, value, dynamic.ailment_mask);
            self.dynamic_trace
                .push((dynamic.stat, dynamic.mod_type, value, dynamic.ailment_mask));
        } else {
            self.apply_dynamic_tracked(dynamic.stat as usize, dynamic.mod_type, value);
        }
    }

    /// Undo every value applied by the current dynamic pass.
    pub fn rollback_dynamic(&mut self) {
        for idx in (0..self.dynamic_trace.len()).rev() {
            let (index, mod_type, value, ailment_mask) = self.dynamic_trace[idx];
            if ailment_mask != 0 {
                self.arrays
                    .remove_ailment_mag(mod_type, value, ailment_mask);
                self.ailment_dirty = true;
            } else {
                self.arrays.remove_index(index as usize, mod_type, value);
                self.mark_dirty(index as usize);
            }
        }
        self.dynamic_trace.clear();
    }

    /// Apply a slot-local defence modifier and mark slot arrays dirty.
    #[inline]
    pub fn apply_slot_local(&mut self, compiled: CompiledMod, slot_mask: u8) {
        self.arrays.apply_slot_local(compiled, slot_mask);
        self.slot_dirty = true;
    }

    /// Remove a slot-local defence modifier and mark slot arrays dirty.
    #[inline]
    pub fn remove_slot_local(&mut self, compiled: CompiledMod, slot_mask: u8) {
        self.arrays.remove_slot_local(compiled, slot_mask);
        self.slot_dirty = true;
    }

    /// Apply an ailment-specific magnitude modifier and mark ailment arrays dirty.
    #[inline]
    pub fn apply_ailment_mag(&mut self, mod_type: ModType, value: f64, ailment_mask: u8) {
        self.arrays.apply_ailment_mag(mod_type, value, ailment_mask);
        self.ailment_dirty = true;
    }

    /// Remove an ailment-specific magnitude modifier and mark ailment arrays dirty.
    #[inline]
    pub fn remove_ailment_mag(&mut self, mod_type: ModType, value: f64, ailment_mask: u8) {
        self.arrays
            .remove_ailment_mag(mod_type, value, ailment_mask);
        self.ailment_dirty = true;
    }

    /// Apply a raw compiled modifier to the working arrays.
    #[inline]
    pub fn apply_compiled(&mut self, compiled: CompiledMod) {
        if compiled.mod_type == ModType::List {
            return;
        }
        let index = compiled.stat as usize;
        if index >= STAT_COUNT {
            return;
        }
        self.apply_index(index, compiled.mod_type, f64::from(compiled.value));
    }

    /// Remove a raw compiled modifier from the working arrays.
    #[inline]
    pub fn remove_compiled(&mut self, compiled: CompiledMod) {
        if compiled.mod_type == ModType::List {
            return;
        }
        let index = compiled.stat as usize;
        if index >= STAT_COUNT {
            return;
        }
        self.arrays
            .remove_index(index, compiled.mod_type, f64::from(compiled.value));
        self.mark_dirty(index);
    }

    /// Sum a base value.
    #[inline]
    #[must_use]
    pub fn sum_base(&self, stat: StatId) -> f64 {
        self.arrays.base(stat)
    }

    /// Sum an increased percentage.
    #[inline]
    #[must_use]
    pub fn sum_inc(&self, stat: StatId) -> f64 {
        self.arrays.inc(stat)
    }

    /// Return the rounded more product.
    #[inline]
    #[must_use]
    pub fn more(&self, stat: StatId) -> f64 {
        self.arrays.more(stat)
    }

    /// Return a total value.
    #[inline]
    #[must_use]
    pub fn total(&self, stat: StatId) -> f64 {
        self.arrays.total(stat)
    }

    /// Return a boolean flag.
    #[inline]
    #[must_use]
    pub fn flag(&self, stat: StatId) -> bool {
        self.arrays.flag(stat)
    }
}

#[cfg(test)]
mod tests {
    use pob_ir::{CompiledMod, ModType, StatId};

    use super::{ConditionTable, DenseSnapshot, EvalContext, ModDb, ModDbArrays, ScratchEval};

    fn modifier(stat: StatId, mod_type: ModType, value: f32) -> CompiledMod {
        CompiledMod {
            stat: stat.as_u16(),
            mod_type,
            value,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 0,
        }
    }

    #[test]
    fn dense_total_matches_pob_formula() {
        let mut arrays = ModDbArrays::new();
        arrays.add_base(StatId::Life, 100.0);
        arrays.add_inc(StatId::Life, 50.0);
        arrays.add_inc(StatId::Life, 25.0);
        arrays.mul_more(StatId::Life, 1.2);
        arrays.mul_more(StatId::Life, 0.9);
        let expected = 100.0 * 1.75 * 1.08;
        assert!((arrays.total(StatId::Life) - expected).abs() < 1e-4);
    }

    #[test]
    fn override_bypasses_base_inc_more() {
        let mut arrays = ModDbArrays::new();
        arrays.add_base(StatId::Mana, 100.0);
        arrays.add_inc(StatId::Mana, 100.0);
        arrays.set_override(StatId::Mana, 250.0);
        assert_eq!(arrays.total(StatId::Mana), 250.0);
    }

    #[test]
    fn max_and_min_clamp_total() {
        let mut arrays = ModDbArrays::new();
        arrays.add_base(StatId::FireResist, 120.0);
        arrays.set_max(StatId::FireResist, 90.0);
        assert_eq!(arrays.total(StatId::FireResist), 90.0);
        arrays.add_base(StatId::FireResist, -500.0);
        arrays.set_min(StatId::FireResist, -200.0);
        assert_eq!(arrays.total(StatId::FireResist), -200.0);
    }

    #[test]
    fn scratch_reset_only_restores_dirty_slots() {
        let mut db = ModDb::new();
        db.arrays.add_base(StatId::Life, 500.0);
        db.arrays.add_base(StatId::Dex, 100.0);
        let snapshot = DenseSnapshot {
            id: 7,
            arrays: db.arrays,
            dynamic: Vec::new(),
            conditional: Vec::new(),
            conditions: ConditionTable::new(4),
            multipliers: super::MultiplierTable::new(4),
        };
        let mut scratch = ScratchEval::new();
        scratch.reset_from_snapshot(&snapshot);
        scratch.apply_index(StatId::Life.as_u16() as usize, ModType::Base, 250.0);
        assert_eq!(scratch.total(StatId::Life), 750.0);
        assert_eq!(scratch.dirty.len(), 1);
        scratch.reset_from_snapshot(&snapshot);
        assert_eq!(scratch.total(StatId::Life), 500.0);
        assert!(scratch.dirty.is_empty());
    }

    #[test]
    fn conditional_mods_are_retained_and_context_filtered() {
        let mut db = ModDb::new();
        let ctx = EvalContext::default();
        let mut conditions = ConditionTable::new(0);
        let mut modifier = modifier(StatId::Damage, ModType::Inc, 20.0);
        modifier.flags = pob_ir::ModFlags::Attack.bits();
        db.add_mod(
            &pob_ir::schema::GameIr::compile(&pob_ir::schema::RawIrDump::default()),
            modifier,
            ctx,
            &mut conditions,
        );
        assert_eq!(db.conditional.len(), 1);
        assert_eq!(db.total(StatId::Damage), 0.0);
    }

    #[test]
    fn conditional_buffer_queries_respect_flags() {
        use super::{DenseSnapshot, EvalContext, MultiplierTable};
        use pob_ir::ModFlags;

        let ir = pob_ir::schema::GameIr::compile(&pob_ir::schema::RawIrDump::default());
        let mut conditional_mod = modifier(StatId::Damage, ModType::Inc, 25.0);
        conditional_mod.flags = ModFlags::Attack.bits();
        let conditions = ConditionTable::new(0);
        let snapshot = DenseSnapshot {
            id: 1,
            arrays: ModDbArrays::new(),
            dynamic: Vec::new(),
            conditional: vec![conditional_mod],
            conditions: ConditionTable::new(0),
            multipliers: MultiplierTable::new(0),
        };
        let attack = EvalContext {
            mod_flags: ModFlags::Attack,
            ..EvalContext::default()
        };
        let spell = EvalContext {
            mod_flags: ModFlags::Spell,
            ..EvalContext::default()
        };
        assert_eq!(
            snapshot.sum_filtered(&ir, StatId::Damage, ModType::Inc, attack, &conditions),
            25.0
        );
        assert_eq!(
            snapshot.sum_filtered(&ir, StatId::Damage, ModType::Inc, spell, &conditions),
            0.0
        );
    }

    #[test]
    fn unconditional_mods_apply() {
        let ir = pob_ir::schema::GameIr::compile(&pob_ir::schema::RawIrDump::default());
        let mut db = ModDb::new();
        let mut conditions = ConditionTable::new(0);
        db.add_mod(
            &ir,
            modifier(StatId::Life, ModType::Base, 42.0),
            EvalContext::default(),
            &mut conditions,
        );
        assert_eq!(db.total(StatId::Life), 42.0);
    }
}
