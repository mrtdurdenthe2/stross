//! Compact, cache-friendly modifier representations.

use crate::stat_ids::StatId;

/// PoB2 modifier application type.
#[repr(u8)]
#[derive(
    Debug,
    Default,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
pub enum ModType {
    /// Additive base value.
    #[default]
    Base = 0,
    /// Additive increased/reduced value.
    Inc = 1,
    /// Multiplicative more/less value.
    More = 2,
    /// Replaces other values for the stat.
    Override = 3,
    /// Boolean flag.
    Flag = 4,
    /// List entry (for example, supported skill names).
    List = 5,
    /// Upper bound.
    Max = 6,
    /// Lower bound.
    Min = 7,
}

impl ModType {
    /// Parse a PoB2 `mod.type` string.
    #[must_use]
    pub fn from_pob_str(value: &str) -> Option<Self> {
        match value {
            "BASE" => Some(Self::Base),
            "INC" => Some(Self::Inc),
            "MORE" => Some(Self::More),
            "OVERRIDE" => Some(Self::Override),
            "FLAG" => Some(Self::Flag),
            "LIST" => Some(Self::List),
            "MAX" => Some(Self::Max),
            "MIN" => Some(Self::Min),
            _ => None,
        }
    }

    /// Return the PoB2 `mod.type` string.
    #[must_use]
    pub const fn as_pob_str(self) -> &'static str {
        match self {
            Self::Base => "BASE",
            Self::Inc => "INC",
            Self::More => "MORE",
            Self::Override => "OVERRIDE",
            Self::Flag => "FLAG",
            Self::List => "LIST",
            Self::Max => "MAX",
            Self::Min => "MIN",
        }
    }

    /// Reconstruct from the stored discriminant.
    #[must_use]
    pub const fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Inc,
            2 => Self::More,
            3 => Self::Override,
            4 => Self::Flag,
            5 => Self::List,
            6 => Self::Max,
            7 => Self::Min,
            _ => Self::Base,
        }
    }
}

/// A modifier compiled into the flat [`GameIr`](crate::schema::GameIr) arena.
///
/// `tag_offset`/`tag_len` reference the sibling `tags` arena. Keeping the stat
/// as a plain `u16` makes this struct trivially copyable and keeps the rkyv
/// layout predictable. Use [`CompiledMod::stat_id`] when a typed value is more
/// convenient.
#[derive(Debug, Clone, Copy, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct CompiledMod {
    /// Discriminant of the modifier's [`StatId`].
    pub stat: u16,
    /// How the value is applied.
    pub mod_type: ModType,
    /// Numeric value.
    pub value: f32,
    /// Required `ModFlag` bits.
    pub flags: u64,
    /// Keyword flags for the modifier.
    pub keyword_flags: u64,
    /// Start index in the tag arena.
    pub tag_offset: u32,
    /// Number of tags in the tag arena.
    pub tag_len: u16,
}

impl CompiledMod {
    /// Return the modifier's stat as a typed [`StatId`].
    #[inline]
    #[must_use]
    pub fn stat_id(&self) -> StatId {
        StatId::from_u16(self.stat)
    }

    /// Return the modifier's tags if the caller supplies the tag arena.
    #[must_use]
    pub fn tags<'a>(&self, arena: &'a [Tag]) -> &'a [Tag] {
        let start = self.tag_offset as usize;
        let end = start.saturating_add(self.tag_len as usize);
        arena.get(start..end).unwrap_or(&[])
    }
}

/// Slot bitmask constants for [`Tag::SlotName`].
pub const SLOT_HELMET: u8 = 1 << 0;
/// Slot bit for `Body Armour`.
pub const SLOT_BODY_ARMOUR: u8 = 1 << 1;
/// Slot bit for `Gloves`.
pub const SLOT_GLOVES: u8 = 1 << 2;
/// Slot bit for `Boots`.
pub const SLOT_BOOTS: u8 = 1 << 3;
/// Slot bit for `Weapon 2` (shield/focus/offhand).
pub const SLOT_WEAPON_2: u8 = 1 << 4;
/// Slot bit for `Weapon 1`.
pub const SLOT_WEAPON_1: u8 = 1 << 5;

/// Convert a comma-separated PoB2 slot name list into a [`Tag::SlotName`] bitmask.
#[must_use]
pub fn slot_mask_from_names(names: &str) -> u8 {
    let mut mask = 0_u8;
    for part in names.split(',') {
        match part.trim() {
            "Helmet" => mask |= SLOT_HELMET,
            "Body Armour" => mask |= SLOT_BODY_ARMOUR,
            "Gloves" => mask |= SLOT_GLOVES,
            "Boots" => mask |= SLOT_BOOTS,
            "Weapon 2" => mask |= SLOT_WEAPON_2,
            "Weapon 1" => mask |= SLOT_WEAPON_1,
            _ => {}
        }
    }
    mask
}

/// A condition or scaling rule attached to a modifier.
///
/// All strings are interned into [`GameIr::tag_strings`](crate::schema::GameIr::tag_strings),
/// so this enum is `Copy` and contains no heap pointers.
#[derive(Debug, Clone, Copy, PartialEq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(archived = ArchivedModTag)]
pub enum Tag {
    /// A configuration condition, optionally negated.
    Condition {
        /// Interned variable name.
        var_id: u32,
        /// Whether the condition is negated.
        neg: bool,
    },
    /// A condition on a specific actor.
    ActorCondition {
        /// Interned actor name.
        actor_id: u32,
        /// Interned variable name.
        var_id: u32,
        /// Whether the condition is negated.
        neg: bool,
    },
    /// A skill type condition.
    SkillType {
        /// PoB2 skill type id.
        skill_type: u16,
        /// Whether the condition is negated.
        neg: bool,
    },
    /// Any-of skill type condition (`skillTypeList`). Non-zero entries are OR'd.
    SkillTypeList {
        /// Up to 4 PoB2 skill type ids (`0` = unused).
        skill_types: [u16; 4],
        /// Whether the condition is negated.
        neg: bool,
    },
    /// Equipment slot condition (`SlotName` / `slotNameList`).
    SlotName {
        /// Bitmask of `SLOT_*` flags.
        slot_mask: u8,
        /// Whether the condition is negated.
        neg: bool,
    },
    /// At least one of the given mod flags must be present.
    ModFlagOr {
        /// Flag mask.
        flags: u64,
    },
    /// A stat must be above or below a threshold.
    StatThreshold {
        /// Discriminant of the threshold stat.
        stat: u16,
        /// Threshold value.
        threshold: f32,
        /// Whether the comparison is negated.
        neg: bool,
    },
    /// Scale the value by a stat.
    PerStat {
        /// Discriminant of the scaling stat.
        stat: u16,
        /// Divisor applied to the stat.
        div: f32,
        /// Maximum multiplier.
        limit: f32,
    },
    /// Scale the value by a percentage of a stat (`PercentStat`).
    PercentStat {
        /// Discriminant of the scaling stat.
        stat: u16,
        /// Percentage applied to the stat (`percent / 100.0`).
        percent: f32,
        /// Maximum multiplier (`0.0` = unlimited).
        limit: f32,
        /// Whether to floor the intermediate multiplier (`percent / 100 * stat`).
        floor: bool,
    },
    /// Scale the value by a multiplier variable.
    Multiplier {
        /// Interned multiplier name.
        var_id: u32,
        /// Divisor applied to the multiplier.
        div: f32,
        /// Maximum multiplier.
        limit: f32,
        /// Optional interned multiplier variable providing the limit (`u32::MAX` = none).
        limit_var_id: u32,
    },
    /// Gate the modifier on a multiplier threshold (`MultiplierThreshold`).
    MultiplierThreshold {
        /// Interned actor name (`u32::MAX` for player).
        actor_id: u32,
        /// Interned multiplier variable name.
        var_id: u32,
        /// Threshold value.
        threshold: f32,
        /// When true, fails if multiplier > threshold (`upper`); otherwise `< threshold`.
        upper: bool,
    },
    /// Any-of condition (`varList`) on the player (`actor_id == u32::MAX`) or a named actor.
    ConditionAny {
        /// Interned actor name (`u32::MAX` for player `Condition`).
        actor_id: u32,
        /// Up to 8 interned variable ids (`u32::MAX` = unused).
        var_ids: [u32; 8],
        /// Whether the condition is negated.
        neg: bool,
    },
    /// Scale the value by the sum of up to 3 stats (`PerStat` with `statList`).
    PerStatList {
        /// Discriminants of the scaling stats (`0` = unused).
        stats: [u16; 3],
        /// Divisor applied to the summed stat total.
        div: f32,
        /// Maximum multiplier.
        limit: f32,
    },
    /// Piecewise-linear multiplier ramp by enemy distance.
    DistanceRamp {
        /// Distance thresholds.
        dists: [f32; 3],
        /// Multiplier factors at each threshold.
        mults: [f32; 3],
        /// Number of populated points (0..=3).
        len: u8,
    },
    /// Restrict to one weapon set.
    WeaponSet {
        /// Weapon set number.
        set: u8,
    },
    /// Apply a global effect.
    GlobalEffect {
        /// Interned effect type name.
        effect_type_id: u32,
    },
    /// A tag that is not yet supported by the native evaluator.
    Unsupported {
        /// Interned original tag type name.
        kind_id: u32,
    },
    /// Explicitly global item modifier; never folded into the item's base stats.
    Global,
}

#[cfg(test)]
mod tests {
    use super::{CompiledMod, ModType, Tag};
    use crate::stat_ids::StatId;

    #[test]
    fn mod_type_strings_round_trip() {
        for value in [
            ModType::Base,
            ModType::Inc,
            ModType::More,
            ModType::Override,
            ModType::Flag,
            ModType::List,
            ModType::Max,
            ModType::Min,
        ] {
            assert_eq!(ModType::from_pob_str(value.as_pob_str()), Some(value));
            assert_eq!(ModType::from_u8(value as u8), value);
        }
        assert_eq!(ModType::from_pob_str("bogus"), None);
    }

    #[test]
    fn mod_is_copy_and_cache_friendly() {
        let value = CompiledMod {
            stat: StatId::Life.as_u16(),
            mod_type: ModType::Base,
            value: 42.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 0,
            tag_len: 1,
        };
        let copy = value;
        assert_eq!(copy, value);
        assert_eq!(copy.stat_id(), StatId::Life);
        assert!(core::mem::size_of::<CompiledMod>() <= 32);
    }

    #[test]
    fn tags_are_copy_and_have_no_heap_payload() {
        let tag = Tag::Condition {
            var_id: 7,
            neg: true,
        };
        let copy = tag;
        assert_eq!(copy, tag);
        assert!(core::mem::size_of::<Tag>() <= 48);
    }

    #[test]
    fn tag_slice_uses_arena_bounds() {
        let mods = [CompiledMod {
            stat: 0,
            mod_type: ModType::Flag,
            value: 1.0,
            flags: 0,
            keyword_flags: 0,
            tag_offset: 1,
            tag_len: 2,
        }];
        let tags = [
            Tag::WeaponSet { set: 0 },
            Tag::WeaponSet { set: 1 },
            Tag::WeaponSet { set: 2 },
        ];
        let selected = mods[0].tags(&tags);
        assert_eq!(
            selected,
            &[Tag::WeaponSet { set: 1 }, Tag::WeaponSet { set: 2 }]
        );
    }
}
