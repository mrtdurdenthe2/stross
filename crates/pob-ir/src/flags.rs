//! Mod and keyword flag bits matching PoB2's `src/Data/Global.lua`.

use bitflags::bitflags;

bitflags! {
    /// `ModFlag` values from Path of Building 2.
    ///
    /// The numeric values are part of the data format and must not be
    /// reordered. New flags may only be appended from the vendor definition.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct ModFlags: u64 {
        // Damage modes.
        const Attack = 0x0000_0000_0000_0001;
        const Spell = 0x0000_0000_0000_0002;
        const Hit = 0x0000_0000_0000_0004;
        const Dot = 0x0000_0000_0000_0008;
        const Cast = 0x0000_0000_0000_0010;
        const Thorns = 0x0000_0000_0000_0020;

        // Damage sources.
        const Melee = 0x0000_0000_0000_0100;
        const Area = 0x0000_0000_0000_0200;
        const Projectile = 0x0000_0000_0000_0400;
        const SourceMask = 0x0000_0000_0000_0600;
        const Ailment = 0x0000_0000_0000_0800;
        const MeleeHit = 0x0000_0000_0000_1000;
        const Weapon = 0x0000_0000_0000_2000;

        // Weapon types.
        const Axe = 0x0000_0000_0001_0000;
        const Bow = 0x0000_0000_0002_0000;
        const Claw = 0x0000_0000_0004_0000;
        const Dagger = 0x0000_0000_0008_0000;
        const Mace = 0x0000_0000_0010_0000;
        const Staff = 0x0000_0000_0020_0000;
        const Sword = 0x0000_0000_0040_0000;
        const Wand = 0x0000_0000_0080_0000;
        const Unarmed = 0x0000_0000_0100_0000;
        const Fishing = 0x0000_0000_0200_0000;
        const Crossbow = 0x0000_0000_0400_0000;
        const Flail = 0x0000_0000_0800_0000;
        const Spear = 0x0000_0000_1000_0000;
        const Warstaff = 0x0000_0000_2000_0000;
        const Talisman = 0x0000_0000_4000_0000;

        // Weapon classes.
        const WeaponMelee = 0x0000_0001_0000_0000;
        const WeaponRanged = 0x0000_0002_0000_0000;
        const Weapon1H = 0x0000_0004_0000_0000;
        const Weapon2H = 0x0000_0008_0000_0000;
        const WeaponMask = 0x0000_000F_5FFF_0000;
    }
}

bitflags! {
    /// `KeywordFlag` values from Path of Building 2.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct KeywordFlags: u64 {
        // Skill keywords.
        const Aura = 0x0000_0001;
        const Curse = 0x0000_0002;
        const Warcry = 0x0000_0004;
        const Movement = 0x0000_0008;
        const Physical = 0x0000_0010;
        const Fire = 0x0000_0020;
        const Cold = 0x0000_0040;
        const Lightning = 0x0000_0080;
        const Chaos = 0x0000_0100;
        const Vaal = 0x0000_0200;
        const Bow = 0x0000_0400;
        const Arrow = 0x0000_0800;

        // Skill types.
        const Trap = 0x0000_1000;
        const Mine = 0x0000_2000;
        const Totem = 0x0000_4000;
        const Minion = 0x0000_8000;
        const Attack = 0x0001_0000;
        const Spell = 0x0002_0000;
        const Hit = 0x0004_0000;
        const Ailment = 0x0008_0000;
        const Brand = 0x0010_0000;

        // Other effects.
        const Poison = 0x0020_0000;
        const Bleed = 0x0040_0000;
        const Ignite = 0x0080_0000;

        // Damage over time types.
        const PhysicalDot = 0x0100_0000;
        const LightningDot = 0x0200_0000;
        const ColdDot = 0x0400_0000;
        const FireDot = 0x0800_0000;
        const ChaosDot = 0x1000_0000;

        /// Changes keyword matching from "any" to "all".
        const MatchAll = 0x4000_0000;
    }
}

/// PoB2 requires every bit set in the mod's `ModFlag` mask to be present on
/// the skill for the mod to apply (`(skillFlags & modFlags) == modFlags`).
#[inline]
pub fn match_mod_flags(skill_flags: ModFlags, mod_flags: ModFlags) -> bool {
    skill_flags.contains(mod_flags)
}

/// Match keyword flags using PoB2's `MatchKeywordFlags` semantics.
///
/// By default a mod applies when *any* requested keyword is present. If the
/// mod carries [`KeywordFlags::MatchAll`], every requested keyword must be
/// present instead. The `MatchAll` bit itself is never matched.
#[inline]
pub fn match_keyword_flags(skill_keywords: KeywordFlags, mod_keywords: KeywordFlags) -> bool {
    const MATCH_ALL: u64 = KeywordFlags::MatchAll.bits();
    const RELEVANT_MASK: u64 = !MATCH_ALL;

    let mod_bits = mod_keywords.bits() & RELEVANT_MASK;
    let skill_bits = skill_keywords.bits() & RELEVANT_MASK;

    if mod_keywords.contains(KeywordFlags::MatchAll) {
        skill_bits & mod_bits == mod_bits
    } else {
        mod_bits == 0 || skill_bits & mod_bits != 0
    }
}

#[cfg(test)]
mod tests {
    use super::{KeywordFlags, ModFlags, match_keyword_flags, match_mod_flags};

    #[test]
    fn mod_flags_require_all_mod_bits() {
        let skill = ModFlags::Attack | ModFlags::Hit | ModFlags::Spell;
        let required = ModFlags::Attack | ModFlags::Hit;

        assert!(match_mod_flags(skill, required));
        assert!(!match_mod_flags(ModFlags::Attack, required));
        assert!(match_mod_flags(skill, ModFlags::empty()));
        assert!(!match_mod_flags(ModFlags::empty(), ModFlags::Attack));
    }

    #[test]
    fn mod_flag_bits_match_vendor_values() {
        assert_eq!(ModFlags::Attack.bits(), 0x1);
        assert_eq!(ModFlags::Spell.bits(), 0x2);
        assert_eq!(ModFlags::Dot.bits(), 0x8);
        assert_eq!(ModFlags::Melee.bits(), 0x100);
        assert_eq!(ModFlags::Projectile.bits(), 0x400);
        assert_eq!(ModFlags::Weapon.bits(), 0x2000);
        assert_eq!(ModFlags::Axe.bits(), 0x1_0000);
        assert_eq!(ModFlags::Talisman.bits(), 0x4000_0000);
        assert_eq!(ModFlags::WeaponMelee.bits(), 0x1_0000_0000);
        assert_eq!(ModFlags::Weapon2H.bits(), 0x8_0000_0000);
        assert_eq!(ModFlags::WeaponMask.bits(), 0x000F_5FFF_0000);
    }

    #[test]
    fn keyword_flags_match_any_by_default() {
        let skill = KeywordFlags::Attack | KeywordFlags::Fire;
        let physical_or_fire = KeywordFlags::Physical | KeywordFlags::Fire;

        assert!(match_keyword_flags(skill, physical_or_fire));
        assert!(!match_keyword_flags(KeywordFlags::Attack, physical_or_fire));
        assert!(match_keyword_flags(skill, KeywordFlags::empty()));
    }

    #[test]
    fn keyword_flags_can_require_all() {
        let skill = KeywordFlags::Attack | KeywordFlags::Fire | KeywordFlags::Hit;
        let required = KeywordFlags::Attack | KeywordFlags::Fire | KeywordFlags::MatchAll;

        assert!(match_keyword_flags(skill, required));
        assert!(!match_keyword_flags(
            KeywordFlags::Attack | KeywordFlags::MatchAll,
            required
        ));
    }

    #[test]
    fn keyword_flag_bits_match_vendor_values() {
        assert_eq!(KeywordFlags::Aura.bits(), 0x1);
        assert_eq!(KeywordFlags::Physical.bits(), 0x10);
        assert_eq!(KeywordFlags::MatchAll.bits(), 0x4000_0000);
        assert_eq!(KeywordFlags::ChaosDot.bits(), 0x1000_0000);
    }
}
