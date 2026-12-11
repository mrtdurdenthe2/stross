//! Legality checks and keystone downside flags.

use crate::input::MAX_CHARMS;
use crate::weapon::{EquipmentSet, ItemSlot, MAX_CATALYST_QUALITY};

/// Maximum number of violations kept in the allocation-free report.
pub const MAX_VIOLATIONS: usize = 32;

/// Maximum support tier represented by the IR (III is encoded as 5).
pub const MAX_SUPPORT_TIER: u16 = 5;

/// A build legality violation.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub enum LegalityViolation {
    /// No violation.
    #[default]
    None,
    /// An item has more than three prefixes.
    TooManyPrefixes {
        /// Slot holding the item.
        slot: ItemSlot,
        /// Number of prefixes.
        count: u8,
    },
    /// An item has more than three suffixes.
    TooManySuffixes {
        /// Slot holding the item.
        slot: ItemSlot,
        /// Number of suffixes.
        count: u8,
    },
    /// The character level is below an item's requirement.
    ItemLevelRequirement {
        /// Slot holding the item.
        slot: ItemSlot,
        /// Required level.
        required: u16,
    },
    /// An attribute requirement is not met.
    AttributeRequirement {
        /// Slot holding the item.
        slot: ItemSlot,
        /// Which attribute (0 = strength, 1 = dexterity, 2 = intelligence).
        attribute: u8,
        /// Required value.
        required: u16,
        /// Current value.
        actual: u16,
    },
    /// A gem's attribute requirement is not met.
    GemAttributeRequirement {
        /// Which attribute (0 = strength, 1 = dexterity, 2 = intelligence).
        attribute: u8,
        /// Required value.
        required: u16,
        /// Current value.
        actual: u16,
    },
    /// The gem level requires a higher character level.
    GemLevelRequirement {
        /// Required character level.
        required: u16,
    },
    /// An uncut gem tier is not unlocked yet.
    UncutGemTierLocked {
        /// Tier requested.
        tier: u16,
        /// Highest unlocked tier.
        unlocked: u16,
    },
    /// A support gem tier exceeds the allowed maximum.
    SupportTierExceeded {
        /// Support tier in the IR.
        tier: u16,
        /// Maximum allowed tier.
        max: u16,
    },
    /// More than one lineage support is enabled.
    LineageSupportLimit {
        /// Number of lineage supports.
        count: u8,
    },
    /// Spirit is over-reserved.
    NegativeUnreservedSpirit {
        /// Unreserved spirit.
        unreserved: f64,
    },
    /// More than the allowed number of utility charms are equipped.
    TooManyCharms {
        /// Equipped charms.
        count: u8,
        /// Maximum allowed charms.
        max: u8,
    },
    /// Jewellery catalyst quality exceeds the 40% cap.
    CatalystQualityExceeded {
        /// Slot holding the item.
        slot: ItemSlot,
        /// Requested quality.
        quality: u8,
        /// Maximum allowed quality.
        max: u8,
    },
    /// Sanctification roll multiplier is outside the legal `[0.80, 1.20]` band.
    InvalidSanctification {
        /// Slot holding the item.
        slot: ItemSlot,
    },
    /// Corrupted implicits were attached to a non-corrupted item.
    CorruptedImplicitWithoutCorruption {
        /// Slot holding the item.
        slot: ItemSlot,
    },
    /// Highway attribute pool assignments exceed available attribute nodes.
    AttributePoolOverflow {
        /// Number of assigned attribute nodes.
        assigned: u32,
        /// Number of available attribute nodes.
        available: u32,
    },
    /// The skill's life cost is at least the character's maximum life.
    SkillLifeCostExceedsLife {
        /// Life cost per cast.
        cost: f64,
        /// Maximum life.
        life: f64,
    },
    /// Life degen outpaces life recovery.
    UnsustainableLifeDegen {
        /// Life lost per second.
        degen: f64,
        /// Net life recovery per second.
        recovery: f64,
    },
    /// Life degen is active with only one point of life (e.g. Chaos Inoculation).
    LifeDegenWithOneLife {
        /// Life lost per second.
        degen: f64,
    },
    /// A keystone downside is active.
    KeystoneDownside {
        /// Downside kind.
        kind: KeystoneDownside,
    },
}

/// Keystone downsides surfaced as legality / build warnings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum KeystoneDownside {
    /// Unwavering Stance disables dodge roll.
    #[default]
    DodgeRollDisabled,
    /// Vaal Pact disables life flasks.
    LifeFlasksDisabled,
    /// Chaos Inoculation sets life to one and grants chaos immunity.
    LifeIsOneChaosImmune,
    /// Blood Magic removes mana.
    BloodMagic,
    /// Cannot evade attacks.
    CannotEvade,
    /// Cannot block attacks.
    CannotBlock,
    /// Cannot deal critical strikes.
    CannotCrit,
}

/// Allocation-free legality report.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LegalityReport {
    violations: [LegalityViolation; MAX_VIOLATIONS],
    len: u8,
    truncated: bool,
}

impl Default for LegalityReport {
    fn default() -> Self {
        Self {
            violations: [LegalityViolation::None; MAX_VIOLATIONS],
            len: 0,
            truncated: false,
        }
    }
}

impl LegalityReport {
    /// Create an empty report.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a violation, ignoring overflow.
    pub fn push(&mut self, violation: LegalityViolation) {
        let index = self.len as usize;
        if index < MAX_VIOLATIONS {
            self.violations[index] = violation;
            self.len += 1;
        } else {
            self.truncated = true;
        }
    }

    /// Number of recorded violations.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    /// Whether the report is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether the build is legal.
    #[must_use]
    pub fn is_legal(&self) -> bool {
        self.len == 0
    }

    /// Whether violations were dropped because the report was full.
    #[must_use]
    pub fn is_truncated(&self) -> bool {
        self.truncated
    }

    /// Iterate over the recorded violations.
    pub fn iter(&self) -> impl Iterator<Item = &LegalityViolation> {
        self.violations[..self.len as usize].iter()
    }
}

/// Computed keystone state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct KeystoneState {
    /// Unwavering Stance: dodge roll disabled.
    pub dodge_roll_disabled: bool,
    /// Vaal Pact: life flasks disabled.
    pub life_flasks_disabled: bool,
    /// Chaos Inoculation: life is one and chaos damage is ignored.
    pub life_is_one_chaos_immune: bool,
    /// Blood Magic.
    pub blood_magic: bool,
    /// Cannot evade.
    pub cannot_evade: bool,
    /// Cannot block.
    pub cannot_block: bool,
    /// Cannot crit.
    pub cannot_crit: bool,
    /// Whether Chaos Inoculation is active.
    pub chaos_inoculation: bool,
    /// Whether Unwavering Stance is active.
    pub unwavering_stance: bool,
    /// Whether Vaal Pact is active.
    pub vaal_pact: bool,
}

impl KeystoneState {
    /// Append downside violations for every active keystone.
    pub fn append_violations(&self, report: &mut LegalityReport) {
        if self.dodge_roll_disabled {
            report.push(LegalityViolation::KeystoneDownside {
                kind: KeystoneDownside::DodgeRollDisabled,
            });
        }
        if self.life_flasks_disabled {
            report.push(LegalityViolation::KeystoneDownside {
                kind: KeystoneDownside::LifeFlasksDisabled,
            });
        }
        if self.life_is_one_chaos_immune {
            report.push(LegalityViolation::KeystoneDownside {
                kind: KeystoneDownside::LifeIsOneChaosImmune,
            });
        }
        if self.blood_magic {
            report.push(LegalityViolation::KeystoneDownside {
                kind: KeystoneDownside::BloodMagic,
            });
        }
        if self.cannot_evade {
            report.push(LegalityViolation::KeystoneDownside {
                kind: KeystoneDownside::CannotEvade,
            });
        }
        if self.cannot_block {
            report.push(LegalityViolation::KeystoneDownside {
                kind: KeystoneDownside::CannotBlock,
            });
        }
        if self.cannot_crit {
            report.push(LegalityViolation::KeystoneDownside {
                kind: KeystoneDownside::CannotCrit,
            });
        }
    }
}

/// Validate item affix counts.
pub fn validate_affix_counts(equipment: &EquipmentSet, report: &mut LegalityReport) {
    for (slot, item) in equipment.iter() {
        if item.prefix_count > 3 {
            report.push(LegalityViolation::TooManyPrefixes {
                slot,
                count: item.prefix_count,
            });
        }
        if item.suffix_count > 3 {
            report.push(LegalityViolation::TooManySuffixes {
                slot,
                count: item.suffix_count,
            });
        }
    }
}

/// Compact item requirement used by the hot path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ItemRequirement {
    /// Slot holding the item.
    pub slot: ItemSlot,
    /// Required character level.
    pub required_level: u16,
    /// Required strength.
    pub req_strength: u16,
    /// Required dexterity.
    pub req_dexterity: u16,
    /// Required intelligence.
    pub req_intelligence: u16,
}

/// Validate attribute requirements against the active stats.
pub fn validate_attribute_requirements(
    requirements: &[ItemRequirement],
    strength: f64,
    dexterity: f64,
    intelligence: f64,
    report: &mut LegalityReport,
) {
    for requirement in requirements {
        check_attribute(
            requirement.slot,
            0,
            requirement.req_strength,
            strength,
            report,
        );
        check_attribute(
            requirement.slot,
            1,
            requirement.req_dexterity,
            dexterity,
            report,
        );
        check_attribute(
            requirement.slot,
            2,
            requirement.req_intelligence,
            intelligence,
            report,
        );
    }
}

/// One gem attribute requirement collected from the equipped gems.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GemAttributeReq {
    /// Which attribute (0 = strength, 1 = dexterity, 2 = intelligence).
    pub attribute: u8,
    /// Required value at the gem's resolved level.
    pub required: u16,
}

/// PoB2 `calcLib.getGemStatRequirement(levelRequirement, multi, isSupport)`.
///
/// `levelRequirement` is the gem level's required character level (not the gem
/// level), and `multi` is the gem's base attribute requirement (e.g. 100).
#[must_use]
pub fn get_gem_stat_requirement(level: u16, multi: u16, is_support: bool) -> u16 {
    if multi == 0 || is_support {
        return 0;
    }
    // Lua `round()` is `floor(x + 0.5)`.
    let raw = (5.0 + (f64::from(level) - 3.0) * 1.7) * (f64::from(multi) / 100.0).powf(0.9);
    let req = (raw + 0.5).floor() + 4.0;
    if req < 8.0 { 0 } else { req as u16 }
}

/// Validate gem attribute requirements against the final attributes.
pub fn validate_gem_attribute_requirements(
    requirements: &[GemAttributeReq],
    strength: f64,
    dexterity: f64,
    intelligence: f64,
    report: &mut LegalityReport,
) {
    for requirement in requirements {
        let actual = match requirement.attribute {
            0 => strength,
            1 => dexterity,
            _ => intelligence,
        };
        if requirement.required > 0 && actual < f64::from(requirement.required) {
            report.push(LegalityViolation::GemAttributeRequirement {
                attribute: requirement.attribute,
                required: requirement.required,
                actual: actual.max(0.0) as u16,
            });
        }
    }
}

/// Validate item level and attribute requirements against the active stats.
pub fn validate_item_requirements(
    equipment: &EquipmentSet,
    level: u32,
    strength: f64,
    dexterity: f64,
    intelligence: f64,
    report: &mut LegalityReport,
) {
    for (slot, item) in equipment.iter() {
        let required_level = item.required_level;
        if required_level > level as u16 {
            report.push(LegalityViolation::ItemLevelRequirement {
                slot,
                required: required_level,
            });
        }
        check_attribute(slot, 0, item.req_strength, strength, report);
        check_attribute(slot, 1, item.req_dexterity, dexterity, report);
        check_attribute(slot, 2, item.req_intelligence, intelligence, report);
    }
}

fn check_attribute(
    slot: ItemSlot,
    attribute: u8,
    required: u16,
    actual: f64,
    report: &mut LegalityReport,
) {
    if required > 0 && actual < f64::from(required) {
        report.push(LegalityViolation::AttributeRequirement {
            slot,
            attribute,
            required,
            actual: actual.max(0.0) as u16,
        });
    }
}

/// Validate the main skill and support gem restrictions.
pub fn validate_skills(
    level: u32,
    main_req_level: u16,
    supports: &[(u16, bool)],
    report: &mut LegalityReport,
) {
    if main_req_level > level as u16 {
        report.push(LegalityViolation::GemLevelRequirement {
            required: main_req_level,
        });
    }
    let mut lineage_count = 0_u8;
    for &(tier, is_lineage) in supports {
        if tier > MAX_SUPPORT_TIER {
            report.push(LegalityViolation::SupportTierExceeded {
                tier,
                max: MAX_SUPPORT_TIER,
            });
        }
        if is_lineage {
            lineage_count = lineage_count.saturating_add(1);
        }
    }
    if lineage_count > 1 {
        report.push(LegalityViolation::LineageSupportLimit {
            count: lineage_count,
        });
    }
}

/// Validate unreserved spirit.
pub fn validate_spirit(unreserved: f64, report: &mut LegalityReport) {
    if unreserved < 0.0 {
        report.push(LegalityViolation::NegativeUnreservedSpirit { unreserved });
    }
}

/// Validate utility charm slot count (`<= 6`).
pub fn validate_charms(charm_count: usize, report: &mut LegalityReport) {
    if charm_count > MAX_CHARMS {
        report.push(LegalityViolation::TooManyCharms {
            count: u8::try_from(charm_count).unwrap_or(u8::MAX),
            max: MAX_CHARMS as u8,
        });
    }
}

/// Validate 1.0.0 item loadout properties (Catalysts, Sanctification, provenance).
pub fn validate_item_loadout(equipment: &EquipmentSet, report: &mut LegalityReport) {
    for (slot, item) in equipment.iter() {
        if item.catalyst.quality > MAX_CATALYST_QUALITY {
            report.push(LegalityViolation::CatalystQualityExceeded {
                slot,
                quality: item.catalyst.quality,
                max: MAX_CATALYST_QUALITY,
            });
        }
        if item.sanctification.sanctified
            && !(0.80..=1.20).contains(&item.sanctification.multiplier)
        {
            report.push(LegalityViolation::InvalidSanctification { slot });
        }
        if !item.provenance.corrupted && !item.corrupted_implicits.is_empty() {
            report.push(LegalityViolation::CorruptedImplicitWithoutCorruption { slot });
        }
    }
}

/// Validate an uncut gem tier.
pub fn validate_uncut_gem(tier: u16, unlocked: u16, report: &mut LegalityReport) {
    if tier > unlocked {
        report.push(LegalityViolation::UncutGemTierLocked { tier, unlocked });
    }
}

#[cfg(test)]
mod tests {
    use super::{
        GemAttributeReq, KeystoneState, LegalityReport, LegalityViolation, MAX_VIOLATIONS,
        get_gem_stat_requirement, validate_gem_attribute_requirements, validate_spirit,
    };

    #[test]
    fn report_is_allocation_free_and_fixed_size() {
        let mut report = LegalityReport::new();
        for _ in 0..(MAX_VIOLATIONS + 5) {
            report.push(LegalityViolation::GemLevelRequirement { required: 90 });
        }
        assert_eq!(report.len(), MAX_VIOLATIONS);
        assert!(report.is_truncated());
        assert!(!report.is_legal());
    }

    #[test]
    fn negative_spirit_is_a_violation() {
        let mut report = LegalityReport::new();
        validate_spirit(-3.0, &mut report);
        assert_eq!(report.len(), 1);
        assert!(matches!(
            report.iter().next(),
            Some(LegalityViolation::NegativeUnreservedSpirit { .. })
        ));
    }

    #[test]
    fn gem_stat_requirement_matches_pob_formula() {
        // Supports and gems without an attribute requirement have none.
        assert_eq!(get_gem_stat_requirement(90, 100, true), 0);
        assert_eq!(get_gem_stat_requirement(90, 0, false), 0);
        // Below the floor: round(5 + (0 - 3) * 1.7) + 4 = 4 -> clamped to 0.
        assert_eq!(get_gem_stat_requirement(0, 100, false), 0);
        // round(5 + 7 * 1.7) + 4 = 21.
        assert_eq!(get_gem_stat_requirement(10, 100, false), 21);
        // round(152.9) + 4 = 157 at the level-90 requirement with a 100 gem.
        assert_eq!(get_gem_stat_requirement(90, 100, false), 157);
        // A 50-weight requirement scales by 0.5^0.9.
        assert_eq!(get_gem_stat_requirement(90, 50, false), 86);
    }

    #[test]
    fn gem_attribute_deficit_is_a_violation() {
        let mut report = LegalityReport::new();
        validate_gem_attribute_requirements(
            &[GemAttributeReq {
                attribute: 1,
                required: 157,
            }],
            10.0,
            100.0,
            10.0,
            &mut report,
        );
        assert_eq!(report.len(), 1);
        assert!(matches!(
            report.iter().next(),
            Some(LegalityViolation::GemAttributeRequirement {
                attribute: 1,
                required: 157,
                actual: 100,
            })
        ));
        let mut ok = LegalityReport::new();
        validate_gem_attribute_requirements(
            &[GemAttributeReq {
                attribute: 1,
                required: 157,
            }],
            10.0,
            157.0,
            10.0,
            &mut ok,
        );
        assert!(ok.is_legal());
    }

    #[test]
    fn keystone_flags_become_report_entries() {
        let keystones = KeystoneState {
            dodge_roll_disabled: true,
            life_flasks_disabled: true,
            ..KeystoneState::default()
        };
        let mut report = LegalityReport::new();
        keystones.append_violations(&mut report);
        assert_eq!(report.len(), 2);
    }
}
