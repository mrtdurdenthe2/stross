//! Real per-slot affix optimisation from the compiled IR.
//!
//! Affixes are drawn from `GameIr::affixes` (already dominance-pruned by
//! tier/level in [`crate::prune`]), filtered by the IR weight keys that make
//! an affix legal on a given equipment slot, scored by niche relevance, and
//! greedily picked with group exclusivity subject to the rare 3-prefix /
//! 3-suffix cap. Only affixes whose mods the PoB2 exporter can render
//! verbatim are eligible, so exported builds stay zero-drift.

use pob_calc::weapon::{is_local_armour_stat, is_local_weapon_stat};
use pob_calc::{CompiledMod, ItemSlot, KeywordFlags, ModFlags, ModType, StatId, Tag};
use pob_ir::schema::GameIr;

use crate::prune::score_affix_relevance;
use crate::types::NicheKey;

/// One chosen affix on one equipment slot (recorded on the candidate so the
/// gear BCD pass can swap individual affixes later).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AffixPick {
    pub slot: ItemSlot,
    pub affix_index: usize,
}

/// Mods of an IR affix by index into `GameIr::affixes`.
#[must_use]
pub fn affix_mods(ir: &GameIr, affix_index: usize) -> &[CompiledMod] {
    let Some(affix) = ir.affixes.get(affix_index) else {
        return &[];
    };
    let start = affix.mod_offset as usize;
    let end = start.saturating_add(affix.mod_len as usize);
    ir.mods.get(start..end).unwrap_or(&[])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotCategory {
    Weapon,
    Armour,
    OffHand,
    Jewellery,
}

fn slot_category(slot: ItemSlot, item_type: &str) -> SlotCategory {
    match slot {
        ItemSlot::Weapon1 | ItemSlot::Weapon1Swap => SlotCategory::Weapon,
        ItemSlot::Weapon2 | ItemSlot::Weapon2Swap => {
            if item_type.eq_ignore_ascii_case("Quiver") {
                SlotCategory::Jewellery
            } else {
                SlotCategory::OffHand
            }
        }
        ItemSlot::Helmet
        | ItemSlot::BodyArmour
        | ItemSlot::Gloves
        | ItemSlot::Boots => SlotCategory::Armour,
        ItemSlot::Amulet | ItemSlot::Ring1 | ItemSlot::Ring2 | ItemSlot::Belt => {
            SlotCategory::Jewellery
        }
    }
}

/// IR weight keys that make an affix legal on `slot` for an item of
/// `item_type`/`sub_type` (two-handed weapons use the two-hand key family).
#[must_use]
pub fn slot_weight_keys(
    slot: ItemSlot,
    item_type: &str,
    sub_type: &str,
    two_hand: bool,
) -> Vec<String> {
    let norm = |s: &str| s.to_ascii_lowercase().replace(' ', "_");
    let mut keys: Vec<String> = Vec::new();
    let push = |keys: &mut Vec<String>, k: &str| {
        if !keys.iter().any(|e| e == k) {
            keys.push(k.to_string());
        }
    };
    match slot {
        ItemSlot::Weapon1 | ItemSlot::Weapon1Swap => {
            push(&mut keys, "weapon");
            push(&mut keys, &norm(item_type));
            push(
                &mut keys,
                if two_hand {
                    "two_hand_weapon"
                } else {
                    "one_hand_weapon"
                },
            );
            if sub_type.eq_ignore_ascii_case("warstaff") {
                push(&mut keys, "warstaff");
                push(&mut keys, "quarterstaff");
            }
            match norm(item_type).as_str() {
                "bow" | "crossbow" | "wand" => push(&mut keys, "ranged"),
                "staff" => push(&mut keys, "staff"),
                _ => {}
            }
        }
        ItemSlot::Weapon2 | ItemSlot::Weapon2Swap => {
            push(&mut keys, &norm(item_type));
            push(&mut keys, &norm(sub_type));
            if item_type.eq_ignore_ascii_case("Shield") {
                push(&mut keys, "shield");
                push(&mut keys, "shield_mod");
            }
        }
        ItemSlot::Helmet => push(&mut keys, "helmet"),
        ItemSlot::BodyArmour => {
            push(&mut keys, "body_armour");
            push(&mut keys, &norm(sub_type));
        }
        ItemSlot::Gloves => push(&mut keys, "gloves"),
        ItemSlot::Boots => push(&mut keys, "boots"),
        ItemSlot::Amulet => push(&mut keys, "amulet"),
        ItemSlot::Ring1 | ItemSlot::Ring2 => push(&mut keys, "ring"),
        ItemSlot::Belt => push(&mut keys, "belt"),
    }
    if matches!(slot, ItemSlot::Helmet | ItemSlot::BodyArmour | ItemSlot::Gloves | ItemSlot::Boots)
    {
        push(&mut keys, "armour");
        push(&mut keys, &norm(sub_type));
    }
    keys
}

/// Whether `compiled` can be rendered verbatim by the PoB2 exporter.
fn mod_renderable(ir: &GameIr, m: &CompiledMod, category: SlotCategory) -> bool {
    // Values must survive the exporter's integer rendering (weapon local
    // crit chance is the one decimal-preserving exception).
    let decimal_ok = m.stat_id() == StatId::CritChance
        && m.mod_type == ModType::Base
        && category == SlotCategory::Weapon;
    if !decimal_ok && m.value.fract() != 0.0 && m.mod_type != ModType::Flag {
        return false;
    }
    if m.stat_id() == StatId::GemLevelBonus {
        // Exporter renders tagged bonuses ("+X to Level of all ... Skills").
        return m.tags(&ir.tags).iter().all(|t| {
            matches!(t, Tag::Condition { var_id, neg: false }
                if ir.tag_strings.get(*var_id as usize).is_some_and(|s| s.starts_with("GemTag:")))
        });
    }
    if m.tag_len != 0 {
        return false;
    }
    let flags = ModFlags::from_bits_truncate(m.flags);
    let stat = m.stat_id();
    match (stat, m.mod_type) {
        (StatId::PhysicalMin
        | StatId::PhysicalMax
        | StatId::ColdMin
        | StatId::ColdMax
        | StatId::LightningMin
        | StatId::LightningMax
        | StatId::FireMin
        | StatId::FireMax
        | StatId::ChaosMin
        | StatId::ChaosMax, ModType::Base) => flags.is_empty(),
        (StatId::Life | StatId::Mana | StatId::Armour | StatId::Evasion, ModType::Base) => {
            flags.is_empty() && m.keyword_flags == 0
        }
        (StatId::EnergyShield, ModType::Base) => flags.is_empty() && m.keyword_flags == 0,
        (StatId::Life | StatId::Mana, ModType::Inc) => flags.is_empty(),
        (StatId::EnergyShield
        | StatId::Armour
        | StatId::Evasion
        | StatId::ArmourAndEvasion
        | StatId::ArmourAndEnergyShield
        | StatId::EvasionAndEnergyShield
        | StatId::BlockChance, ModType::Inc | ModType::Base) => {
            matches!(category, SlotCategory::Armour | SlotCategory::OffHand)
                && flags.is_empty()
        }
        (StatId::Spirit, ModType::Base) => flags.is_empty(),
        (StatId::Str | StatId::Dex | StatId::Int, ModType::Base) => flags.is_empty(),
        (StatId::FireResist
        | StatId::ColdResist
        | StatId::LightningResist
        | StatId::ChaosResist, ModType::Base) => flags.is_empty() && m.keyword_flags == 0,
        (StatId::MovementSpeed | StatId::ProjectileSpeed, ModType::Inc) => flags.is_empty(),
        (StatId::DeflectionRating, ModType::Base | ModType::Inc) => flags.is_empty(),
        (StatId::Accuracy, ModType::Base) => flags.is_empty(),
        (StatId::ManaRegen, ModType::Inc) => flags.is_empty(),
        (StatId::LifeRegen, ModType::Base) => flags.is_empty(),
        (StatId::EnergyShieldRecharge, ModType::Inc) => flags.is_empty(),
        (StatId::FreezeBuildup, ModType::Inc) => flags.is_empty(),
        (StatId::LootRarity, ModType::Inc) => flags.is_empty(),
        (StatId::Speed, ModType::Inc) => {
            flags == ModFlags::Attack || flags == ModFlags::Spell
        }
        (StatId::CritChance, ModType::Inc) => {
            flags.is_empty()
                || flags == ModFlags::Attack
                || flags == ModFlags::Spell
                || flags == ModFlags::Projectile
        }
        (StatId::CritChance, ModType::Base) => {
            category == SlotCategory::Weapon && flags.is_empty()
        }
        (StatId::CritMultiplier, ModType::Base) => flags.is_empty(),
        (StatId::CritMultiplier, ModType::Inc) => {
            flags.is_empty() || flags == ModFlags::Attack
        }
        (StatId::PhysicalDamage, ModType::Inc) => flags.is_empty(),
        // Generic Damage renders flagless in PoB2 text ("increased Damage" /
        // "with Bow Skills"); a flagged mod (e.g. Thorns) would be skipped by
        // pob-calc but applied by the oracle, drifting the export.
        (StatId::Damage, ModType::Inc) => {
            flags.is_empty()
                && (m.keyword_flags == 0 || m.keyword_flags == KeywordFlags::Bow.bits())
        }
        (StatId::PierceChance, ModType::Base) => flags.is_empty(),
        (StatId::EvasionGainAsDeflection, ModType::Base) => flags.is_empty(),
        (StatId::CharmLimit, ModType::Base) => flags.is_empty(),
        (StatId::CharmChargesUsed, ModType::Inc) => flags.is_empty(),
        (StatId::FlaskLifeRecoveryRate, ModType::Inc) => flags.is_empty(),
        (StatId::FlaskChargesGained, ModType::Inc) => flags.is_empty(),
        (StatId::ManaFlaskChargesGained, ModType::Inc) => flags.is_empty(),
        (StatId::SpellDamage
        | StatId::ElementalDamage
        | StatId::FireDamage
        | StatId::ColdDamage
        | StatId::LightningDamage
        | StatId::ChaosDamage, ModType::Inc) => flags.is_empty() && m.keyword_flags == 0,
        (StatId::PoisonChance, ModType::Base) => flags.is_empty(),
        _ => {
            // Conversion / gain-as-extra lines rendered from the stat name.
            let name = stat.as_str();
            matches!(m.mod_type, ModType::Base)
                && flags.is_empty()
                && (name.contains("DamageConvertTo") || name.contains("DamageGainAs"))
        }
    }
}

/// Whether every mod of an affix is exporter-renderable (with complete
/// flat min/max pairs) for `slot`.
#[must_use]
pub fn affix_renderable(ir: &GameIr, affix_index: usize, slot: ItemSlot, item_type: &str) -> bool {
    let Some(_affix) = ir.affixes.get(affix_index) else {
        return false;
    };
    let category = slot_category(slot, item_type);
    let mods = affix_mods(ir, affix_index);
    if mods.is_empty() || !mods.iter().all(|m| mod_renderable(ir, m, category)) {
        return false;
    }
    // Flat damage pairs must be complete for the exporter merge step.
    for (min_stat, max_stat) in [
        (StatId::PhysicalMin, StatId::PhysicalMax),
        (StatId::ColdMin, StatId::ColdMax),
        (StatId::LightningMin, StatId::LightningMax),
        (StatId::FireMin, StatId::FireMax),
        (StatId::ChaosMin, StatId::ChaosMax),
    ] {
        let has_min = mods.iter().any(|m| m.stat_id() == min_stat);
        let has_max = mods.iter().any(|m| m.stat_id() == max_stat);
        if has_min != has_max {
            return false;
        }
    }
    true
}

/// Whether every mod of a (unique) item is exporter-renderable for `slot`.
/// Mirrors [`affix_renderable`] for arbitrary mod slices: uniques whose
/// template mods the exporter cannot render would silently lose stats on
/// export, so the optimizer must not equip them.
#[must_use]
pub fn unique_mods_renderable(
    ir: &GameIr,
    mods: &[CompiledMod],
    slot: ItemSlot,
    item_type: &str,
) -> bool {
    let category = slot_category(slot, item_type);
    if mods.is_empty() || !mods.iter().all(|m| mod_renderable(ir, m, category)) {
        return false;
    }
    for (min_stat, max_stat) in [
        (StatId::PhysicalMin, StatId::PhysicalMax),
        (StatId::ColdMin, StatId::ColdMax),
        (StatId::LightningMin, StatId::LightningMax),
        (StatId::FireMin, StatId::FireMax),
        (StatId::ChaosMin, StatId::ChaosMax),
    ] {
        let has_min = mods.iter().any(|m| m.stat_id() == min_stat);
        let has_max = mods.iter().any(|m| m.stat_id() == max_stat);
        if has_min != has_max {
            return false;
        }
    }
    true
}

/// Slot-aware relevance score for an affix's mods.
#[must_use]
pub fn score_affix(ir: &GameIr, mods: &[CompiledMod], niche: &NicheKey, slot: ItemSlot) -> f64 {
    let mut score = score_affix_relevance(ir, mods, niche);
    let is_weapon_slot = matches!(slot, ItemSlot::Weapon1 | ItemSlot::Weapon1Swap);
    let is_armour_slot = matches!(
        slot,
        ItemSlot::Helmet | ItemSlot::BodyArmour | ItemSlot::Gloves | ItemSlot::Boots
    );
    for m in mods {
        if m.value <= 0.0 {
            continue;
        }
        let name = m.stat_id().as_str();
        if m.stat_id() == StatId::GemLevelBonus {
            score += 18.0;
        } else if matches!(
            m.stat_id(),
            StatId::Life | StatId::EnergyShield | StatId::Mana | StatId::Spirit
        ) && m.value > 0.0
        {
            score += 10.0;
        } else if is_weapon_slot && is_local_weapon_stat(name) {
            score += 8.0;
        } else if is_armour_slot && is_local_armour_stat(name) {
            score += 7.0;
        }
    }
    score
}

/// One scored candidate affix in a slot pool.
#[derive(Debug, Clone, Copy)]
pub struct PoolEntry {
    pub index: usize,
    pub score: f64,
    pub is_prefix: bool,
}

/// Build the scored, slot-legal, renderable affix pool for `slot` from the
/// pruned candidate indices, sorted by score (ties by index for determinism).
#[must_use]
pub fn slot_pool(
    ir: &GameIr,
    candidates: &[usize],
    slot: ItemSlot,
    item_type: &str,
    sub_type: &str,
    two_hand: bool,
    niche: &NicheKey,
) -> Vec<PoolEntry> {
    let keys = slot_weight_keys(slot, item_type, sub_type, two_hand);
    let mut entries: Vec<PoolEntry> = Vec::new();
    for &idx in candidates {
        let Some(affix) = ir.affixes.get(idx) else {
            continue;
        };
        let is_prefix = match affix.affix_type.as_str() {
            "Prefix" => true,
            "Suffix" => false,
            _ => continue,
        };
        if !affix
            .weight_keys
            .iter()
            .any(|k| keys.iter().any(|legal| legal == k))
        {
            continue;
        }
        if !affix_renderable(ir, idx, slot, item_type) {
            continue;
        }
        let mods = affix_mods(ir, idx);
        let score = score_affix(ir, mods, niche, slot);
        if score <= 0.0 {
            continue;
        }
        entries.push(PoolEntry {
            index: idx,
            score,
            is_prefix,
        });
    }
    entries.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.index.cmp(&b.index))
    });
    entries
}

fn signature_conflict(
    ir: &GameIr,
    candidate: usize,
    picked_same_side: &[usize],
) -> bool {
    let cand_mods = affix_mods(ir, candidate);
    let cand_sigs: Vec<(u16, u8)> = cand_mods
        .iter()
        .map(|m| (m.stat, m.mod_type as u8))
        .collect();
    picked_same_side.iter().any(|&other| {
        affix_mods(ir, other)
            .iter()
            .any(|m| cand_sigs.contains(&(m.stat, m.mod_type as u8)))
    })
}

/// Greedily pick up to `max_prefix`/`max_suffix` affixes from a sorted pool
/// with group exclusivity and no same-stat overlaps on the same side.
#[must_use]
pub fn pick_affixes(
    ir: &GameIr,
    pool: &[PoolEntry],
    max_prefix: u8,
    max_suffix: u8,
) -> Vec<usize> {
    let mut picked: Vec<usize> = Vec::new();
    let mut groups: Vec<String> = Vec::new();
    let mut prefixes = 0_u8;
    let mut suffixes = 0_u8;
    for entry in pool {
        if entry.is_prefix && prefixes >= max_prefix {
            continue;
        }
        if !entry.is_prefix && suffixes >= max_suffix {
            continue;
        }
        let Some(affix) = ir.affixes.get(entry.index) else {
            continue;
        };
        if !affix.group.is_empty() && groups.iter().any(|g| g == &affix.group) {
            continue;
        }
        let same_side: Vec<usize> = picked
            .iter()
            .copied()
            .filter(|&pi| {
                let Some(pa) = ir.affixes.get(pi) else {
                    return false;
                };
                (pa.affix_type == "Prefix") == entry.is_prefix
            })
            .collect();
        if signature_conflict(ir, entry.index, &same_side) {
            continue;
        }
        if entry.is_prefix {
            prefixes = prefixes.saturating_add(1);
        } else {
            suffixes = suffixes.saturating_add(1);
        }
        if !affix.group.is_empty() {
            groups.push(affix.group.clone());
        }
        picked.push(entry.index);
    }
    picked
}

/// Route an affix's mods into an item's local/global lists by slot category.
pub fn route_affix_mods(
    ir: &GameIr,
    slot: ItemSlot,
    item_type: &str,
    affix_index: usize,
    local: &mut Vec<CompiledMod>,
    global: &mut Vec<CompiledMod>,
) {
    let category = slot_category(slot, item_type);
    for m in affix_mods(ir, affix_index) {
        let name = m.stat_id().as_str();
        let is_local = match category {
            SlotCategory::Weapon => is_local_weapon_stat(name),
            SlotCategory::Armour | SlotCategory::OffHand => is_local_armour_stat(name),
            SlotCategory::Jewellery => false,
        };
        if is_local {
            local.push(*m);
        } else {
            global.push(*m);
        }
    }
    let _ = ir;
}
