//! Real per-slot affix optimisation from the compiled IR.
//!
//! Affixes are drawn from `GameIr::affixes` (already dominance-pruned by
//! tier/level in [`crate::prune`]), filtered by the IR weight keys that make
//! an affix legal on a given equipment slot, scored by niche relevance, and
//! greedily picked with group exclusivity subject to the rare 3-prefix /
//! 3-suffix cap. Only affixes whose mods the PoB2 exporter can render
//! verbatim are eligible, so exported builds stay zero-drift.

use pob_ir::schema::TemplatePlaceholderIr;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use pob_calc::weapon::{is_local_armour_stat, is_local_weapon_mod};
use pob_calc::{CompiledMod, ItemSlot, KeywordFlags, ModFlags, ModType, StatId, Tag};
use pob_ir::schema::{BaseItemIr, GameIr};

use crate::prune::score_affix_relevance;
use crate::types::NicheKey;

thread_local! {
    // A Rayon worker runs one complete niche/stage sweep at a time.
    static SLOT_POOLS: RefCell<Option<SlotPools>> = const { RefCell::new(None) };
}

struct SlotPools {
    by_slot: HashMap<ItemSlot, HashMap<String, Rc<[PoolEntry]>>>,
}

pub(crate) fn start_slot_pools() {
    SLOT_POOLS.with(|pools| {
        *pools.borrow_mut() = Some(SlotPools {
            by_slot: HashMap::new(),
        });
    });
}

pub(crate) fn finish_slot_pools() -> rustc_hash::FxHashSet<usize> {
    SLOT_POOLS.with(|pools| {
        let pools = pools
            .borrow_mut()
            .take()
            .expect("slot pools initialized for this sweep");
        let mut considered = rustc_hash::FxHashSet::default();
        for entries in pools.by_slot.values().flat_map(HashMap::values) {
            considered.extend(entries.iter().map(|entry| entry.index));
        }
        considered
    })
}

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
        ItemSlot::Helmet | ItemSlot::BodyArmour | ItemSlot::Gloves | ItemSlot::Boots => {
            SlotCategory::Armour
        }
        ItemSlot::Amulet | ItemSlot::Ring1 | ItemSlot::Ring2 | ItemSlot::Belt => {
            SlotCategory::Jewellery
        }
    }
}

/// Legacy hand-written exporter allowlist (fallback when no IR template
/// covers a mod signature).
fn legacy_mod_renderable(ir: &GameIr, m: &CompiledMod, category: SlotCategory) -> bool {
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
        (
            StatId::PhysicalMin
            | StatId::PhysicalMax
            | StatId::ColdMin
            | StatId::ColdMax
            | StatId::LightningMin
            | StatId::LightningMax
            | StatId::FireMin
            | StatId::FireMax
            | StatId::ChaosMin
            | StatId::ChaosMax,
            ModType::Base,
        ) => flags.is_empty(),
        (StatId::Life | StatId::Mana | StatId::Armour | StatId::Evasion, ModType::Base) => {
            flags.is_empty() && m.keyword_flags == 0
        }
        (StatId::EnergyShield, ModType::Base) => flags.is_empty() && m.keyword_flags == 0,
        (StatId::Life | StatId::Mana, ModType::Inc) => flags.is_empty(),
        (
            StatId::EnergyShield
            | StatId::Armour
            | StatId::Evasion
            | StatId::ArmourAndEvasion
            | StatId::ArmourAndEnergyShield
            | StatId::EvasionAndEnergyShield
            | StatId::BlockChance,
            ModType::Inc | ModType::Base,
        ) => matches!(category, SlotCategory::Armour | SlotCategory::OffHand) && flags.is_empty(),
        (StatId::Spirit, ModType::Base) => flags.is_empty(),
        (StatId::Str | StatId::Dex | StatId::Int, ModType::Base) => flags.is_empty(),
        (
            StatId::FireResist | StatId::ColdResist | StatId::LightningResist | StatId::ChaosResist,
            ModType::Base,
        ) => flags.is_empty() && m.keyword_flags == 0,
        (StatId::MovementSpeed | StatId::ProjectileSpeed, ModType::Inc) => flags.is_empty(),
        (StatId::DeflectionRating, ModType::Base | ModType::Inc) => flags.is_empty(),
        (StatId::Accuracy, ModType::Base) => flags.is_empty(),
        (StatId::ManaRegen, ModType::Inc) => flags.is_empty(),
        (StatId::LifeRegen, ModType::Base) => flags.is_empty(),
        (StatId::EnergyShieldRecharge, ModType::Inc) => flags.is_empty(),
        (StatId::FreezeBuildup, ModType::Inc) => flags.is_empty(),
        (StatId::LootRarity, ModType::Inc) => flags.is_empty(),
        (StatId::Speed, ModType::Inc) => flags == ModFlags::Attack || flags == ModFlags::Spell,
        (StatId::CritChance, ModType::Inc) => {
            flags.is_empty()
                || flags == ModFlags::Attack
                || flags == ModFlags::Spell
                || flags == ModFlags::Projectile
        }
        (StatId::CritChance, ModType::Base) => category == SlotCategory::Weapon && flags.is_empty(),
        (StatId::CritMultiplier, ModType::Base) => flags.is_empty(),
        (StatId::CritMultiplier, ModType::Inc) => flags.is_empty() || flags == ModFlags::Attack,
        (StatId::PhysicalDamage, ModType::Inc) => flags.is_empty(),
        // Generic Damage renders flagless in PoB2 text ("increased Damage" /
        // "with Bow Skills"); Spell/Attack-flagged variants render as
        // "increased Spell/Attack Damage" with matching paired flags. Other
        // flagged mods (e.g. Thorns) would be skipped by pob-calc but
        // applied by the oracle, drifting the export.
        (StatId::Damage, ModType::Inc) => {
            (flags.is_empty()
                && (m.keyword_flags == 0 || m.keyword_flags == KeywordFlags::Bow.bits()))
                || ((flags == ModFlags::Spell || flags == ModFlags::Attack) && m.keyword_flags == 0)
        }
        (StatId::PierceChance, ModType::Base) => flags.is_empty(),
        (StatId::EvasionGainAsDeflection, ModType::Base) => flags.is_empty(),
        (StatId::CharmLimit, ModType::Base) => flags.is_empty(),
        (StatId::CharmChargesUsed, ModType::Inc) => flags.is_empty(),
        (StatId::FlaskLifeRecoveryRate, ModType::Inc) => flags.is_empty(),
        (StatId::FlaskChargesGained, ModType::Inc) => flags.is_empty(),
        (StatId::ManaFlaskChargesGained, ModType::Inc) => flags.is_empty(),
        (
            StatId::SpellDamage
            | StatId::ElementalDamage
            | StatId::FireDamage
            | StatId::ColdDamage
            | StatId::LightningDamage
            | StatId::ChaosDamage,
            ModType::Inc,
        ) => flags.is_empty() && m.keyword_flags == 0,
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

/// Template-driven renderability index built from `GameIr::mod_templates`.
/// A mod is renderable when a verified template covers its exact signature
/// and its value is representable at the template precision; otherwise the
/// legacy exporter allowlist decides. Building the index once per pool
/// construction keeps the per-mod checks O(1).
#[derive(Debug, Default)]
pub struct RenderableIndex {
    singles: HashMap<String, Option<TemplatePlaceholderIr>>,
    pair_mins: HashMap<(u16, u64, u64), TemplatePlaceholderIr>,
    pair_maxs: HashMap<(u16, u64, u64), TemplatePlaceholderIr>,
}

fn template_key(
    stat: StatId,
    mod_type: ModType,
    flags: u64,
    keyword_flags: u64,
    tags: &[Tag],
) -> String {
    format!(
        "{}|{:?}|{}|{}|{:?}",
        stat.as_u16(),
        mod_type,
        flags,
        keyword_flags,
        tags
    )
}

impl RenderableIndex {
    /// Build the index from the IR's verified mod templates.
    #[must_use]
    pub fn build(ir: &GameIr) -> Self {
        let mut index = Self::default();
        for template in &ir.mod_templates {
            if template.mods.len() == 1 && template.mods[0].mod_type != ModType::List {
                let m = &template.mods[0];
                let key = template_key(
                    StatId::from_u16(m.stat),
                    m.mod_type,
                    m.flags,
                    m.keyword_flags,
                    &m.tags,
                );
                index
                    .singles
                    .entry(key)
                    .or_insert(template.values.first().copied());
            } else if let Some((a, b)) = template.flat_pair() {
                index
                    .pair_mins
                    .entry((a.stat, a.flags, a.keyword_flags))
                    .or_insert(template.values[0]);
                index
                    .pair_maxs
                    .entry((b.stat, b.flags, b.keyword_flags))
                    .or_insert(template.values[1]);
            }
        }
        index
    }

    fn template_renderable(&self, ir: &GameIr, m: &CompiledMod) -> Option<bool> {
        let key = template_key(
            m.stat_id(),
            m.mod_type,
            m.flags,
            m.keyword_flags,
            m.tags(&ir.tags),
        );
        if let Some(placeholder) = self.singles.get(&key) {
            return Some(placeholder.map_or(m.value == 1.0, |placeholder| {
                placeholder.accepts(f64::from(m.value))
            }));
        }
        let stat = m.stat_id();
        let is_min = matches!(
            stat,
            StatId::PhysicalMin
                | StatId::ColdMin
                | StatId::LightningMin
                | StatId::FireMin
                | StatId::ChaosMin
        );
        let is_max = matches!(
            stat,
            StatId::PhysicalMax
                | StatId::ColdMax
                | StatId::LightningMax
                | StatId::FireMax
                | StatId::ChaosMax
        );
        if is_min
            && let Some(decimals) = self
                .pair_mins
                .get(&(stat.as_u16(), m.flags, m.keyword_flags))
        {
            return Some(decimals.accepts(f64::from(m.value)));
        }
        if is_max
            && let Some(decimals) = self
                .pair_maxs
                .get(&(stat.as_u16(), m.flags, m.keyword_flags))
        {
            return Some(decimals.accepts(f64::from(m.value)));
        }
        None
    }

    /// Whether `compiled` can be rendered verbatim by the PoB2 exporter:
    /// IR template coverage first, legacy allowlist as fallback.
    #[must_use]
    fn mod_renderable(&self, ir: &GameIr, m: &CompiledMod, category: SlotCategory) -> bool {
        if let Some(renderable) = self.template_renderable(ir, m) {
            return renderable;
        }
        legacy_mod_renderable(ir, m, category)
    }

    /// Whether every mod of a (unique) item is exporter-renderable for `slot`.
    #[must_use]
    pub fn unique_mods_renderable(
        &self,
        ir: &GameIr,
        mods: &[CompiledMod],
        slot: ItemSlot,
        item_type: &str,
    ) -> bool {
        let category = slot_category(slot, item_type);
        if mods.is_empty() || !mods.iter().all(|m| self.mod_renderable(ir, m, category)) {
            return false;
        }
        flat_pairs_complete(mods)
    }
}

fn flat_pairs_complete(mods: &[CompiledMod]) -> bool {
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

/// Whether the complete affix has canonical text and supported modifier payloads.
#[must_use]
pub fn affix_renderable(ir: &GameIr, affix_index: usize) -> bool {
    let Some(affix) = ir.affixes.get(affix_index) else {
        return false;
    };
    let mods = affix_mods(ir, affix_index);
    !affix.canonical_lines.is_empty()
        && mods
            .iter()
            .all(|m| m.stat_id() != StatId::Unknown && m.mod_type != ModType::List)
        && affix
            .canonical_lines
            .iter()
            .map(|(_, count)| usize::from(*count))
            .sum::<usize>()
            == mods.len()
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
    RenderableIndex::build(ir).unique_mods_renderable(ir, mods, slot, item_type)
}

/// Slot-aware relevance score for an affix's mods.
#[must_use]
pub fn score_affix(ir: &GameIr, mods: &[CompiledMod], niche: &NicheKey, slot: ItemSlot) -> f64 {
    score_affix_for_tags(ir, mods, niche, slot, main_skill_tags(ir, niche))
}

fn main_skill_tags<'a>(ir: &'a GameIr, niche: &NicheKey) -> &'a [String] {
    ir.skills
        .iter()
        .find(|skill| {
            !skill.is_support && (skill.id == niche.main_skill || skill.name == niche.main_skill)
        })
        .map_or(&[], |skill| skill.tags.as_slice())
}

fn score_affix_for_tags(
    ir: &GameIr,
    mods: &[CompiledMod],
    niche: &NicheKey,
    slot: ItemSlot,
    main_tags: &[String],
) -> f64 {
    let mut score = score_affix_relevance(ir, mods, niche);
    let is_weapon_slot = matches!(slot, ItemSlot::Weapon1 | ItemSlot::Weapon1Swap);
    let is_armour_slot = matches!(
        slot,
        ItemSlot::Helmet | ItemSlot::BodyArmour | ItemSlot::Gloves | ItemSlot::Boots
    );
    let has_tag = |tag: &str| main_tags.iter().any(|main| main.eq_ignore_ascii_case(tag));
    let main_is_spell = has_tag("spell");
    let main_is_attack = has_tag("attack");
    let elements = ["Physical", "Fire", "Cold", "Lightning", "Chaos"];
    let has_element = elements.iter().any(|element| has_tag(element));
    for m in mods {
        if m.value <= 0.0 {
            continue;
        }
        let name = m.stat_id().as_str();
        if m.stat_id() == StatId::GemLevelBonus {
            // "+X to Level of all <tags> Skills": valuable only when a tag
            // matches the main skill (or is the generic all/skill bonus).
            let matches_main = m
                .tags(&ir.tags)
                .iter()
                .filter_map(|t| match *t {
                    Tag::Condition { var_id, neg: false } => ir
                        .tag_strings
                        .get(var_id as usize)
                        .and_then(|s| s.strip_prefix("GemTag:")),
                    _ => None,
                })
                .all(|tag| {
                    tag.eq_ignore_ascii_case("all")
                        || tag.eq_ignore_ascii_case("skill")
                        || has_tag(tag)
                });
            if matches_main {
                score += 30.0 + f64::from(m.value) * 4.0;
            } else {
                score -= 30.0;
            }
        } else if matches!(
            m.stat_id(),
            StatId::Life | StatId::EnergyShield | StatId::Mana | StatId::Spirit
        ) && m.value > 0.0
        {
            score += 10.0;
        } else if is_weapon_slot && !main_is_spell && is_local_weapon_mod(name, m) {
            score += 8.0;
        } else if is_armour_slot && is_local_armour_stat(name) {
            score += 7.0;
        }
        // Element mismatch: offensive *Damage stats for an element the main
        // skill does not deal are dead itemisation. The shared prune cache
        // is archetype-generic (correct for attack builds), so the slot
        // scorer — the only place with the resolved main skill — penalises.
        {
            let stat_name = m.stat_id().as_str();
            if let Some(element) = elements.iter().find(|pre| stat_name.starts_with(**pre)) {
                let is_damage_stat = stat_name.contains("Damage")
                    || stat_name.ends_with("Min")
                    || stat_name.ends_with("Max");
                if is_damage_stat && has_element && !has_tag(element) {
                    score -= 18.0;
                }
            }
            let lower = stat_name.to_ascii_lowercase();
            if (lower.contains("minion") || lower.contains("totem"))
                && !(has_tag("minion") || has_tag("totem"))
            {
                score -= 18.0;
            }
        }
        // Accuracy and attack-only flat/physical stats are wasted itemisation
        // on pure spell builds (spells always hit, weapon damage unused).
        if main_is_spell && !main_is_attack {
            let flags = ModFlags::from_bits_truncate(m.flags);
            if (flags.intersects(ModFlags::Attack) && !flags.intersects(ModFlags::Spell))
                || (is_weapon_slot && is_local_weapon_mod(name, m))
                || m.stat_id() == StatId::Accuracy
            {
                score -= 24.0;
                continue;
            }
            let value = f64::from(m.value);
            match m.stat_id() {
                StatId::Speed => score += value,
                StatId::CritChance | StatId::CritMultiplier | StatId::SpellDamage => {
                    score += value * 0.5;
                }
                _ => {}
            }
            if matches!(
                m.stat_id(),
                StatId::PhysicalDamage
                    | StatId::PhysicalMin
                    | StatId::PhysicalMax
                    | StatId::Accuracy
            ) {
                score -= 6.0;
            }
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
pub(crate) fn slot_pool(
    ir: &GameIr,
    candidates: &[usize],
    slot: ItemSlot,
    base: &BaseItemIr,
    niche: &NicheKey,
) -> Rc<[PoolEntry]> {
    SLOT_POOLS.with(|cached| {
        let mut cached = cached.borrow_mut();
        let pools = cached
            .as_mut()
            .expect("slot pools initialized for this sweep");
        let bases = pools.by_slot.entry(slot).or_default();
        if let Some(entries) = bases.get(&base.name) {
            return Rc::clone(entries);
        }
        let entries = build_slot_pool(ir, candidates, slot, base, niche);
        let entries: Rc<[PoolEntry]> = entries.into();
        bases.insert(base.name.clone(), Rc::clone(&entries));
        entries
    })
}

fn build_slot_pool(
    ir: &GameIr,
    candidates: &[usize],
    slot: ItemSlot,
    base: &BaseItemIr,
    niche: &NicheKey,
) -> Vec<PoolEntry> {
    let main_tags = main_skill_tags(ir, niche);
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
        if !affix.can_spawn_on(base) {
            continue;
        }
        if !affix_renderable(ir, idx) {
            continue;
        }
        let mods = affix_mods(ir, idx);
        let score = score_affix_for_tags(ir, mods, niche, slot, main_tags);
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

fn signature_conflict(ir: &GameIr, candidate: usize, picked_same_side: &[usize]) -> bool {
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
pub fn pick_affixes(ir: &GameIr, pool: &[PoolEntry], max_prefix: u8, max_suffix: u8) -> Vec<usize> {
    let mut picked: Vec<usize> = Vec::new();
    let mut groups: Vec<String> = Vec::new();
    let mut prefixes = 0_u8;
    let mut suffixes = 0_u8;
    for entry in pool {
        if entry.score <= 0.0 {
            break;
        }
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
            SlotCategory::Weapon => is_local_weapon_mod(name, m),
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
