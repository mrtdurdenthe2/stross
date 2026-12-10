//! Highway attribute allocation, defensive suffix-pool tax accounting, and
//! legal item-suffix materialization for PoE 2 gear slots.

use pob_calc::{CalcBuildInput, CompiledMod, EquipmentSet, ItemSlot, ModType, ParsedItem, StatId};
use pob_ir::HighwayAttributePool;

use crate::types::{ProgressionStage, StageBudget, SuffixPoolTax};

/// Maximum prefixes or suffixes allowed on a rare PoE 2 item.
const MAX_AFFIXES_PER_SIDE: u8 = 3;

/// Per-node attribute bonus granted by flexible highway attribute nodes in PoE 2.
const HIGHWAY_ATTR_PER_NODE: f64 = 5.0;

#[derive(Debug, Clone, Copy)]
struct StageSuffixValues {
    ele_res: f32,
    chaos_res: f32,
    attribute: f32,
}

impl StageSuffixValues {
    const fn for_stage(stage: ProgressionStage) -> Self {
        match stage {
            ProgressionStage::Early => Self {
                ele_res: 20.0,
                chaos_res: 13.0,
                attribute: 16.0,
            },
            ProgressionStage::Mid => Self {
                ele_res: 35.0,
                chaos_res: 23.0,
                attribute: 27.0,
            },
            ProgressionStage::Late => Self {
                ele_res: 45.0,
                chaos_res: 31.0,
                attribute: 35.0,
            },
        }
    }
}

fn allocate_highway_counts(
    available_count: usize,
    deficit_str: f64,
    deficit_dex: f64,
    deficit_int: f64,
) -> (u16, u16, u16) {
    let cap = available_count.min(u16::MAX as usize);
    let mut rem_str = deficit_str.max(0.0);
    let mut rem_dex = deficit_dex.max(0.0);
    let mut rem_int = deficit_int.max(0.0);

    // Primary overflow stat prefers DEX, or INT if INT had the strictly larger deficit.
    let primary_is_int = rem_int > rem_dex;

    let mut str_count = 0_u16;
    let mut dex_count = 0_u16;
    let mut int_count = 0_u16;

    for _ in 0..cap {
        if rem_dex > 0.0 || rem_int > 0.0 || rem_str > 0.0 {
            if rem_dex >= rem_int && rem_dex >= rem_str {
                dex_count = dex_count.saturating_add(1);
                rem_dex = (rem_dex - HIGHWAY_ATTR_PER_NODE).max(0.0);
            } else if rem_int >= rem_str {
                int_count = int_count.saturating_add(1);
                rem_int = (rem_int - HIGHWAY_ATTR_PER_NODE).max(0.0);
            } else {
                str_count = str_count.saturating_add(1);
                rem_str = (rem_str - HIGHWAY_ATTR_PER_NODE).max(0.0);
            }
        } else if primary_is_int {
            int_count = int_count.saturating_add(1);
        } else {
            dex_count = dex_count.saturating_add(1);
        }
    }

    (str_count, dex_count, int_count)
}

/// Allocate flexible `+5 STR/DEX/INT` highway nodes greedily to cover
/// attribute deficits first, then place remaining nodes into the primary stat (DEX/INT).
#[must_use]
pub fn solve_highway_attributes(
    available_nodes: &[u32],
    deficit_str: f64,
    deficit_dex: f64,
    deficit_int: f64,
) -> HighwayAttributePool {
    let (str_count, dex_count, int_count) =
        allocate_highway_counts(available_nodes.len(), deficit_str, deficit_dex, deficit_int);
    HighwayAttributePool {
        available_nodes: available_nodes.to_vec(),
        str_count,
        dex_count,
        int_count,
    }
}

/// Use highway attributes first, then compute the defensive suffix-slot tax
/// required to satisfy `budget.min_ele_res`, `budget.min_chaos_res`, and
/// remaining attribute minimums, returning remaining offensive suffix slots.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn compute_suffix_tax(
    budget: &StageBudget,
    current_fire_res: f64,
    current_cold_res: f64,
    current_lightning_res: f64,
    current_chaos_res: f64,
    deficit_str: f64,
    deficit_dex: f64,
    deficit_int: f64,
    available_highway_nodes: u16,
    total_armour_suffix_slots: u8,
) -> SuffixPoolTax {
    let (highway_str, highway_dex, highway_int) = allocate_highway_counts(
        available_highway_nodes as usize,
        deficit_str,
        deficit_dex,
        deficit_int,
    );

    let rem_str = (deficit_str.max(0.0) - HIGHWAY_ATTR_PER_NODE * f64::from(highway_str)).max(0.0);
    let rem_dex = (deficit_dex.max(0.0) - HIGHWAY_ATTR_PER_NODE * f64::from(highway_dex)).max(0.0);
    let rem_int = (deficit_int.max(0.0) - HIGHWAY_ATTR_PER_NODE * f64::from(highway_int)).max(0.0);

    let values = StageSuffixValues::for_stage(budget.stage);
    let ele_per_slot = f64::from(values.ele_res);
    let chaos_per_slot = f64::from(values.chaos_res);
    let attr_per_slot = f64::from(values.attribute);

    let fire_slots = ceil_slots(
        (budget.min_ele_res - current_fire_res).max(0.0),
        ele_per_slot,
    );
    let cold_slots = ceil_slots(
        (budget.min_ele_res - current_cold_res).max(0.0),
        ele_per_slot,
    );
    let light_slots = ceil_slots(
        (budget.min_ele_res - current_lightning_res).max(0.0),
        ele_per_slot,
    );
    let ele_res_suffixes_needed = fire_slots
        .saturating_add(cold_slots)
        .saturating_add(light_slots);

    let chaos_res_suffixes_needed = ceil_slots(
        (budget.min_chaos_res - current_chaos_res).max(0.0),
        chaos_per_slot,
    );

    let attribute_suffixes_needed = ceil_slots(rem_str, attr_per_slot)
        .saturating_add(ceil_slots(rem_dex, attr_per_slot))
        .saturating_add(ceil_slots(rem_int, attr_per_slot));

    let total_defensive_suffix_slots = ele_res_suffixes_needed
        .saturating_add(chaos_res_suffixes_needed)
        .saturating_add(attribute_suffixes_needed);
    let remaining_offensive_suffix_slots =
        total_armour_suffix_slots.saturating_sub(total_defensive_suffix_slots);

    SuffixPoolTax {
        fire_res_suffixes_needed: fire_slots,
        cold_res_suffixes_needed: cold_slots,
        lightning_res_suffixes_needed: light_slots,
        ele_res_suffixes_needed,
        chaos_res_suffixes_needed,
        attribute_suffixes_needed,
        total_defensive_suffix_slots,
        remaining_offensive_suffix_slots,
        highway_str_assigned: highway_str,
        highway_dex_assigned: highway_dex,
        highway_int_assigned: highway_int,
    }
}

fn ceil_slots(deficit: f64, per_slot: f64) -> u8 {
    if deficit <= 0.0 || per_slot <= 0.0 {
        return 0;
    }
    let needed = (deficit / per_slot).ceil();
    if needed >= f64::from(u8::MAX) {
        u8::MAX
    } else {
        needed as u8
    }
}

/// Assign concrete legal suffix `CompiledMod`s onto armour and jewellery slots
/// (`Helmet`, `BodyArmour`, `Gloves`, `Boots`, `Amulet`, `Ring1`, `Ring2`, `Belt`),
/// respecting PoE 2 tier values for `budget.stage` and enforcing `<= 3` prefixes
/// and `<= 3` suffixes per rare item.
pub fn materialize_legal_suffixes(
    input: &mut CalcBuildInput,
    tax: &SuffixPoolTax,
    budget: &StageBudget,
) {
    apply_highway_assignments_within_capacity(input, tax);

    let values = StageSuffixValues::for_stage(budget.stage);
    let (fire_res, cold_res, light_res, mut str_cur, mut dex_cur, mut int_cur) =
        estimate_resists_and_attrs(input);
    let (req_str, req_dex, req_int) = max_attribute_requirements(&input.items);

    let mut suffix_mods: Vec<CompiledMod> = Vec::with_capacity(
        usize::from(tax.ele_res_suffixes_needed)
            + usize::from(tax.chaos_res_suffixes_needed)
            + usize::from(tax.attribute_suffixes_needed),
    );

    // Per-element counts come from the calc-side deficits (tree resists
    // included); round-robin across elements so a slot shortage is spread
    // over deficits instead of starving the last element.
    let mut ele_counts = [
        (StatId::FireResist, tax.fire_res_suffixes_needed),
        (StatId::ColdResist, tax.cold_res_suffixes_needed),
        (StatId::LightningResist, tax.lightning_res_suffixes_needed),
    ];
    // Fallback for legacy tax values with no per-element split: derive the
    // split from the items-only estimate.
    if ele_counts.iter().all(|&(_, n)| n == 0) && tax.ele_res_suffixes_needed > 0 {
        let mut remaining = tax.ele_res_suffixes_needed;
        let mut est = [fire_res, cold_res, light_res];
        while remaining > 0 {
            let idx = if est[0] <= est[1] && est[0] <= est[2] {
                0
            } else if est[1] <= est[2] {
                1
            } else {
                2
            };
            est[idx] += f64::from(values.ele_res);
            ele_counts[idx].1 = ele_counts[idx].1.saturating_add(1);
            remaining -= 1;
        }
    }
    loop {
        let mut placed_any = false;
        for (stat, count) in &mut ele_counts {
            if *count > 0 {
                *count -= 1;
                suffix_mods.push(flat_base_mod(*stat, values.ele_res));
                placed_any = true;
            }
        }
        if !placed_any {
            break;
        }
    }

    for _ in 0..tax.chaos_res_suffixes_needed {
        suffix_mods.push(flat_base_mod(StatId::ChaosResist, values.chaos_res));
    }

    for _ in 0..tax.attribute_suffixes_needed {
        let str_def = (req_str - str_cur).max(0.0);
        let dex_def = (req_dex - dex_cur).max(0.0);
        let int_def = (req_int - int_cur).max(0.0);

        let stat = if str_def > 0.0 || dex_def > 0.0 || int_def > 0.0 {
            if dex_def >= str_def && dex_def >= int_def {
                dex_cur += f64::from(values.attribute);
                StatId::Dex
            } else if int_def >= str_def {
                int_cur += f64::from(values.attribute);
                StatId::Int
            } else {
                str_cur += f64::from(values.attribute);
                StatId::Str
            }
        } else if dex_cur <= int_cur && dex_cur <= str_cur {
            dex_cur += f64::from(values.attribute);
            StatId::Dex
        } else if int_cur <= str_cur {
            int_cur += f64::from(values.attribute);
            StatId::Int
        } else {
            str_cur += f64::from(values.attribute);
            StatId::Str
        };
        suffix_mods.push(flat_base_mod(stat, values.attribute));
    }

    const GEAR_SLOTS: [ItemSlot; 8] = [
        ItemSlot::Helmet,
        ItemSlot::BodyArmour,
        ItemSlot::Gloves,
        ItemSlot::Boots,
        ItemSlot::Amulet,
        ItemSlot::Ring1,
        ItemSlot::Ring2,
        ItemSlot::Belt,
    ];

    let mut cursor = 0_usize;
    for compiled in suffix_mods {
        // First pass: prefer a non-unique slot with < 3 suffixes that does not already carry this stat.
        let mut placed =
            try_place_in_slots(&mut input.items, &GEAR_SLOTS, compiled, &mut cursor, true);
        // Second pass: fall back to any non-unique slot with < 3 suffixes.
        if !placed {
            placed =
                try_place_in_slots(&mut input.items, &GEAR_SLOTS, compiled, &mut cursor, false);
        }
        if !placed {
            break;
        }
    }
}

fn try_place_in_slots(
    equipment: &mut EquipmentSet,
    slots: &[ItemSlot],
    compiled: CompiledMod,
    cursor: &mut usize,
    avoid_duplicate_stat: bool,
) -> bool {
    for offset in 0..slots.len() {
        let idx = (*cursor + offset) % slots.len();
        let slot = slots[idx];
        let entry = slot_mut(equipment, slot);
        if entry.is_none() {
            *entry = Some(default_rare_item(slot));
        }
        let Some(item) = entry.as_mut() else {
            continue;
        };
        if item.is_unique || item.suffix_count >= MAX_AFFIXES_PER_SIDE {
            continue;
        }
        if avoid_duplicate_stat
            && item.global_mods.iter().any(|existing| {
                existing.stat == compiled.stat && existing.mod_type == ModType::Base
            })
        {
            continue;
        }
        item.global_mods.push(compiled);
        item.suffix_count += 1;
        *cursor = (idx + 1) % slots.len();
        return true;
    }
    false
}

fn apply_highway_assignments_within_capacity(input: &mut CalcBuildInput, tax: &SuffixPoolTax) {
    let cap = input.attribute_pool.available_nodes.len();
    if cap == 0 {
        return;
    }
    let mut remaining = cap;
    let str_n = usize::from(tax.highway_str_assigned).min(remaining);
    remaining -= str_n;
    let dex_n = usize::from(tax.highway_dex_assigned).min(remaining);
    remaining -= dex_n;
    let int_n = usize::from(tax.highway_int_assigned).min(remaining);

    input.attribute_pool.str_count = u16::try_from(str_n).unwrap_or(u16::MAX);
    input.attribute_pool.dex_count = u16::try_from(dex_n).unwrap_or(u16::MAX);
    input.attribute_pool.int_count = u16::try_from(int_n).unwrap_or(u16::MAX);
}

fn estimate_resists_and_attrs(input: &CalcBuildInput) -> (f64, f64, f64, f64, f64, f64) {
    let base_ele = if input.quest_rewards.campaign {
        -50.0
    } else {
        -60.0
    };
    let mut fire = base_ele;
    let mut cold = base_ele;
    let mut light = base_ele;
    let mut str_v = 5.0 * f64::from(input.attribute_pool.str_count);
    let mut dex_v = 5.0 * f64::from(input.attribute_pool.dex_count);
    let mut int_v = 5.0 * f64::from(input.attribute_pool.int_count);

    for (_, item) in input.items.iter() {
        for compiled in item
            .global_mods
            .iter()
            .chain(item.desecrated_mods.iter())
            .chain(item.corrupted_implicits.iter())
        {
            if compiled.mod_type != ModType::Base {
                continue;
            }
            let val = f64::from(compiled.value);
            match compiled.stat_id() {
                StatId::FireResist => fire += val,
                StatId::ColdResist => cold += val,
                StatId::LightningResist => light += val,
                StatId::ElementalResist => {
                    fire += val;
                    cold += val;
                    light += val;
                }
                StatId::Str => str_v += val,
                StatId::Dex => dex_v += val,
                StatId::Int => int_v += val,
                _ => {}
            }
        }
    }

    (fire, cold, light, str_v, dex_v, int_v)
}

fn max_attribute_requirements(equipment: &EquipmentSet) -> (f64, f64, f64) {
    let mut req_str = 0_u16;
    let mut req_dex = 0_u16;
    let mut req_int = 0_u16;
    for (_, item) in equipment.iter() {
        req_str = req_str.max(item.req_strength);
        req_dex = req_dex.max(item.req_dexterity);
        req_int = req_int.max(item.req_intelligence);
    }
    (f64::from(req_str), f64::from(req_dex), f64::from(req_int))
}

fn flat_base_mod(stat: StatId, value: f32) -> CompiledMod {
    CompiledMod {
        stat: stat.as_u16(),
        mod_type: ModType::Base,
        value,
        flags: 0,
        keyword_flags: 0,
        tag_offset: 0,
        tag_len: 0,
    }
}

fn slot_mut(equipment: &mut EquipmentSet, slot: ItemSlot) -> &mut Option<ParsedItem> {
    match slot {
        ItemSlot::Weapon1 => &mut equipment.weapon1,
        ItemSlot::Weapon2 => &mut equipment.weapon2,
        ItemSlot::Weapon1Swap => &mut equipment.weapon1_swap,
        ItemSlot::Weapon2Swap => &mut equipment.weapon2_swap,
        ItemSlot::Helmet => &mut equipment.helmet,
        ItemSlot::BodyArmour => &mut equipment.body_armour,
        ItemSlot::Gloves => &mut equipment.gloves,
        ItemSlot::Boots => &mut equipment.boots,
        ItemSlot::Amulet => &mut equipment.amulet,
        ItemSlot::Ring1 => &mut equipment.ring1,
        ItemSlot::Ring2 => &mut equipment.ring2,
        ItemSlot::Belt => &mut equipment.belt,
    }
}

fn default_rare_item(slot: ItemSlot) -> ParsedItem {
    let (base_name, item_type) = match slot {
        ItemSlot::Helmet => ("Rare Helmet", "Helmet"),
        ItemSlot::BodyArmour => ("Rare Body Armour", "Body Armour"),
        ItemSlot::Gloves => ("Rare Gloves", "Gloves"),
        ItemSlot::Boots => ("Rare Boots", "Boots"),
        ItemSlot::Amulet => ("Rare Amulet", "Amulet"),
        ItemSlot::Ring1 | ItemSlot::Ring2 => ("Rare Ring", "Ring"),
        ItemSlot::Belt => ("Rare Belt", "Belt"),
        _ => ("Rare Item", "Other"),
    };
    let mut item = ParsedItem::new(base_name);
    item.item_type = item_type.to_string();
    item.required_level = 1;
    item
}

#[cfg(test)]
mod tests {
    use super::*;
    use pob_calc::{ActiveSkillInput, CalcEngine, QuestRewards, ScratchEval};
    use pob_ir::graph::{ClassInfo, PassiveGraph};
    use pob_ir::schema::GameIr;
    use pob_ir::stat_ids::baseline_stat_names;

    fn minimal_ir() -> GameIr {
        let mut stat_names = vec!["Unknown".to_string()];
        stat_names.extend(baseline_stat_names().iter().map(|s| (*s).to_string()));
        GameIr {
            pob_version: "0_5".to_string(),
            stat_names,
            tag_strings: Vec::new(),
            mods: Vec::new(),
            tags: Vec::new(),
            passive_graph: PassiveGraph {
                nodes: Vec::new(),
                adjacency: Vec::new(),
                dense_index: Vec::new(),
                classes: vec![ClassInfo {
                    class_id: 10,
                    name: "Shadow".to_string(),
                    base_str: 10,
                    base_dex: 20,
                    base_int: 15,
                    start_node_id: 1,
                    ascendancies: Vec::new(),
                }],
                attribute_pool: HighwayAttributePool::default(),
                switch_options: Vec::new(),
            },
            skills: Vec::new(),
            bases: Vec::new(),
            uniques: Vec::new(),
            affixes: Vec::new(),
            runes: Vec::new(),
            mod_templates: vec![],
            granted_skills: vec![],
            ailment_thresholds: vec![],
            patch_constants: Default::default(),
        }
    }

    #[test]
    fn highway_attributes_cover_deficits_first_then_primary_stat() {
        let nodes = vec![101, 102, 103, 104, 105, 106, 107, 108];
        // Need 10 STR (2 nodes), 15 DEX (3 nodes), 5 INT (1 node) -> 6 nodes for deficits, 2 leftover -> DEX.
        let pool = solve_highway_attributes(&nodes, 10.0, 15.0, 5.0);
        assert!(pool.is_within_capacity());
        assert_eq!(pool.str_count, 2);
        assert_eq!(pool.int_count, 1);
        assert_eq!(pool.dex_count, 5);
        assert_eq!(pool.assigned(), 8);

        // When INT deficit is strictly largest, leftover goes into INT.
        let int_pool = solve_highway_attributes(&nodes, 10.0, 5.0, 15.0);
        assert!(int_pool.is_within_capacity());
        assert_eq!(int_pool.str_count, 2);
        assert_eq!(int_pool.dex_count, 1);
        assert_eq!(int_pool.int_count, 5);
        assert_eq!(int_pool.assigned(), 8);
    }

    #[test]
    fn suffix_pool_caps_75_res_legally_with_zero_violations() {
        let ir = minimal_ir();
        let budget = StageBudget::for_stage(ProgressionStage::Mid);

        let mut input = CalcBuildInput::new(80, 10);
        input.quest_rewards = QuestRewards::campaign();
        input.main_skill = ActiveSkillInput::new("BasicAttack", 17);
        input.attribute_pool = HighwayAttributePool {
            available_nodes: vec![1, 2, 3, 4, 5, 6],
            ..HighwayAttributePool::default()
        };
        // Require 50 STR, 120 DEX, 80 INT on a rare body with 1 prefix already present.
        let mut body = ParsedItem::new("Rare Body");
        body.item_type = "Body Armour".to_string();
        body.prefix_count = 1;
        body.req_strength = 50;
        body.req_dexterity = 120;
        body.req_intelligence = 80;
        input.items.body_armour = Some(body);

        // Unique ring should never be mutated.
        let mut unique_ring = ParsedItem::new("Unique Ring");
        unique_ring.is_unique = true;
        unique_ring.unique_name = "Test Unique".to_string();
        unique_ring.suffix_count = 0;
        input.items.ring1 = Some(unique_ring);

        let engine = CalcEngine::new();
        let mut scratch = ScratchEval::new();
        let pre = engine.evaluate(&ir, &input, &mut scratch);

        let tax = compute_suffix_tax(
            &budget,
            pre.fire_res,
            pre.cold_res,
            pre.lightning_res,
            pre.chaos_res,
            (50.0 - pre.str).max(0.0),
            (120.0 - pre.dex).max(0.0),
            (80.0 - pre.int).max(0.0),
            6,
            21,
        );
        materialize_legal_suffixes(&mut input, &tax, &budget);

        let post = engine.evaluate(&ir, &input, &mut scratch);
        assert!(
            post.legality.is_legal(),
            "unexpected legality violations: {:?}",
            post.legality.iter().collect::<Vec<_>>()
        );
        assert!(post.fire_res >= 75.0, "fire_res={}", post.fire_res);
        assert!(post.cold_res >= 75.0, "cold_res={}", post.cold_res);
        assert!(
            post.lightning_res >= 75.0,
            "lightning_res={}",
            post.lightning_res
        );
        assert!(
            post.chaos_res >= budget.min_chaos_res,
            "chaos_res={}",
            post.chaos_res
        );
        assert!(post.str >= 50.0);
        assert!(post.dex >= 120.0);
        assert!(post.int >= 80.0);

        for (_, item) in input.items.iter() {
            assert!(item.prefix_count <= 3);
            assert!(item.suffix_count <= 3);
        }
        assert_eq!(input.items.ring1.as_ref().unwrap().global_mods.len(), 0);
    }
}
