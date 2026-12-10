//! Formula parity tests against the vendored PoB2 0_5 data.
//!
//! These tests load the compiled IR and verify the calculator against the Lua
//! expressions in `CalcDefence.lua`, `CalcOffence.lua` and `Classes/Item.lua`.

use std::path::PathBuf;

use pob_calc::input::{ActiveSkillInput, CalcBuildInput, QuestRewards};
use pob_calc::mod_db::ScratchEval;
use pob_calc::pipeline::CalcEngine;
use pob_calc::weapon::{
    DamageType, EquipmentSet, ItemSlot, ParsedItem, RuneSocket, resolve_equipment,
};
use pob_calc::{CompiledMod, ModFlags, ModType, StatId};
use pob_ir::GameIr;
use pob_ir::loader::deserialize_ir;

fn ir() -> GameIr {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/ir.rkyv");
    deserialize_ir(&path).expect("compiled PoB2 0_5 IR is present")
}

fn mod_of(stat: StatId, mod_type: ModType, value: f32) -> CompiledMod {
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

fn attack_speed_mod(value: f32) -> CompiledMod {
    CompiledMod {
        stat: StatId::Speed.as_u16(),
        mod_type: ModType::Inc,
        value,
        flags: ModFlags::Attack.bits(),
        keyword_flags: 0,
        tag_offset: 0,
        tag_len: 0,
    }
}

fn reference_input(ir: &GameIr) -> CalcBuildInput {
    let mut input = CalcBuildInput::new(90, 10);
    input.quest_rewards = QuestRewards::none();
    input.ascendancy_id = 2;
    input.shared_nodes = vec![511, 244, 516, 1420];
    // Attribute small passives so high-level item requirements are satisfied.
    let mut attribute_nodes = 0;
    for node in &ir.passive_graph.nodes {
        let start = node.mod_offset as usize;
        let end = start + node.mod_len as usize;
        let has_attribute = ir.mods[start..end].iter().any(|compiled| {
            compiled.mod_type == ModType::Base
                && matches!(ir.stat_name(compiled.stat), "Str" | "Dex" | "Int")
        });
        if has_attribute {
            input.shared_nodes.push(node.id);
            attribute_nodes += 1;
            if attribute_nodes >= 60 {
                break;
            }
        }
    }

    let mut dagger = ParsedItem::new("Cinquedea");
    dagger.item_type = "Dagger".to_string();
    dagger.quality = 20;
    dagger.local_mods = vec![
        mod_of(StatId::PhysicalDamage, ModType::Inc, 100.0),
        attack_speed_mod(10.0),
    ];
    dagger.global_mods = vec![
        mod_of(StatId::Life, ModType::Base, 40.0),
        mod_of(StatId::Damage, ModType::Inc, 20.0),
        mod_of(StatId::PoisonChance, ModType::Base, 100.0),
        mod_of(StatId::BleedChance, ModType::Base, 100.0),
        mod_of(StatId::ImpaleChance, ModType::Base, 100.0),
    ];

    let mut body = ParsedItem::new("Assassin Garb");
    body.item_type = "Body Armour".to_string();
    body.quality = 20;
    body.global_mods = vec![
        mod_of(StatId::Life, ModType::Base, 80.0),
        mod_of(StatId::Evasion, ModType::Inc, 50.0),
    ];
    body.runes = vec![RuneSocket::new("Iron Rune")];

    let mut helmet = ParsedItem::new("Assassin Hood");
    helmet.item_type = "Helmet".to_string();
    helmet.quality = 0;
    helmet.global_mods = vec![mod_of(StatId::EnergyShield, ModType::Base, 20.0)];

    input.items = EquipmentSet {
        weapon1: Some(dagger),
        body_armour: Some(body),
        helmet: Some(helmet),
        ..EquipmentSet::default()
    };
    input.main_skill = ActiveSkillInput::new("IceStrikePlayer", 20);
    input
}

fn formula_input() -> CalcBuildInput {
    let mut input = CalcBuildInput::new(90, 10);
    input.quest_rewards = QuestRewards::none();
    let mut dagger = ParsedItem::new("Cinquedea");
    dagger.item_type = "Dagger".to_string();
    dagger.quality = 20;
    dagger.local_mods = vec![mod_of(StatId::PhysicalDamage, ModType::Inc, 100.0)];

    let mut body = ParsedItem::new("Test Body");
    body.item_type = "Body Armour".to_string();
    body.quality = 20;
    body.base_armour = Some(pob_calc::weapon::ArmourBaseStats {
        evasion: 248.0,
        energy_shield: 76.0,
        ..Default::default()
    });

    let mut helmet = ParsedItem::new("Test Helmet");
    helmet.item_type = "Helmet".to_string();
    helmet.global_mods = vec![mod_of(StatId::EnergyShield, ModType::Base, 20.0)];

    input.items = EquipmentSet {
        weapon1: Some(dagger),
        body_armour: Some(body),
        helmet: Some(helmet),
        ..EquipmentSet::default()
    };
    input.main_skill = ActiveSkillInput::new("IceStrikePlayer", 20);
    input
}

#[test]
fn local_weapon_resolution_matches_item_lua() {
    let ir = ir();
    let input = reference_input(&ir);
    let resolved = resolve_equipment(&ir, &input.items);
    let weapon = &resolved.set1.main_hand;
    assert!(weapon.present);
    // Cinquedea 21-62 physical, 100% local increased physical, 20% quality.
    assert_eq!(weapon.min[DamageType::Physical.index()], 50.0);
    assert_eq!(weapon.max[DamageType::Physical.index()], 149.0);
    // 1.55 aps * 1.10 local attack speed.
    assert_eq!(weapon.aps, 1.71);
    // Base crit 15%.
    assert_eq!(weapon.crit, 15.0);
}

#[test]
fn armour_resolution_matches_item_lua() {
    let ir = ir();
    let input = formula_input();
    let resolved = resolve_equipment(&ir, &input.items);
    // Test body: 248 evasion and 76 energy shield at 20% quality.
    assert_eq!(resolved.defences.evasion, 298.0);
    assert_eq!(resolved.defences.energy_shield, 91.0);
    assert_eq!(resolved.defences.armour, 0.0);
}

#[test]
fn pools_resistances_and_accuracy_match_pob_formulas() {
    let ir = ir();
    let input = formula_input();
    let engine = CalcEngine::new();
    let output = engine.evaluate(&ir, &input, &mut ScratchEval::new());

    // Level 90 Monk: 12*90 + 16 base life, +2*Str.
    assert_eq!(output.str, 7.0);
    assert_eq!(output.int, 11.0);
    let expected_life = 12.0 * 90.0 + 16.0 + output.str * 2.0;
    assert!((output.life - expected_life).abs() < 1e-9);
    let expected_mana = 4.0 * 90.0 + 30.0 + output.int * 2.0;
    assert!((output.mana - expected_mana).abs() < 1e-9);

    // Body armour evasion 298 + base evasion 7. Energy shield 91 + 20 helmet.
    assert!((output.evasion - 305.0).abs() < 1e-9);
    assert!((output.energy_shield - 111.0).abs() < 1e-9);
    assert_eq!(output.fire_res, -60.0);
    assert_eq!(output.cold_res, -60.0);
    assert_eq!(output.lightning_res, -60.0);
    assert_eq!(output.chaos_res, 0.0);

    let accuracy_base = 6.0 * 89.0 + output.dex * 6.0;
    let expected_hit = ((accuracy_base * 1.25) / (accuracy_base + 1175.0 * 0.3) * 100.0).round();
    let expected_hit = expected_hit.clamp(5.0, 100.0);
    assert!((output.hit_chance - expected_hit).abs() < 1e-9);
}

#[test]
fn critical_strike_and_speed_match_offence_formulas() {
    let ir = ir();
    let input = formula_input();
    let engine = CalcEngine::new();
    let output = engine.evaluate(&ir, &input, &mut ScratchEval::new());

    // Weapon crit 15%, then the crit confirmation roll multiplies by hit chance.
    let expected_crit = 15.0 * output.hit_chance / 100.0;
    assert!((output.crit_chance - expected_crit).abs() < 1e-5);
    assert!((output.crit_multiplier - 2.0).abs() < 1e-9);

    // 1.55 aps * 1.40 Ice Strike attack speed multiplier.
    let expected_speed = 1.55_f64 * 1.40;
    assert!((output.speed - expected_speed).abs() < 1e-6);

    assert!(output.average_damage > 0.0);
    assert!(output.total_dps > 0.0);
    assert!(output.combined_dps >= output.total_dps);
}

#[test]
fn poison_and_bleed_use_pob_base_percentages_and_legacy_impale_is_disabled() {
    let ir = ir();
    let input = reference_input(&ir);
    let engine = CalcEngine::new();
    let output = engine.evaluate(&ir, &input, &mut ScratchEval::new());

    assert!(output.poison_dps > 0.0);
    assert!(output.bleed_dps > 0.0);
    assert_eq!(output.impale_dps, 0.0);
    // Poison is 20%/s and bleed is 15%/s before mitigation. Both scale from
    // the physical (and chaos for poison) part of the hit.
    assert!(output.poison_dps < output.total_dps * 2.0);
    assert!(output.bleed_dps < output.total_dps * 2.0);
    assert!(output.combined_dps > output.bleed_dps + output.poison_dps);
}

#[test]
fn max_hits_and_ehp_are_finite_and_formula_consistent() {
    let ir = ir();
    let input = reference_input(&ir);
    let engine = CalcEngine::new();
    let output = engine.evaluate(&ir, &input, &mut ScratchEval::new());

    assert!(output.phys_max_hit.is_finite() && output.phys_max_hit > 0.0);
    assert!(output.fire_max_hit.is_finite() && output.fire_max_hit > 0.0);
    assert!(output.cold_max_hit.is_finite() && output.cold_max_hit > 0.0);
    assert!(output.lightning_max_hit.is_finite() && output.lightning_max_hit > 0.0);
    assert!(output.chaos_max_hit.is_finite() && output.chaos_max_hit > 0.0);
    assert!(output.total_ehp.is_finite() && output.total_ehp > 0.0);

    // Negative fire resistance increases damage taken, so the max fire hit is
    // lower than the raw pool.
    let pool = output.life
        + output.mana
        + output.energy_shield * (1.0 - 0.5 * (386.0 / (965.0 + 3.0 * 965.0 + 386.0)));
    assert!(output.fire_max_hit < pool);
}

#[test]
fn tree_delta_changes_only_the_requested_stats() {
    let ir = ir();
    let input = reference_input(&ir);
    let engine = CalcEngine::new();
    let snapshot = engine.prepare_snapshot(&ir, &input);
    let mut scratch = ScratchEval::new();
    let before = engine.evaluate_tree_delta(&ir, &snapshot, &[], &[], &mut scratch);

    let added = [mod_of(StatId::Damage, ModType::Inc, 50.0)];
    let after = engine.evaluate_tree_delta(&ir, &snapshot, &added, &[], &mut scratch);
    assert!(after.total_dps > before.total_dps);
    assert_eq!(after.life, before.life);
    assert_eq!(after.armour, before.armour);

    let restored = engine.evaluate_tree_delta(&ir, &snapshot, &[], &[], &mut scratch);
    assert!((restored.total_dps - before.total_dps).abs() < 1e-9);
}

#[test]
fn reference_build_is_legal() {
    let ir = ir();
    let input = reference_input(&ir);
    let output = CalcEngine::new().evaluate(&ir, &input, &mut ScratchEval::new());
    assert!(
        output.legality.is_legal(),
        "unexpected violations: {:?}",
        output.legality
    );
    assert_eq!(output.keystones, Default::default());
}

#[test]
fn weapon_set_two_resolves_independently() {
    let ir = ir();
    let mut input = reference_input(&ir);
    let mut spear = ParsedItem::new("Akoyan Spear");
    spear.item_type = "Spear".to_string();
    spear.quality = 20;
    spear.local_mods = vec![mod_of(StatId::PhysicalDamage, ModType::Inc, 50.0)];
    input.items.weapon1_swap = Some(spear);
    input.main_skill = ActiveSkillInput::new("SpearThrowPlayer", 20);
    input.active_weapon_set = 2;
    let engine = CalcEngine::new();
    let snapshot = engine.prepare_snapshot(&ir, &input);
    assert!(snapshot.weapons[1].main_hand.present);
    assert!(snapshot.weapons[1].main_hand.min[0] > 0.0);
    assert!(snapshot.weapons[0].main_hand.present);
    let output = engine.evaluate_tree_delta(&ir, &snapshot, &[], &[], &mut ScratchEval::new());
    assert!(output.total_dps > 0.0);
}

#[test]
fn item_slot_legality_detects_affix_overflow() {
    let ir = ir();
    let mut input = reference_input(&ir);
    if let Some(weapon) = input.items.weapon1.as_mut() {
        weapon.prefix_count = 4;
        weapon.suffix_count = 4;
    }
    let output = CalcEngine::new().evaluate(&ir, &input, &mut ScratchEval::new());
    assert!(!output.legality.is_legal());
    assert!(output.legality.len() >= 2);
}

#[test]
fn all_shadow_slice_weapon_classes_resolve() {
    let ir = ir();
    for (base, item_type) in [
        ("Cinquedea", "Dagger"),
        ("Talon Claw", "Claw"),
        ("Akoyan Spear", "Spear"),
    ] {
        let mut item = ParsedItem::new(base);
        item.item_type = item_type.to_string();
        let equipment = EquipmentSet {
            weapon1: Some(item),
            ..EquipmentSet::default()
        };
        let resolved = resolve_equipment(&ir, &equipment);
        assert!(resolved.set1.main_hand.present, "{base}");
        assert!(resolved.set1.main_hand.aps > 0.0, "{base}");
        assert!(resolved.set1.main_hand.crit > 0.0, "{base}");
    }
    // Bow shot is a real Shadow-slice ranged option.
    let mut bow = ParsedItem::new("Crude Bow");
    bow.item_type = "Bow".to_string();
    let equipment = EquipmentSet {
        weapon1: Some(bow),
        ..EquipmentSet::default()
    };
    let resolved = resolve_equipment(&ir, &equipment);
    assert!(resolved.set1.main_hand.present);
    assert!(resolved.set1.main_hand.is_ranged);
    assert!(resolved.set1.main_hand.is_two_hand);
}

#[test]
fn item_slots_are_stable() {
    assert_eq!(ItemSlot::ALL.len(), 12);
    assert!(ItemSlot::Weapon1.is_weapon_set());
    assert!(!ItemSlot::Helmet.is_weapon_set());
}

#[test]
fn campaign_quest_rewards_match_pob2_defaults() {
    let ir = ir();
    let input = CalcBuildInput::new(90, 10);
    let output = CalcEngine::new().evaluate(&ir, &input, &mut ScratchEval::new());

    // PoB2 enables the fixed campaign rewards by default: +20 life, 5% life,
    // 5% mana, 100 spirit, and +10% to each elemental resistance.
    assert_eq!(output.life, 1187.0);
    assert_eq!(output.mana, 433.0);
    assert_eq!(output.spirit, 100.0);
    assert_eq!(output.spirit_unreserved, 100.0);
    assert_eq!(output.fire_res, -50.0);
    assert_eq!(output.cold_res, -50.0);
    assert_eq!(output.lightning_res, -50.0);

    let mut without_rewards = input;
    without_rewards.quest_rewards = QuestRewards::none();
    let bare = CalcEngine::new().evaluate(&ir, &without_rewards, &mut ScratchEval::new());
    assert_eq!(bare.life, 1110.0);
    assert_eq!(bare.mana, 412.0);
    assert_eq!(bare.spirit, 1.0);
    assert_eq!(bare.fire_res, -60.0);
}

#[test]
fn compiled_ir_contains_coordinates_attribute_pool_patch_constants_and_bonded_runes() {
    let ir = ir();
    // PassiveNode (x, y) coordinates extracted from PoB2 tree.
    let non_zero_coords = ir
        .passive_graph
        .nodes
        .iter()
        .filter(|node| node.x != 0.0 || node.y != 0.0)
        .count();
    assert!(
        non_zero_coords > 4000,
        "expected >4000 nodes with extracted (x, y) coordinates, found {non_zero_coords}"
    );

    // Spatial radius lookup around a real jewel socket.
    let jewel_socket = ir
        .passive_graph
        .nodes
        .iter()
        .find(|node| node.node_type == pob_ir::PassiveNodeType::JewelSocket)
        .expect("at least one jewel socket in tree");
    let nearby = ir.passive_graph.nodes_in_radius(jewel_socket.id, 1500.0);
    assert!(
        nearby.len() > 5,
        "expected multiple nodes within radius 1500 of jewel socket {}, got {}",
        jewel_socket.id,
        nearby.len()
    );

    // Flexible highway attribute pool populated from real tree.
    assert!(
        !ir.passive_graph.attribute_pool.available_nodes.is_empty(),
        "attribute pool should list flexible attribute nodes"
    );

    // Patch constants match PoB2 0_5 data.
    assert!((ir.patch_constants.poison_base_dps_fraction - 0.20).abs() < 1e-9);
    assert!((ir.patch_constants.poison_base_duration_s - 2.0).abs() < 1e-9);
    assert!((ir.patch_constants.bleed_base_dps_fraction - 0.15).abs() < 1e-9);
    assert!((ir.patch_constants.bleed_base_duration_s - 5.0).abs() < 1e-9);

    // Bonded runes extracted in data/ir.rkyv and applied only when `is_bonded == true`.
    let bonded_rune = ir
        .runes
        .iter()
        .find(|rune| rune.bonded_mod_len > 0 && rune.slot_type.eq_ignore_ascii_case("armour"))
        .expect("expected at least one armour rune with bonded mods");

    let mut unbonded_body = ParsedItem::new("Assassin Garb");
    unbonded_body.item_type = "Body Armour".to_string();
    unbonded_body.runes = vec![RuneSocket::new(bonded_rune.name.clone())];
    let unbonded_res = resolve_equipment(
        &ir,
        &EquipmentSet {
            body_armour: Some(unbonded_body),
            ..EquipmentSet::default()
        },
    );

    let mut bonded_body = ParsedItem::new("Assassin Garb");
    bonded_body.item_type = "Body Armour".to_string();
    bonded_body.runes = vec![RuneSocket::bonded(bonded_rune.name.clone())];
    let bonded_res = resolve_equipment(
        &ir,
        &EquipmentSet {
            body_armour: Some(bonded_body),
            ..EquipmentSet::default()
        },
    );

    assert!(
        bonded_res.global_mods.len() > unbonded_res.global_mods.len()
            || bonded_res.defences != unbonded_res.defences,
        "bonded rune {} should add bonded modifiers",
        bonded_rune.name
    );
}
