//! Focused live-oracle regressions for offensive damage calculations.

use std::path::Path;

use pob_calc::input::{ActiveSkillInput, CalcBuildInput, QuestRewards, SupportGemInput};
use pob_calc::mod_db::ScratchEval;
use pob_calc::pipeline::CalcEngine;
use pob_calc::weapon::ParsedItem;
use pob_ir::{CompiledMod, ModType, StatId, deserialize_ir};
use pob_oracle::{
    BuildSpec, ConfigInput, ItemSpec, OraclePool, SkillGemSpec, SkillGroupSpec, generate_pob2_xml,
    relative_error,
};

#[test]
fn shattering_concoction_flat_damage_is_not_counted_twice() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let vendor = root.join("vendor/PathOfBuilding-PoE2");
    if !vendor.join("src/HeadlessWrapper.lua").is_file() {
        return;
    }
    let ir = deserialize_ir(&root.join("data/ir.rkyv")).expect("compiled IR");
    let pool = OraclePool::new(Some(&vendor), 1).expect("oracle");
    for level in [1, 10, 20] {
        let spec = BuildSpec {
            name: "Concoction".into(),
            description: String::new(),
            level: 95,
            class_name: "Ranger".into(),
            ascendancy_name: "Deadeye".into(),
            class_id: 2,
            ascend_class_id: 1,
            tree_version: "0_5".into(),
            target_version: "0_1".into(),
            main_socket_group: 1,
            use_second_weapon_set: false,
            passive_nodes: vec![],
            weapon_set1_nodes: vec![],
            weapon_set2_nodes: vec![],
            ascendancy_nodes: vec![],
            attribute_str_nodes: vec![],
            attribute_dex_nodes: vec![],
            attribute_int_nodes: vec![],
            items: vec![],
            jewel_sockets: vec![],
            skill_groups: vec![SkillGroupSpec {
                label: "Shattering Concoction".into(),
                enabled: true,
                include_in_full_dps: true,
                main_active_skill: 1,
                gems: vec![SkillGemSpec {
                    name_spec: "Shattering Concoction".into(),
                    skill_id: "ShatteringConcoctionPlayer".into(),
                    gem_id: "Metadata/Items/Gems/SkillGemAscendancyShatteringConcoction".into(),
                    variant_id: "AscendancyShatteringConcoction".into(),
                    level,
                    quality: 0,
                    enabled: true,
                    skill_part: 0,
                }],
            }],
            config: vec![
                ConfigInput::number("enemyLevel", 82.0),
                ConfigInput::string("enemyIsBoss", "Pinnacle"),
            ],
        };
        let oracle = pool.eval_xml(&generate_pob2_xml(&spec)).expect("eval");
        let mut input = CalcBuildInput::new(95, 2);
        input.ascendancy_id = 1;
        input.quest_rewards = QuestRewards::campaign();
        input.main_skill = ActiveSkillInput::new("ShatteringConcoctionPlayer", level as u16);
        let actual = CalcEngine::new().evaluate(&ir, &input, &mut ScratchEval::default());
        for (name, native, expected) in [
            (
                "average_damage",
                actual.average_damage,
                oracle.average_damage,
            ),
            ("total_dps", actual.total_dps, oracle.total_dps),
        ] {
            assert!(
                relative_error(native, expected) < 1e-4,
                "level {level} {name}: native {native}, oracle {expected}"
            );
        }
    }
}

#[test]
fn bow_damage_more_sources_are_rounded_separately() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let vendor = root.join("vendor/PathOfBuilding-PoE2");
    if !vendor.join("src/HeadlessWrapper.lua").is_file() {
        return;
    }
    let ir = deserialize_ir(&root.join("data/ir.rkyv")).expect("compiled IR");
    let pool = OraclePool::new(Some(&vendor), 1).expect("oracle");
    for (name, id, gem, variant) in [
        (
            "Lightning Arrow",
            "LightningArrowPlayer",
            "Metadata/Items/Gems/SkillGemLightningArrow",
            "LightningArrow",
        ),
        (
            "Snipe",
            "SnipePlayer",
            "Metadata/Items/Gems/SkillGemSnipe",
            "Snipe",
        ),
    ] {
        for point_blank in [false, true] {
            for chaos_support in [false, true] {
                for charged_support in [false, true] {
                    for other_supports in 0..=4 {
                        let mut nodes =
                            vec![50459, 46990, 56651, 39723, 61461, 38143, 42416, 43746];
                        if point_blank {
                            nodes.push(41875);
                        }
                        let mut gems = vec![SkillGemSpec {
                            name_spec: name.into(),
                            skill_id: id.into(),
                            gem_id: gem.into(),
                            variant_id: variant.into(),
                            level: 20,
                            quality: 0,
                            enabled: true,
                            skill_part: 0,
                        }];
                        if chaos_support {
                            gems.push(SkillGemSpec {
                                name_spec: "Uul-Netol's Embrace".into(),
                                skill_id: "SupportUulNetolsEmbracePlayer".into(),
                                gem_id: "Metadata/Items/Gem/SupportGemUulNetolsEmbrace".into(),
                                variant_id: "UulNetolsEmbraceSupport".into(),
                                level: 1,
                                quality: 0,
                                enabled: true,
                                skill_part: 0,
                            });
                        }
                        if charged_support {
                            gems.push(SkillGemSpec {
                                name_spec: "Charged Shots II".into(),
                                skill_id: "SupportChargedShotsPlayerTwo".into(),
                                gem_id: "Metadata/Items/Gem/SupportGemChargedShotsTwo".into(),
                                variant_id: "ChargedShotsSupportTwo".into(),
                                level: 1,
                                quality: 0,
                                enabled: true,
                                skill_part: 0,
                            });
                        }
                        let other_gems = [
                            (
                                "Elemental Armament II",
                                "SupportElementalArmamentPlayerTwo",
                                "Metadata/Items/Gems/SupportGemPrimalArmamentTwo",
                                "ElementalArmamentSupportTwo",
                            ),
                            (
                                "Elemental Focus",
                                "SupportElementalFocusPlayer",
                                "Metadata/Items/Gems/SupportGemElementalFocus",
                                "ElementalFocusSupport",
                            ),
                            (
                                "Close Combat II",
                                "SupportCloseCombatPlayerTwo",
                                "Metadata/Items/Gems/SupportGemCloseCombatTwo",
                                "CloseCombatSupportTwo",
                            ),
                        ];
                        {
                            gems.extend(
                                other_gems
                                    .iter()
                                    .enumerate()
                                    .filter(|(i, _)| {
                                        other_supports == 4 || *i + 1 == other_supports
                                    })
                                    .map(|(_, (name, skill, gem, variant))| SkillGemSpec {
                                        name_spec: (*name).into(),
                                        skill_id: (*skill).into(),
                                        gem_id: (*gem).into(),
                                        variant_id: (*variant).into(),
                                        level: 1,
                                        quality: 0,
                                        enabled: true,
                                        skill_part: 0,
                                    }),
                            );
                        }
                        let spec = BuildSpec {
                name: "Lightning Arrow".into(), description: String::new(), level: 95,
                class_name: "Ranger".into(), ascendancy_name: "Deadeye".into(), class_id: 2,
                ascend_class_id: 1, tree_version: "0_5".into(), target_version: "0_1".into(),
                main_socket_group: 1, use_second_weapon_set: false,
                passive_nodes: nodes.iter().copied().map(u64::from).collect(),
                weapon_set1_nodes: vec![], weapon_set2_nodes: vec![], ascendancy_nodes: vec![],
                attribute_str_nodes: vec![], attribute_dex_nodes: vec![], attribute_int_nodes: vec![],
                jewel_sockets: vec![],
                items: vec![ItemSpec {
                    id: 1, slot: Some("Weapon 1".into()),
                    raw: "Rarity: RARE\nTest Bow\nObliterator Bow\n--------\nItem Level: 95\nQuality: 20\n--------\nAdds 43 to 84 Physical Damage\n216% increased Physical Damage\n51% increased Critical Hit Chance\n".into(),
                }],
                skill_groups: vec![SkillGroupSpec {
                    label: "Lightning Arrow".into(), enabled: true, include_in_full_dps: true,
                    main_active_skill: 1, gems,
                }],
                config: vec![ConfigInput::number("enemyLevel", 82.0), ConfigInput::string("enemyIsBoss", "Pinnacle")],
            };
                        let oracle = pool.eval_xml(&generate_pob2_xml(&spec)).expect("eval");
                        let mut input = CalcBuildInput::new(95, 2);
                        input.ascendancy_id = 1;
                        input.quest_rewards = QuestRewards::campaign();
                        input.shared_nodes = nodes;
                        let compiled = |stat: StatId, mod_type, value| CompiledMod {
                            stat: stat.as_u16(),
                            mod_type,
                            value,
                            flags: 0,
                            keyword_flags: 0,
                            tag_offset: 0,
                            tag_len: 0,
                        };
                        let mut bow = ParsedItem::new("Obliterator Bow");
                        bow.item_type = "Bow".into();
                        bow.quality = 20;
                        bow.local_mods = vec![
                            compiled(StatId::PhysicalMin, ModType::Base, 43.0),
                            compiled(StatId::PhysicalMax, ModType::Base, 84.0),
                            compiled(StatId::PhysicalDamage, ModType::Inc, 216.0),
                            compiled(StatId::CritChance, ModType::Inc, 51.0),
                        ];
                        input.items.weapon1 = Some(bow);
                        input.main_skill = ActiveSkillInput::new(id, 20);
                        if chaos_support {
                            input
                                .main_skill
                                .supports
                                .push(SupportGemInput::new("SupportUulNetolsEmbracePlayer", 1));
                        }
                        if charged_support {
                            input
                                .main_skill
                                .supports
                                .push(SupportGemInput::new("SupportChargedShotsPlayerTwo", 1));
                        }
                        {
                            input.main_skill.supports.extend(
                                other_gems
                                    .iter()
                                    .enumerate()
                                    .filter(|(i, _)| {
                                        other_supports == 4 || *i + 1 == other_supports
                                    })
                                    .map(|(_, (_, skill, _, _))| SupportGemInput::new(*skill, 1)),
                            );
                        }
                        let actual =
                            CalcEngine::new().evaluate(&ir, &input, &mut ScratchEval::default());
                        assert!(
                            relative_error(actual.average_damage, oracle.average_damage) < 1e-4,
                            "{name} point_blank={point_blank} chaos_support={chaos_support} charged_support={charged_support} other_supports={other_supports}: native {}, oracle {}",
                            actual.average_damage,
                            oracle.average_damage
                        );
                    }
                }
            }
        }
    }
}
