//! Live Headless PoB2 parity tests for Stage 1 Endgame Mechanics (< 0.01% drift).
//!
//! Tests:
//! (a) Full 8-point Ascendancy trees (Pathfinder, Deadeye, Invoker, Amazon)
//! (b) Elemental & Chaos Infusion supports (Cold/Lightning/Chaos Attunement) + Rapid Attacks II / Heft
//! (c) Earned Charges + Charge Regulation + Combat Frenzy
//! (d) Spirit buffs (Wind Dancer, Herald of Ice, Herald of Thunder) + Curses/Marks
//!     (Despair, Vulnerability, Sniper's Mark)
//! (e) +4/+5 to Level of all Projectile/Melee Skills, 20% Gem Quality, local +Base Crit Chance,
//!     and Iron Rune x 2

use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use pob_calc::input::{ActiveSkillInput, CalcBuildInput, QuestRewards, SupportGemInput};
use pob_calc::mod_db::ScratchEval;
use pob_calc::pipeline::{CalcEngine, CalcOutput};
use pob_calc::weapon::{EquipmentSet, ParsedItem, RuneSocket};
use pob_ir::loader::deserialize_ir;
use pob_ir::{CompiledMod, GameIr, ModFlags, ModType, StatId};
use pob_oracle::{
    BuildSpec, ConfigInput, ItemSpec, OracleOutput, OraclePool, SkillGemSpec, SkillGroupSpec,
    class_and_ascendancy_ids, generate_pob2_xml, relative_error,
};

const MAX_REL_DRIFT: f64 = 1e-4; // 0.01%

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn shared_ir() -> &'static GameIr {
    static IR: OnceLock<GameIr> = OnceLock::new();
    IR.get_or_init(|| deserialize_ir(&workspace_root().join("data/ir.rkyv")).expect("compiled IR"))
}

fn shared_pool() -> Option<&'static OraclePool> {
    static POOL: OnceLock<Option<OraclePool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let vendor = workspace_root().join("vendor/PathOfBuilding-PoE2");
        if !vendor.join("src/HeadlessWrapper.lua").is_file() {
            return None;
        }
        Some(OraclePool::new(Some(&vendor), 2).expect("start Headless PoB2"))
    })
    .as_ref()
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

fn mod_flags(stat: StatId, mod_type: ModType, value: f32, flags: ModFlags) -> CompiledMod {
    CompiledMod {
        stat: stat.as_u16(),
        mod_type,
        value,
        flags: flags.bits(),
        keyword_flags: 0,
        tag_offset: 0,
        tag_len: 0,
    }
}

fn gem_level_bonus_mod(ir: &GameIr, tag_lower: &str, value: f32) -> CompiledMod {
    let needle = format!("GemTag:{tag_lower}");
    for aff in &ir.affixes {
        let start = aff.mod_offset as usize;
        let end = start + aff.mod_len as usize;
        for compiled in &ir.mods[start..end] {
            if compiled.stat_id() == StatId::GemLevelBonus
                && compiled.tags(&ir.tags).iter().any(|t| match *t {
                    pob_ir::Tag::Condition { var_id, neg } => {
                        !neg && ir.tag_strings.get(var_id as usize).map(String::as_str)
                            == Some(&needle)
                    }
                    _ => false,
                })
                && compiled.tags(&ir.tags).len() == 1
            {
                let mut m = *compiled;
                m.value = value;
                return m;
            }
        }
    }
    panic!("could not find GemLevelBonus template for tag {tag_lower}");
}

#[allow(clippy::too_many_arguments)]
fn build_spec(
    name: &str,
    level: u32,
    class_name: &str,
    ascendancy_name: &str,
    ascendancy_nodes: Vec<u32>,
    items: Vec<ItemSpec>,
    skill_groups: Vec<SkillGroupSpec>,
    config: Vec<ConfigInput>,
) -> BuildSpec {
    let (class_id, ascend_class_id) = class_and_ascendancy_ids(class_name, ascendancy_name);
    BuildSpec {
        name: name.to_string(),
        description: String::new(),
        level,
        class_name: class_name.to_string(),
        ascendancy_name: ascendancy_name.to_string(),
        class_id,
        ascend_class_id,
        tree_version: "0_5".to_string(),
        target_version: "0_1".to_string(),
        main_socket_group: 1,
        use_second_weapon_set: false,
        passive_nodes: Vec::new(),
        weapon_set1_nodes: Vec::new(),
        weapon_set2_nodes: Vec::new(),
        ascendancy_nodes: ascendancy_nodes.into_iter().map(u64::from).collect(),
        attribute_str_nodes: Vec::new(),
        attribute_dex_nodes: Vec::new(),
        attribute_int_nodes: Vec::new(),
        items,
        jewel_sockets: Vec::new(),
        skill_groups,
        config,
    }
}

fn make_rare_item(
    id: u32,
    slot: &str,
    name: &str,
    base: &str,
    quality: u32,
    runes: &[&str],
    lines: &[&str],
) -> ItemSpec {
    let mut raw = format!("Rarity: RARE\n{name}\n{base}\n--------\nItem Level: 82\n");
    if quality > 0 {
        raw.push_str(&format!("Quality: {quality}\n"));
    }
    if !runes.is_empty() {
        let sockets = std::iter::repeat_n("S", runes.len())
            .collect::<Vec<_>>()
            .join(" ");
        raw.push_str(&format!("Sockets: {sockets}\n"));
        for r in runes {
            raw.push_str(&format!("Rune: {r}\n"));
        }
    }
    raw.push_str("--------\n");
    for line in lines {
        raw.push_str(line);
        raw.push('\n');
    }
    ItemSpec {
        id,
        raw,
        slot: Some(slot.to_string()),
    }
}

fn make_gem(
    name_spec: &str,
    skill_id: &str,
    gem_id: &str,
    variant_id: &str,
    level: u32,
    quality: u32,
) -> SkillGemSpec {
    SkillGemSpec {
        name_spec: name_spec.to_string(),
        skill_id: skill_id.to_string(),
        gem_id: gem_id.to_string(),
        variant_id: variant_id.to_string(),
        level,
        quality,
        enabled: true,
        skill_part: 0,
    }
}

fn base_enemy_config() -> Vec<ConfigInput> {
    vec![
        ConfigInput::number("enemyLevel", 82.0),
        ConfigInput::string("enemyIsBoss", "Pinnacle"),
    ]
}

/// Select a valid connected 8-point ascendancy tree (excluding start node from point count),
/// prioritising nodes whose names contain any substring in `preferred_names`.
fn pick_8_point_ascendancy(
    ir: &GameIr,
    class_name: &str,
    ascendancy_name: &str,
    preferred_names: &[&str],
) -> (u32, u32, Vec<u32>) {
    let (class_id, asc_id) = class_and_ascendancy_ids(class_name, ascendancy_name);
    let asc_info = ir
        .passive_graph
        .ascendancy_info(class_id, asc_id)
        .unwrap_or_else(|| panic!("missing ascendancy {class_name}/{ascendancy_name}"));
    let start_id = asc_info.start_node_id;
    let allowed: HashSet<u32> = ir
        .passive_graph
        .ascendancy_nodes_for(class_id, asc_id)
        .into_iter()
        .collect();

    let shortest_in_asc = |from: u32, to: u32| -> Vec<u32> {
        let mut parents = std::collections::HashMap::new();
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        visited.insert(from);
        queue.push_back(from);
        while let Some(cur) = queue.pop_front() {
            if cur == to {
                let mut path = Vec::new();
                let mut p = to;
                while p != from {
                    path.push(p);
                    p = parents[&p];
                }
                path.reverse();
                return path;
            }
            for &nbr in ir.passive_graph.neighbours(cur) {
                if (allowed.contains(&nbr) || nbr == start_id) && visited.insert(nbr) {
                    parents.insert(nbr, cur);
                    queue.push_back(nbr);
                }
            }
        }
        Vec::new()
    };

    let mut chosen: Vec<u32> = Vec::new();
    let mut chosen_set: HashSet<u32> = HashSet::new();

    for pref in preferred_names {
        if let Some(&target_id) = allowed
            .iter()
            .filter(|&&id| {
                ir.passive_graph
                    .node(id)
                    .is_some_and(|n| n.name.contains(pref))
            })
            .min()
        {
            let path = shortest_in_asc(start_id, target_id);
            if chosen.len() + path.iter().filter(|id| !chosen_set.contains(id)).count() <= 8 {
                for id in path {
                    if id != start_id && chosen_set.insert(id) {
                        chosen.push(id);
                    }
                }
            }
        }
    }

    // Top up to 8 points via BFS inside the ascendancy subtree.
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(start_id);
    queue.push_back(start_id);
    while chosen.len() < 8 {
        let Some(cur) = queue.pop_front() else {
            break;
        };
        let mut nbrs: Vec<u32> = ir.passive_graph.neighbours(cur).to_vec();
        nbrs.sort_unstable();
        for nbr in nbrs {
            if allowed.contains(&nbr) && visited.insert(nbr) {
                if chosen_set.insert(nbr) {
                    chosen.push(nbr);
                    if chosen.len() == 8 {
                        break;
                    }
                }
                queue.push_back(nbr);
            }
        }
    }

    ir.passive_graph
        .validate_ascendancy_allocation(class_id, asc_id, &chosen, 8)
        .expect("picked 8-point ascendancy tree must be valid");
    assert_eq!(chosen.len(), 8);
    (class_id, asc_id, chosen)
}

fn check_parity(
    label: &str,
    native: &CalcOutput,
    oracle: &OracleOutput,
    extra_fields: &[(&str, f64, f64)],
) {
    let mut checks = vec![
        ("life", oracle.life, native.life),
        ("mana", oracle.mana, native.mana),
        ("energy_shield", oracle.energy_shield, native.energy_shield),
        ("spirit", oracle.spirit, native.spirit),
        (
            "spirit_unreserved",
            oracle.spirit_unreserved,
            native.spirit_unreserved,
        ),
        ("str", oracle.str, native.str),
        ("dex", oracle.dex, native.dex),
        ("int", oracle.int, native.int),
        ("armour", oracle.armour, native.armour),
        ("evasion", oracle.evasion, native.evasion),
        ("hit_chance", oracle.hit_chance, native.hit_chance),
        ("crit_chance", oracle.crit_chance, native.crit_chance),
        (
            "crit_multiplier",
            oracle.crit_multiplier,
            native.crit_multiplier,
        ),
        ("speed", oracle.speed, native.speed),
        (
            "average_damage",
            oracle.average_damage,
            native.average_damage,
        ),
        ("total_dps", oracle.total_dps, native.total_dps),
        ("combined_dps", oracle.combined_dps, native.combined_dps),
        ("mana_cost", oracle.mana_cost, native.mana_cost),
    ];
    checks.extend_from_slice(extra_fields);

    let mut max_drift = 0.0_f64;
    let mut worst_name = "";
    for (name, exp, act) in checks {
        let rel = relative_error(exp, act);
        if rel > max_drift {
            max_drift = rel;
            worst_name = name;
        }
        assert!(
            rel <= MAX_REL_DRIFT,
            "[{label}] {name} drift {:.6}% > {:.4}% (oracle={exp}, native={act})",
            rel * 100.0,
            MAX_REL_DRIFT * 100.0
        );
    }
    eprintln!(
        "[{label}] max relative drift = {:.6}% (worst field: {worst_name})",
        max_drift * 100.0
    );
}

#[test]
fn concentrated_area_scales_whirling_slash_melee_hit() {
    let Some(pool) = shared_pool() else {
        return;
    };
    let ir = shared_ir();
    let (class_id, _) = class_and_ascendancy_ids("Huntress", "None");
    let spec = build_spec(
        "Whirling Slash with Concentrated Area",
        80,
        "Huntress",
        "None",
        vec![],
        vec![make_rare_item(
            1,
            "Weapon 1",
            "Test Spear",
            "Grand Spear",
            0,
            &[],
            &[],
        )],
        vec![SkillGroupSpec {
            label: "Whirling Slash".into(),
            enabled: true,
            include_in_full_dps: true,
            main_active_skill: 1,
            gems: vec![
                make_gem(
                    "Whirling Slash",
                    "WhirlingSlashPlayer",
                    "Metadata/Items/Gems/SkillGemWhirlingSlash",
                    "WhirlingSlash",
                    17,
                    0,
                ),
                make_gem(
                    "Concentrated Area",
                    "SupportConcentratedAreaPlayer",
                    "Metadata/Items/Gems/SupportGemConcentratedEffect",
                    "ConcentratedAreaSupport",
                    1,
                    0,
                ),
            ],
        }],
        base_enemy_config(),
    );
    let oracle = pool
        .eval_xml(&generate_pob2_xml(&spec))
        .expect("PoB area damage");
    let mut input = CalcBuildInput::new(80, class_id);
    input.quest_rewards = QuestRewards::campaign();
    let mut spear = ParsedItem::new("Grand Spear");
    spear.item_type = "Spear".into();
    input.items.weapon1 = Some(spear);
    input.main_skill = ActiveSkillInput::new("WhirlingSlashPlayer", 17);
    input.main_skill.supports = vec![SupportGemInput::new("SupportConcentratedAreaPlayer", 1)];
    let native = CalcEngine::new().evaluate(ir, &input, &mut ScratchEval::new());
    check_parity(
        "Whirling Slash with Concentrated Area",
        &native,
        &oracle,
        &[],
    );
}

#[test]
fn incoming_physical_conversion_and_energy_shield_recovery_cap_match_live_pob2() {
    let Some(pool) = shared_pool() else {
        return;
    };
    let ir = shared_ir();
    let engine = CalcEngine::new();
    let mut scratch = ScratchEval::new();
    let (class_id, _) = class_and_ascendancy_ids("Ranger", "None");
    let chest = make_rare_item(
        1,
        "Body Armour",
        "Defence Fixture",
        "Ornate Ringmail",
        20,
        &[],
        &["+150 to maximum Energy Shield", "+45% to Fire Resistance"],
    );
    let mut parsed_chest = ParsedItem::new("Ornate Ringmail");
    parsed_chest.item_type = "Body Armour".to_string();
    parsed_chest.quality = 20;
    parsed_chest.local_mods = vec![mod_of(StatId::EnergyShield, ModType::Base, 150.0)];
    parsed_chest.global_mods = vec![mod_of(StatId::FireResist, ModType::Base, 45.0)];

    let start = ir
        .passive_graph
        .classes
        .iter()
        .find(|c| c.class_id == class_id)
        .expect("Ranger class")
        .start_node_id;
    for targets in [vec![31433], vec![31433, 49547]] {
        let mut nodes = Vec::new();
        for target in &targets {
            nodes.extend(
                ir.passive_graph
                    .shortest_path(start, *target)
                    .expect("connected"),
            );
        }
        nodes.retain(|node| *node != start);
        nodes.sort_unstable();
        nodes.dedup();
        let mut spec = build_spec(
            "Incoming damage fixture",
            95,
            "Ranger",
            "None",
            vec![],
            vec![chest.clone()],
            vec![],
            base_enemy_config(),
        );
        spec.passive_nodes = nodes.iter().copied().map(u64::from).collect();
        let oracle = pool
            .eval_xml(&generate_pob2_xml(&spec))
            .expect("PoB defence");

        let mut input = CalcBuildInput::new(95, class_id);
        input.quest_rewards = QuestRewards::campaign();
        input.items.body_armour = Some(parsed_chest.clone());
        input.shared_nodes = nodes;
        let native = engine.evaluate(ir, &input, &mut scratch);
        for (metric, expected, actual) in [
            ("energy shield", oracle.energy_shield, native.energy_shield),
            ("physical max hit", oracle.phys_max_hit, native.phys_max_hit),
            ("fire max hit", oracle.fire_max_hit, native.fire_max_hit),
            ("chaos max hit", oracle.chaos_max_hit, native.chaos_max_hit),
            ("EHP", oracle.total_ehp, native.total_ehp),
        ] {
            assert!(
                relative_error(expected, actual) <= MAX_REL_DRIFT,
                "{metric} with targets {targets:?}: oracle={expected}, native={actual}"
            );
        }
    }
}

#[test]
fn a_full_8pt_ascendancy_trees_match_live_pob2() {
    let Some(pool) = shared_pool() else {
        eprintln!("skipping: vendor/PathOfBuilding-PoE2 is not present");
        return;
    };
    let ir = shared_ir();
    let engine = CalcEngine::new();
    let mut scratch = ScratchEval::new();

    // 1. Pathfinder (Ranger)
    let (pf_class, pf_asc, pf_nodes) = pick_8_point_ascendancy(ir, "Ranger", "Pathfinder", &[]);
    // 2. Deadeye (Ranger)
    let (de_class, de_asc, de_nodes) =
        pick_8_point_ascendancy(ir, "Ranger", "Deadeye", &["Gathering Winds"]);
    // 3. Invoker (Monk) with Lead me through Grace + Protect me from Harm / Sunder my Enemies
    let (inv_class, inv_asc, inv_nodes) = pick_8_point_ascendancy(
        ir,
        "Monk",
        "Invoker",
        &["Lead me through Grace...", "...and Protect me from Harm"],
    );
    // 4. Amazon (Huntress) with Critical Strike + Penetrate + Stalking Panther
    let (amz_class, amz_asc, amz_nodes) = pick_8_point_ascendancy(
        ir,
        "Huntress",
        "Amazon",
        &["Critical Strike", "Penetrate", "Stalking Panther"],
    );

    // Evaluate Pathfinder & Deadeye with a Militant Bow + Lightning Arrow.
    for (label, class_name, asc_name, class_id, asc_id, asc_nodes) in [
        (
            "Ascendancy:Pathfinder",
            "Ranger",
            "Pathfinder",
            pf_class,
            pf_asc,
            pf_nodes,
        ),
        (
            "Ascendancy:Deadeye",
            "Ranger",
            "Deadeye",
            de_class,
            de_asc,
            de_nodes,
        ),
    ] {
        let bow_item = make_rare_item(
            1,
            "Weapon 1",
            "Gale Bow",
            "Militant Bow",
            20,
            &[],
            &[
                "Adds 40 to 80 Physical Damage",
                "100% increased Physical Damage",
                "15% increased Attack Speed",
            ],
        );
        let chest_item = make_rare_item(
            2,
            "Body Armour",
            "Gale Coat",
            "Lizardscale Coat",
            20,
            &[],
            &["+100 to maximum Life", "50% increased Evasion Rating"],
        );
        let spec = build_spec(
            label,
            95,
            class_name,
            asc_name,
            asc_nodes.clone(),
            vec![bow_item, chest_item],
            vec![SkillGroupSpec {
                label: "Lightning Arrow".to_string(),
                enabled: true,
                include_in_full_dps: true,
                main_active_skill: 1,
                gems: vec![make_gem(
                    "Lightning Arrow",
                    "LightningArrowPlayer",
                    "Metadata/Items/Gems/SkillGemLightningArrow",
                    "LightningArrow",
                    20,
                    0,
                )],
            }],
            base_enemy_config(),
        );
        let oracle = pool.eval_xml(&generate_pob2_xml(&spec)).expect(label);

        let mut bow = ParsedItem::new("Militant Bow");
        bow.item_type = "Bow".to_string();
        bow.quality = 20;
        bow.local_mods = vec![
            mod_of(StatId::PhysicalMin, ModType::Base, 40.0),
            mod_of(StatId::PhysicalMax, ModType::Base, 80.0),
            mod_of(StatId::PhysicalDamage, ModType::Inc, 100.0),
            mod_flags(StatId::Speed, ModType::Inc, 15.0, ModFlags::Attack),
        ];
        let mut chest = ParsedItem::new("Lizardscale Coat");
        chest.item_type = "Body Armour".to_string();
        chest.quality = 20;
        chest.local_mods = vec![mod_of(StatId::Evasion, ModType::Inc, 50.0)];
        chest.global_mods = vec![mod_of(StatId::Life, ModType::Base, 100.0)];

        let mut input = CalcBuildInput::new(95, class_id);
        input.ascendancy_id = asc_id;
        input.ascendancy_nodes = asc_nodes;
        input.quest_rewards = QuestRewards::campaign();
        input.items = EquipmentSet {
            weapon1: Some(bow),
            body_armour: Some(chest),
            ..Default::default()
        };
        input.main_skill = ActiveSkillInput::new("LightningArrowPlayer", 20);
        let native = engine.evaluate(ir, &input, &mut scratch);
        check_parity(label, &native, &oracle, &[]);
    }

    // Evaluate Invoker with hybrid ES/EV body armour (Lead me through Grace Spirit + Protect me from Harm).
    {
        let label = "Ascendancy:Invoker";
        let qstaff_item = make_rare_item(
            1,
            "Weapon 1",
            "Tempest Staff",
            "Gothic Quarterstaff",
            20,
            &[],
            &[
                "Adds 35 to 70 Physical Damage",
                "90% increased Physical Damage",
                "+2% to Critical Hit Chance",
            ],
        );
        let body_item = make_rare_item(
            2,
            "Body Armour",
            "Graceful Vest",
            "Waxed Jacket",
            20,
            &[],
            &[
                "+80 to Evasion Rating",
                "+50 to maximum Energy Shield",
                "100% increased Evasion and Energy Shield",
                "+30 to Spirit",
            ],
        );
        let spec = build_spec(
            label,
            95,
            "Monk",
            "Invoker",
            inv_nodes.clone(),
            vec![qstaff_item, body_item],
            vec![SkillGroupSpec {
                label: "Ice Strike".to_string(),
                enabled: true,
                include_in_full_dps: true,
                main_active_skill: 1,
                gems: vec![make_gem(
                    "Ice Strike",
                    "IceStrikePlayer",
                    "Metadata/Items/Gems/SkillGemIceStrike",
                    "IceStrike",
                    20,
                    0,
                )],
            }],
            base_enemy_config(),
        );
        let oracle = pool.eval_xml(&generate_pob2_xml(&spec)).expect(label);

        let mut qstaff = ParsedItem::new("Gothic Quarterstaff");
        qstaff.item_type = "Quarterstaff".to_string();
        qstaff.quality = 20;
        qstaff.local_mods = vec![
            mod_of(StatId::PhysicalMin, ModType::Base, 35.0),
            mod_of(StatId::PhysicalMax, ModType::Base, 70.0),
            mod_of(StatId::PhysicalDamage, ModType::Inc, 90.0),
            mod_of(StatId::CritChance, ModType::Base, 2.0),
        ];
        let mut body = ParsedItem::new("Waxed Jacket");
        body.item_type = "Body Armour".to_string();
        body.quality = 20;
        body.local_mods = vec![
            mod_of(StatId::Evasion, ModType::Base, 80.0),
            mod_of(StatId::EnergyShield, ModType::Base, 50.0),
            mod_of(StatId::EvasionAndEnergyShield, ModType::Inc, 100.0),
        ];
        body.global_mods = vec![mod_of(StatId::Spirit, ModType::Base, 30.0)];

        let mut input = CalcBuildInput::new(95, inv_class);
        input.ascendancy_id = inv_asc;
        input.ascendancy_nodes = inv_nodes;
        input.quest_rewards = QuestRewards::campaign();
        input.items = EquipmentSet {
            weapon1: Some(qstaff),
            body_armour: Some(body),
            ..Default::default()
        };
        input.main_skill = ActiveSkillInput::new("IceStrikePlayer", 20);
        let native = engine.evaluate(ir, &input, &mut scratch);
        check_parity(label, &native, &oracle, &[]);
    }

    // Evaluate Amazon with Penetrate + Critical Strike + Stalking Panther (weapon accuracy + slot EV scaling).
    {
        let label = "Ascendancy:Amazon";
        let spear_item = make_rare_item(
            1,
            "Weapon 1",
            "Falcon Spear",
            "Forked Spear",
            20,
            &[],
            &[
                "Adds 25 to 55 Physical Damage",
                "80% increased Physical Damage",
                "+450 to Accuracy Rating",
            ],
        );
        let gloves_item = make_rare_item(
            2,
            "Gloves",
            "Panther Grips",
            "Stalking Bracers",
            20,
            &[],
            &[
                "+120 to Evasion Rating",
                "+300 to Accuracy Rating",
                "+40 to Dexterity",
            ],
        );
        let chest_item = make_rare_item(
            3,
            "Body Armour",
            "Panther Coat",
            "Lizardscale Coat",
            20,
            &[],
            &["+120 to Evasion Rating", "+80 to maximum Life"],
        );
        let spec = build_spec(
            label,
            95,
            "Huntress",
            "Amazon",
            amz_nodes.clone(),
            vec![spear_item, gloves_item, chest_item],
            vec![SkillGroupSpec {
                label: "Lightning Spear".to_string(),
                enabled: true,
                include_in_full_dps: true,
                main_active_skill: 1,
                gems: vec![make_gem(
                    "Lightning Spear",
                    "LightningSpearPlayer",
                    "Metadata/Items/Gems/SkillGemLightningSpear",
                    "LightningSpear",
                    20,
                    0,
                )],
            }],
            base_enemy_config(),
        );
        let oracle = pool.eval_xml(&generate_pob2_xml(&spec)).expect(label);

        let mut spear = ParsedItem::new("Forked Spear");
        spear.item_type = "Spear".to_string();
        spear.quality = 20;
        spear.local_mods = vec![
            mod_of(StatId::PhysicalMin, ModType::Base, 25.0),
            mod_of(StatId::PhysicalMax, ModType::Base, 55.0),
            mod_of(StatId::PhysicalDamage, ModType::Inc, 80.0),
        ];
        spear.global_mods = vec![mod_of(StatId::Accuracy, ModType::Base, 450.0)];
        let mut gloves = ParsedItem::new("Stalking Bracers");
        gloves.item_type = "Gloves".to_string();
        gloves.quality = 20;
        gloves.local_mods = vec![mod_of(StatId::Evasion, ModType::Base, 120.0)];
        gloves.global_mods = vec![
            mod_of(StatId::Accuracy, ModType::Base, 300.0),
            mod_of(StatId::Dex, ModType::Base, 40.0),
        ];
        let mut chest = ParsedItem::new("Lizardscale Coat");
        chest.item_type = "Body Armour".to_string();
        chest.quality = 20;
        chest.local_mods = vec![mod_of(StatId::Evasion, ModType::Base, 120.0)];
        chest.global_mods = vec![mod_of(StatId::Life, ModType::Base, 80.0)];

        let mut input = CalcBuildInput::new(95, amz_class);
        input.ascendancy_id = amz_asc;
        input.ascendancy_nodes = amz_nodes;
        input.quest_rewards = QuestRewards::campaign();
        input.items = EquipmentSet {
            weapon1: Some(spear),
            gloves: Some(gloves),
            body_armour: Some(chest),
            ..Default::default()
        };
        input.main_skill = ActiveSkillInput::new("LightningSpearPlayer", 20);
        let native = engine.evaluate(ir, &input, &mut scratch);
        check_parity(label, &native, &oracle, &[]);
    }
}

#[test]
fn b_infusion_supports_and_heft_rapid_attacks_match_live_pob2() {
    let Some(pool) = shared_pool() else {
        eprintln!("skipping: vendor/PathOfBuilding-PoE2 is not present");
        return;
    };
    let ir = shared_ir();
    let engine = CalcEngine::new();
    let mut scratch = ScratchEval::new();

    for (label, sup_name, sup_id, gem_id, var_id) in [
        (
            "Infusion:Cold+Heft+Rapid",
            "Cold Attunement",
            "SupportAddedColdDamagePlayer",
            "Metadata/Items/Gems/SupportGemColdInfusion",
            "AddedColdDamageSupport",
        ),
        (
            "Infusion:Lightning+Heft+Rapid",
            "Lightning Attunement",
            "SupportAddedLightningDamagePlayer",
            "Metadata/Items/Gems/SupportGemLightningInfusion",
            "AddedLightningDamageSupport",
        ),
        (
            "Infusion:Chaos+Heft+Rapid",
            "Chaos Attunement",
            "SupportAddedChaosDamagePlayer",
            "Metadata/Items/Gems/SupportGemChaosInfusion",
            "AddedChaosDamageSupport",
        ),
    ] {
        let bow_item = make_rare_item(
            1,
            "Weapon 1",
            "Attuned Bow",
            "Militant Bow",
            20,
            &[],
            &[
                "Adds 60 to 120 Physical Damage",
                "100% increased Physical Damage",
                "Adds 20 to 40 Fire Damage",
                "Adds 20 to 40 Cold Damage",
            ],
        );
        let (class_id, _) = class_and_ascendancy_ids("Ranger", "Pathfinder");
        let spec = build_spec(
            label,
            95,
            "Ranger",
            "Pathfinder",
            Vec::new(),
            vec![bow_item],
            vec![SkillGroupSpec {
                label: "Lightning Arrow".to_string(),
                enabled: true,
                include_in_full_dps: true,
                main_active_skill: 1,
                gems: vec![
                    make_gem(
                        "Lightning Arrow",
                        "LightningArrowPlayer",
                        "Metadata/Items/Gems/SkillGemLightningArrow",
                        "LightningArrow",
                        20,
                        0,
                    ),
                    make_gem(sup_name, sup_id, gem_id, var_id, 1, 0),
                    make_gem(
                        "Heft",
                        "SupportHeftPlayer",
                        "Metadata/Items/Gem/SupportGemHeft",
                        "HeftSupport",
                        1,
                        0,
                    ),
                    make_gem(
                        "Rapid Attacks II",
                        "SupportRapidAttacksPlayerTwo",
                        "Metadata/Items/Gems/SupportGemMartialTempoTwo",
                        "RapidAttacksSupportTwo",
                        1,
                        0,
                    ),
                ],
            }],
            base_enemy_config(),
        );
        let oracle = pool.eval_xml(&generate_pob2_xml(&spec)).expect(label);

        let mut bow = ParsedItem::new("Militant Bow");
        bow.item_type = "Bow".to_string();
        bow.quality = 20;
        bow.local_mods = vec![
            mod_of(StatId::PhysicalMin, ModType::Base, 60.0),
            mod_of(StatId::PhysicalMax, ModType::Base, 120.0),
            mod_of(StatId::PhysicalDamage, ModType::Inc, 100.0),
            mod_of(StatId::FireMin, ModType::Base, 20.0),
            mod_of(StatId::FireMax, ModType::Base, 40.0),
            mod_of(StatId::ColdMin, ModType::Base, 20.0),
            mod_of(StatId::ColdMax, ModType::Base, 40.0),
        ];

        let mut input = CalcBuildInput::new(95, class_id);
        input.quest_rewards = QuestRewards::campaign();
        input.items = EquipmentSet {
            weapon1: Some(bow),
            ..Default::default()
        };
        input.main_skill = ActiveSkillInput::new("LightningArrowPlayer", 20)
            .with_support(SupportGemInput::new(sup_id, 1))
            .with_support(SupportGemInput::new("SupportHeftPlayer", 1))
            .with_support(SupportGemInput::new("SupportRapidAttacksPlayerTwo", 1));
        let native = engine.evaluate(ir, &input, &mut scratch);
        check_parity(label, &native, &oracle, &[]);
    }
}

#[test]
fn c_earned_charges_charge_regulation_combat_frenzy_match_live_pob2() {
    let Some(pool) = shared_pool() else {
        eprintln!("skipping: vendor/PathOfBuilding-PoE2 is not present");
        return;
    };
    let ir = shared_ir();
    let engine = CalcEngine::new();
    let mut scratch = ScratchEval::new();
    let label = "Charges:ChargeRegulation+CombatFrenzy";

    let qstaff_item = make_rare_item(
        1,
        "Weapon 1",
        "Charged Quarterstaff",
        "Gothic Quarterstaff",
        20,
        &[],
        &[
            "Adds 40 to 80 Physical Damage",
            "80% increased Physical Damage",
        ],
    );
    let body_item = make_rare_item(
        2,
        "Body Armour",
        "Charged Garb",
        "Waxed Jacket",
        20,
        &[],
        &["+200 to Evasion Rating", "+100 to maximum Energy Shield"],
    );
    let mut cfg = base_enemy_config();
    cfg.push(ConfigInput::boolean("usePowerCharges", true));
    cfg.push(ConfigInput::boolean("useFrenzyCharges", true));
    cfg.push(ConfigInput::boolean("useEnduranceCharges", true));

    let spec = build_spec(
        label,
        95,
        "Monk",
        "Invoker",
        Vec::new(),
        vec![qstaff_item, body_item],
        vec![
            SkillGroupSpec {
                label: "Ice Strike".to_string(),
                enabled: true,
                include_in_full_dps: true,
                main_active_skill: 1,
                gems: vec![make_gem(
                    "Ice Strike",
                    "IceStrikePlayer",
                    "Metadata/Items/Gems/SkillGemIceStrike",
                    "IceStrike",
                    20,
                    0,
                )],
            },
            SkillGroupSpec {
                label: "Charge Regulation".to_string(),
                enabled: true,
                include_in_full_dps: false,
                main_active_skill: 1,
                gems: vec![make_gem(
                    "Charge Regulation",
                    "ChargeRegulationPlayer",
                    "Metadata/Items/Gem/SkillGemChargeInfusion",
                    "ChargeRegulation",
                    20,
                    20,
                )],
            },
            SkillGroupSpec {
                label: "Combat Frenzy".to_string(),
                enabled: true,
                include_in_full_dps: false,
                main_active_skill: 1,
                gems: vec![make_gem(
                    "Combat Frenzy",
                    "CombatFrenzyPlayer",
                    "Metadata/Items/Gem/SkillGemCombatFrenzy",
                    "CombatFrenzy",
                    20,
                    0,
                )],
            },
        ],
        cfg,
    );
    let oracle = pool.eval_xml(&generate_pob2_xml(&spec)).expect(label);

    let (class_id, _) = class_and_ascendancy_ids("Monk", "Invoker");
    let mut qstaff = ParsedItem::new("Gothic Quarterstaff");
    qstaff.item_type = "Quarterstaff".to_string();
    qstaff.quality = 20;
    qstaff.local_mods = vec![
        mod_of(StatId::PhysicalMin, ModType::Base, 40.0),
        mod_of(StatId::PhysicalMax, ModType::Base, 80.0),
        mod_of(StatId::PhysicalDamage, ModType::Inc, 80.0),
    ];
    let mut body = ParsedItem::new("Waxed Jacket");
    body.item_type = "Body Armour".to_string();
    body.quality = 20;
    body.local_mods = vec![
        mod_of(StatId::Evasion, ModType::Base, 200.0),
        mod_of(StatId::EnergyShield, ModType::Base, 100.0),
    ];

    let mut input = CalcBuildInput::new(95, class_id);
    input.quest_rewards = QuestRewards::campaign();
    input.items = EquipmentSet {
        weapon1: Some(qstaff),
        body_armour: Some(body),
        ..Default::default()
    };
    input.earned_conditions.use_power_charges = true;
    input.earned_conditions.use_frenzy_charges = true;
    input.earned_conditions.use_endurance_charges = true;
    input.main_skill = ActiveSkillInput::new("IceStrikePlayer", 20);
    let mut charge_reg = ActiveSkillInput::new("ChargeRegulationPlayer", 20);
    charge_reg.quality = 20;
    input.auxiliary_skills = vec![charge_reg, ActiveSkillInput::new("CombatFrenzyPlayer", 20)];

    let native = engine.evaluate(ir, &input, &mut scratch);
    check_parity(label, &native, &oracle, &[]);
}

#[test]
fn d_spirit_buffs_heralds_curses_and_marks_match_live_pob2() {
    let Some(pool) = shared_pool() else {
        eprintln!("skipping: vendor/PathOfBuilding-PoE2 is not present");
        return;
    };
    let ir = shared_ir();
    let engine = CalcEngine::new();
    let mut scratch = ScratchEval::new();

    // Case 1: Wind Dancer (3 stacks) + Herald of Ice + Herald of Thunder + Vulnerability + Sniper's Mark
    {
        let label = "Aux:WindDancer+Heralds+Vuln+SnipersMark";
        let bow_item = make_rare_item(
            1,
            "Weapon 1",
            "Storm Bow",
            "Militant Bow",
            20,
            &[],
            &[
                "Adds 70 to 130 Physical Damage",
                "120% increased Physical Damage",
            ],
        );
        let body_item = make_rare_item(
            2,
            "Body Armour",
            "Wind Garb",
            "Lizardscale Coat",
            20,
            &[],
            &["+300 to Evasion Rating", "+30 to Spirit"],
        );
        let mut cfg = base_enemy_config();
        cfg.push(ConfigInput::number("windDancerStacks", 3.0));

        let spec = build_spec(
            label,
            95,
            "Ranger",
            "Deadeye",
            Vec::new(),
            vec![bow_item, body_item],
            vec![
                SkillGroupSpec {
                    label: "Lightning Arrow".to_string(),
                    enabled: true,
                    include_in_full_dps: true,
                    main_active_skill: 1,
                    gems: vec![make_gem(
                        "Lightning Arrow",
                        "LightningArrowPlayer",
                        "Metadata/Items/Gems/SkillGemLightningArrow",
                        "LightningArrow",
                        20,
                        0,
                    )],
                },
                SkillGroupSpec {
                    label: "Wind Dancer".to_string(),
                    enabled: true,
                    include_in_full_dps: false,
                    main_active_skill: 1,
                    gems: vec![make_gem(
                        "Wind Dancer",
                        "WindDancerPlayer",
                        "Metadata/Items/Gem/SkillGemWindDancer",
                        "WindDancer",
                        20,
                        0,
                    )],
                },
                SkillGroupSpec {
                    label: "Herald of Ice".to_string(),
                    enabled: true,
                    include_in_full_dps: false,
                    main_active_skill: 1,
                    gems: vec![make_gem(
                        "Herald of Ice",
                        "HeraldOfIcePlayer",
                        "Metadata/Items/Gems/SkillGemHeraldOfIce",
                        "HeraldOfIce",
                        20,
                        0,
                    )],
                },
                SkillGroupSpec {
                    label: "Herald of Thunder".to_string(),
                    enabled: true,
                    include_in_full_dps: false,
                    main_active_skill: 1,
                    gems: vec![make_gem(
                        "Herald of Thunder",
                        "HeraldOfThunderPlayer",
                        "Metadata/Items/Gems/SkillGemHeraldOfThunder",
                        "HeraldOfThunder",
                        20,
                        0,
                    )],
                },
                SkillGroupSpec {
                    label: "Vulnerability".to_string(),
                    enabled: true,
                    include_in_full_dps: false,
                    main_active_skill: 1,
                    gems: vec![make_gem(
                        "Vulnerability",
                        "VulnerabilityPlayer",
                        "Metadata/Items/Gems/SkillGemVulnerability",
                        "Vulnerability",
                        20,
                        20,
                    )],
                },
                SkillGroupSpec {
                    label: "Sniper's Mark".to_string(),
                    enabled: true,
                    include_in_full_dps: false,
                    main_active_skill: 1,
                    gems: vec![make_gem(
                        "Sniper's Mark",
                        "SnipersMarkPlayer",
                        "Metadata/Items/Gems/SkillGemSnipersMark",
                        "SnipersMark",
                        20,
                        20,
                    )],
                },
            ],
            cfg,
        );
        let oracle = pool.eval_xml(&generate_pob2_xml(&spec)).expect(label);

        let (class_id, _) = class_and_ascendancy_ids("Ranger", "Deadeye");
        let mut bow = ParsedItem::new("Militant Bow");
        bow.item_type = "Bow".to_string();
        bow.quality = 20;
        bow.local_mods = vec![
            mod_of(StatId::PhysicalMin, ModType::Base, 70.0),
            mod_of(StatId::PhysicalMax, ModType::Base, 130.0),
            mod_of(StatId::PhysicalDamage, ModType::Inc, 120.0),
        ];
        let mut body = ParsedItem::new("Lizardscale Coat");
        body.item_type = "Body Armour".to_string();
        body.quality = 20;
        body.local_mods = vec![mod_of(StatId::Evasion, ModType::Base, 300.0)];
        body.global_mods = vec![mod_of(StatId::Spirit, ModType::Base, 30.0)];

        let mut input = CalcBuildInput::new(95, class_id);
        input.quest_rewards = QuestRewards::campaign();
        input.items = EquipmentSet {
            weapon1: Some(bow),
            body_armour: Some(body),
            ..Default::default()
        };
        input.earned_conditions.wind_dancer_stacks = Some(3);
        input.main_skill = ActiveSkillInput::new("LightningArrowPlayer", 20);
        let mut vuln = ActiveSkillInput::new("VulnerabilityPlayer", 20);
        vuln.quality = 20;
        let mut mark = ActiveSkillInput::new("SnipersMarkPlayer", 20);
        mark.quality = 20;
        input.auxiliary_skills = vec![
            ActiveSkillInput::new("WindDancerPlayer", 20),
            ActiveSkillInput::new("HeraldOfIcePlayer", 20),
            ActiveSkillInput::new("HeraldOfThunderPlayer", 20),
            vuln,
            mark,
        ];
        let native = engine.evaluate(ir, &input, &mut scratch);
        check_parity(label, &native, &oracle, &[]);
    }

    // Case 2: Despair on Chaos Attunement + Poison hit build against Pinnacle Boss
    {
        let label = "Aux:Despair+ChaosAttunement";
        let bow_item = make_rare_item(
            1,
            "Weapon 1",
            "Venom Bow",
            "Militant Bow",
            20,
            &[],
            &[
                "Adds 60 to 120 Physical Damage",
                "100% increased Physical Damage",
                "20% chance to Poison on Hit",
            ],
        );
        let spec = build_spec(
            label,
            95,
            "Ranger",
            "Pathfinder",
            Vec::new(),
            vec![bow_item],
            vec![
                SkillGroupSpec {
                    label: "Lightning Arrow".to_string(),
                    enabled: true,
                    include_in_full_dps: true,
                    main_active_skill: 1,
                    gems: vec![
                        make_gem(
                            "Lightning Arrow",
                            "LightningArrowPlayer",
                            "Metadata/Items/Gems/SkillGemLightningArrow",
                            "LightningArrow",
                            20,
                            0,
                        ),
                        make_gem(
                            "Chaos Attunement",
                            "SupportAddedChaosDamagePlayer",
                            "Metadata/Items/Gems/SupportGemChaosInfusion",
                            "AddedChaosDamageSupport",
                            1,
                            0,
                        ),
                    ],
                },
                SkillGroupSpec {
                    label: "Despair".to_string(),
                    enabled: true,
                    include_in_full_dps: false,
                    main_active_skill: 1,
                    gems: vec![make_gem(
                        "Despair",
                        "DespairPlayer",
                        "Metadata/Items/Gems/SkillGemDespair",
                        "Despair",
                        20,
                        20,
                    )],
                },
            ],
            base_enemy_config(),
        );
        let oracle = pool.eval_xml(&generate_pob2_xml(&spec)).expect(label);

        let (class_id, _) = class_and_ascendancy_ids("Ranger", "Pathfinder");
        let mut bow = ParsedItem::new("Militant Bow");
        bow.item_type = "Bow".to_string();
        bow.quality = 20;
        bow.local_mods = vec![
            mod_of(StatId::PhysicalMin, ModType::Base, 60.0),
            mod_of(StatId::PhysicalMax, ModType::Base, 120.0),
            mod_of(StatId::PhysicalDamage, ModType::Inc, 100.0),
        ];
        bow.global_mods = vec![mod_of(StatId::PoisonChance, ModType::Base, 20.0)];

        let mut input = CalcBuildInput::new(95, class_id);
        input.quest_rewards = QuestRewards::campaign();
        input.items = EquipmentSet {
            weapon1: Some(bow),
            ..Default::default()
        };
        input.main_skill = ActiveSkillInput::new("LightningArrowPlayer", 20)
            .with_support(SupportGemInput::new("SupportAddedChaosDamagePlayer", 1));
        let mut despair = ActiveSkillInput::new("DespairPlayer", 20);
        despair.quality = 20;
        input.auxiliary_skills = vec![despair];

        let native = engine.evaluate(ir, &input, &mut scratch);
        check_parity(
            label,
            &native,
            &oracle,
            &[("poison_dps", oracle.poison_dps, native.poison_dps)],
        );
    }
}

#[test]
fn e_gem_quality_plus_levels_local_crit_and_iron_runes_match_live_pob2() {
    let Some(pool) = shared_pool() else {
        eprintln!("skipping: vendor/PathOfBuilding-PoE2 is not present");
        return;
    };
    let ir = shared_ir();
    let engine = CalcEngine::new();
    let mut scratch = ScratchEval::new();

    // Case 1: +4 Projectile Skills on Bow, 20% Quality Lightning Arrow, local +3% Base Crit, 2x Iron Rune
    {
        let label = "Gear:+4Proj+20Q+BaseCrit+2xIronRune";
        let bow_item = make_rare_item(
            1,
            "Weapon 1",
            "Death Bow",
            "Militant Bow",
            20,
            &["Iron Rune", "Iron Rune"],
            &[
                "Adds 45 to 90 Physical Damage",
                "120% increased Physical Damage",
                "+3% to Critical Hit Chance",
                "+4 to Level of all Projectile Skills",
            ],
        );
        let spec = build_spec(
            label,
            95,
            "Ranger",
            "Deadeye",
            Vec::new(),
            vec![bow_item],
            vec![SkillGroupSpec {
                label: "Lightning Arrow".to_string(),
                enabled: true,
                include_in_full_dps: true,
                main_active_skill: 1,
                gems: vec![make_gem(
                    "Lightning Arrow",
                    "LightningArrowPlayer",
                    "Metadata/Items/Gems/SkillGemLightningArrow",
                    "LightningArrow",
                    20,
                    20,
                )],
            }],
            base_enemy_config(),
        );
        let oracle = pool.eval_xml(&generate_pob2_xml(&spec)).expect(label);

        let (class_id, _) = class_and_ascendancy_ids("Ranger", "Deadeye");
        let mut bow = ParsedItem::new("Militant Bow");
        bow.item_type = "Bow".to_string();
        bow.quality = 20;
        bow.runes = vec![RuneSocket::new("Iron Rune"), RuneSocket::new("Iron Rune")];
        bow.local_mods = vec![
            mod_of(StatId::PhysicalMin, ModType::Base, 45.0),
            mod_of(StatId::PhysicalMax, ModType::Base, 90.0),
            mod_of(StatId::PhysicalDamage, ModType::Inc, 120.0),
            mod_of(StatId::CritChance, ModType::Base, 3.0),
        ];
        bow.global_mods = vec![gem_level_bonus_mod(ir, "projectile", 4.0)];

        let mut input = CalcBuildInput::new(95, class_id);
        input.quest_rewards = QuestRewards::campaign();
        input.items = EquipmentSet {
            weapon1: Some(bow),
            ..Default::default()
        };
        let mut skill = ActiveSkillInput::new("LightningArrowPlayer", 20);
        skill.quality = 20;
        input.main_skill = skill;

        let native = engine.evaluate(ir, &input, &mut scratch);
        check_parity(label, &native, &oracle, &[]);
    }

    // Case 2: +5 Melee Skills on Quarterstaff, 20% Quality Ice Strike, local +3% Base Crit, 2x Iron Rune
    {
        let label = "Gear:+5Melee+20Q+BaseCrit+2xIronRune";
        let staff_item = make_rare_item(
            1,
            "Weapon 1",
            "Master Staff",
            "Gothic Quarterstaff",
            20,
            &["Iron Rune", "Iron Rune"],
            &[
                "Adds 55 to 110 Physical Damage",
                "140% increased Physical Damage",
                "+3% to Critical Hit Chance",
                "+5 to Level of all Melee Skills",
            ],
        );
        let spec = build_spec(
            label,
            95,
            "Monk",
            "Invoker",
            Vec::new(),
            vec![staff_item],
            vec![SkillGroupSpec {
                label: "Ice Strike".to_string(),
                enabled: true,
                include_in_full_dps: true,
                main_active_skill: 1,
                gems: vec![make_gem(
                    "Ice Strike",
                    "IceStrikePlayer",
                    "Metadata/Items/Gems/SkillGemIceStrike",
                    "IceStrike",
                    20,
                    20,
                )],
            }],
            base_enemy_config(),
        );
        let oracle = pool.eval_xml(&generate_pob2_xml(&spec)).expect(label);

        let (class_id, _) = class_and_ascendancy_ids("Monk", "Invoker");
        let mut staff = ParsedItem::new("Gothic Quarterstaff");
        staff.item_type = "Quarterstaff".to_string();
        staff.quality = 20;
        staff.runes = vec![RuneSocket::new("Iron Rune"), RuneSocket::new("Iron Rune")];
        staff.local_mods = vec![
            mod_of(StatId::PhysicalMin, ModType::Base, 55.0),
            mod_of(StatId::PhysicalMax, ModType::Base, 110.0),
            mod_of(StatId::PhysicalDamage, ModType::Inc, 140.0),
            mod_of(StatId::CritChance, ModType::Base, 3.0),
        ];
        staff.global_mods = vec![gem_level_bonus_mod(ir, "melee", 5.0)];

        let mut input = CalcBuildInput::new(95, class_id);
        input.quest_rewards = QuestRewards::campaign();
        input.items = EquipmentSet {
            weapon1: Some(staff),
            ..Default::default()
        };
        let mut skill = ActiveSkillInput::new("IceStrikePlayer", 20);
        skill.quality = 20;
        input.main_skill = skill;

        let native = engine.evaluate(ir, &input, &mut scratch);
        check_parity(label, &native, &oracle, &[]);
    }
}
