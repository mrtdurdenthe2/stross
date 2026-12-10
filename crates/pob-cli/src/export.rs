//! Verbatim zero-drift export from `pob_opt::CandidateBuild` to PoB2 XML and share codes.
//!
//! Converts an optimized [`CandidateBuild`] into a paired `(BuildSpec, CalcBuildInput)`
//! preserving class, ascendancy, active skill, support gems, full passive tree,
//! weapon/armour/jewellery bases, and legal affixes verbatim (`<= 3P / <= 3S`,
//! zero unearned config buffs) for `< 0.01%` relative drift against live Headless PoB2.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result};
use pob_calc::input::{ActiveSkillInput, CalcBuildInput, QuestRewards, SupportGemInput};
use pob_calc::mod_db::ScratchEval;
use pob_calc::pipeline::CalcEngine;
use pob_calc::weapon::{
    CatalystKind, CatalystQuality, EquipmentSet, ItemSlot, ParsedItem, RuneSocket,
};
use pob_calc::{CompiledMod, KeywordFlags, ModFlags, ModType, StatId, Tag};
use pob_ir::graph::{HighwayAttributePool, PassiveNodeType};
use pob_ir::schema::{BaseItemIr, GameIr, ModTemplateIr, SkillIr};
use pob_opt::{CandidateBuild, ProgressionStage};
use pob_oracle::{
    BuildSpec, ConfigInput, ItemSpec, SkillGemSpec, SkillGroupSpec, encode_share_code,
    generate_pob2_xml,
};
use serde::{Deserialize, Serialize};

const MAX_WIND_DANCER_STACKS: u32 = 3;

/// Charge and Wind Dancer producer capabilities detected from an exported build.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct EarnedProducerCapabilities {
    pub power: bool,
    pub frenzy: bool,
    pub endurance: bool,
    pub wind_dancer: bool,
}

/// Exported PoB2 build containing both PoB2 XML/share code and paired `CalcBuildInput`.
#[derive(Debug, Clone)]
pub struct ExportedBuild {
    pub build_id: String,
    pub stage: ProgressionStage,
    pub spec: BuildSpec,
    pub calc_input: CalcBuildInput,
    pub xml: String,
    pub share_code: String,
}

/// Serializable metadata emitted by `pob-cli export-pob`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportMetadata {
    pub build_id: String,
    pub stage: ProgressionStage,
    pub level: u32,
    pub class_name: String,
    pub ascendancy_name: String,
    pub ascendancy_node_count: usize,
    pub ascendancy_points: usize,
    pub main_skill_id: String,
    pub main_skill_name: String,
    pub supports: Vec<String>,
    pub auxiliary_skills: Vec<String>,
    pub passive_count: usize,
    pub notable_count: usize,
    pub item_count: usize,
    pub full_dps: f64,
    pub is_legal: bool,
    pub share_code: String,
    pub xml_bytes: usize,
}

impl ExportedBuild {
    /// Build concise JSON metadata summary for CLI output.
    #[must_use]
    pub fn metadata(&self, ir: &GameIr) -> ExportMetadata {
        let calc = CalcEngine::new().evaluate(ir, &self.calc_input, &mut ScratchEval::new());
        let supports = self
            .calc_input
            .main_skill
            .supports
            .iter()
            .map(|s| s.skill_id.clone())
            .collect();
        let auxiliary_skills = self
            .spec
            .skill_groups
            .iter()
            .skip(1)
            .filter_map(|g| {
                g.gems
                    .first()
                    .map(|gem| gem.name_spec.clone())
                    .or_else(|| (!g.label.is_empty()).then(|| g.label.clone()))
            })
            .collect();
        let main_skill_name = self
            .spec
            .skill_groups
            .first()
            .and_then(|g| g.gems.first())
            .map_or_else(
                || self.calc_input.main_skill.skill_id.clone(),
                |gem| gem.name_spec.clone(),
            );
        let ascendancy_start = ir
            .passive_graph
            .ascendancy_info(self.spec.class_id, self.spec.ascend_class_id)
            .map(|ascendancy| u64::from(ascendancy.start_node_id));
        let ascendancy_points = self
            .spec
            .ascendancy_nodes
            .iter()
            .filter(|&&id| Some(id) != ascendancy_start)
            .count();
        let notable_count = self
            .calc_input
            .shared_nodes
            .iter()
            .chain(if self.calc_input.effective_weapon_set() == 2 {
                &self.calc_input.weapon_set2_nodes
            } else {
                &self.calc_input.weapon_set1_nodes
            })
            .filter(|&&id| {
                ir.passive_graph
                    .node(id)
                    .is_some_and(|node| node.node_type == PassiveNodeType::Notable)
            })
            .count();
        ExportMetadata {
            build_id: self.build_id.clone(),
            stage: self.stage,
            level: self.spec.level,
            class_name: self.spec.class_name.clone(),
            ascendancy_name: self.spec.ascendancy_name.clone(),
            ascendancy_node_count: self.spec.ascendancy_nodes.len(),
            ascendancy_points,
            main_skill_id: self.calc_input.main_skill.skill_id.clone(),
            main_skill_name,
            supports,
            auxiliary_skills,
            passive_count: self.spec.passive_nodes.len(),
            notable_count,
            item_count: self.spec.items.len(),
            full_dps: calc.full_dps,
            is_legal: calc.legality.is_legal(),
            share_code: self.share_code.clone(),
            xml_bytes: self.xml.len(),
        }
    }
}

/// Convert a [`CandidateBuild`] into a legal, verbatim PoB2 [`ExportedBuild`].
pub fn export_candidate_to_pob(
    ir: &GameIr,
    candidate: &CandidateBuild,
    label_override: Option<&str>,
) -> Result<ExportedBuild> {
    let level = candidate.level.clamp(1, 100);
    let class = ir
        .passive_graph
        .classes
        .iter()
        .find(|c| c.class_id == candidate.class_id)
        .with_context(|| {
            format!(
                "candidate {} references unknown class_id {}",
                candidate.id, candidate.class_id
            )
        })?;

    let (ascendancy_name, ascend_class_id) = if candidate.ascendancy_id == 0 {
        ("None".to_string(), 0_u32)
    } else {
        let asc = class
            .ascendancies
            .iter()
            .find(|a| u32::from(a.ascend_id) == candidate.ascendancy_id)
            .with_context(|| {
                format!(
                    "candidate {} references unknown ascendancy_id {} for class {}",
                    candidate.id, candidate.ascendancy_id, class.name
                )
            })?;
        (asc.name.clone(), u32::from(asc.ascend_id))
    };

    // 1. Preserve active skill, supports, gem quality, and auxiliary skills verbatim.
    let main_skill_ir = find_skill_ir(ir, &candidate.main_skill_id).with_context(|| {
        format!(
            "candidate {} main_skill_id `{}` not found in IR",
            candidate.id, candidate.main_skill_id
        )
    })?;
    let skill_id = main_skill_ir.id.clone();
    let gem_level = clamp_gem_level(ir, &skill_id, candidate.calc_input.main_skill.level, level);
    let main_quality = candidate.calc_input.main_skill.quality.min(20);

    let raw_supports: Vec<(String, u16, u8)> =
        if !candidate.calc_input.main_skill.supports.is_empty() {
            candidate
                .calc_input
                .main_skill
                .supports
                .iter()
                .map(|s| (s.skill_id.clone(), s.level, s.quality.min(20)))
                .collect()
        } else {
            candidate
                .support_names
                .iter()
                .map(|name| (name.clone(), gem_level, 0))
                .collect()
        };
    let supports = resolve_support_gems(ir, &raw_supports, level);

    let is_unarmed_only = !main_skill_ir.weapon_types.is_empty()
        && main_skill_ir.weapon_types.iter().all(|w| w == "None");
    let weapon_kind = if is_unarmed_only {
        "None"
    } else {
        candidate
            .calc_input
            .items
            .weapon1
            .as_ref()
            .map(|w| w.item_type.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("Quarterstaff")
    };

    // 2. Preserve the entire passive tree, ascendancy tree, and highway attribute overrides verbatim.
    let active_weapon_set = candidate.calc_input.effective_weapon_set();
    let (
        exported_shared,
        exported_ws1,
        exported_ws2,
        exported_ascendancy,
        attribute_pool,
        str_nodes,
        dex_nodes,
        int_nodes,
    ) = export_passive_tree(ir, candidate, active_weapon_set);

    let anoint_names: Vec<String> = candidate
        .disconnected
        .anoints
        .iter()
        .filter_map(|&nid| {
            ir.passive_graph
                .node(nid)
                .filter(|n| n.node_type == PassiveNodeType::Notable)
                .map(|n| n.name.clone())
        })
        .collect();

    // 3. Export equipment as legal PoE 2 items (`<= 3P / <= 3S`) with exact paired `ParsedItem`s,
    //    then ensure exported attributes satisfy every item requirement.
    let (item_specs, parsed_equipment) = export_and_legalize_equipment(
        ir,
        candidate,
        weapon_kind,
        level,
        class.class_id,
        ascend_class_id,
        &exported_shared,
        &exported_ws1,
        &exported_ws2,
        &exported_ascendancy,
        &attribute_pool,
        active_weapon_set,
        &anoint_names,
    );

    // 4. Build paired `CalcBuildInput` and `BuildSpec`.
    let mut calc_input = CalcBuildInput::new(level, class.class_id);
    calc_input.ascendancy_id = ascend_class_id;
    calc_input.shared_nodes = exported_shared.clone();
    calc_input.weapon_set1_nodes = exported_ws1.clone();
    calc_input.weapon_set2_nodes = exported_ws2.clone();
    calc_input.ascendancy_nodes = exported_ascendancy.clone();
    calc_input.attribute_pool = attribute_pool;
    calc_input.disconnected_allocations = candidate.disconnected.clone();
    calc_input.active_weapon_set = active_weapon_set;
    calc_input.quest_rewards = QuestRewards::campaign();
    calc_input.enemy_config = candidate.calc_input.enemy_config;
    calc_input.items = parsed_equipment;
    calc_input.jewels = candidate.calc_input.jewels.clone();
    calc_input.flasks = candidate
        .calc_input
        .flasks
        .iter()
        .filter(|f| f.active)
        .cloned()
        .collect();
    calc_input.charms = candidate
        .calc_input
        .charms
        .iter()
        .filter(|c| c.active)
        .cloned()
        .collect();

    let mut active_skill = ActiveSkillInput::new(&skill_id, gem_level);
    active_skill.quality = main_quality;
    active_skill.stat_set_idx = candidate.calc_input.main_skill.stat_set_idx;
    active_skill.dual_wield_mode = candidate.calc_input.main_skill.dual_wield_mode;
    active_skill.source = candidate.calc_input.main_skill.source;
    for (sup_id, sup_lvl, sup_qual) in &supports {
        let mut sup = SupportGemInput::new(sup_id, *sup_lvl);
        sup.quality = *sup_qual;
        active_skill.supports.push(sup);
    }
    calc_input.main_skill = active_skill;

    // Build all_nodes list for `<Spec nodes="...">` (shared + ws1 + ws2 + from_nothing, deduped).
    let mut all_nodes = Vec::new();
    let mut seen = HashSet::new();
    for &nid in exported_shared
        .iter()
        .chain(&exported_ws1)
        .chain(&exported_ws2)
        .chain(&candidate.disconnected.from_nothing)
    {
        if seen.insert(nid) {
            all_nodes.push(u64::from(nid));
        }
    }

    let skill_display_name = main_skill_ir.name.clone();
    let main_skill_part = u32::try_from(candidate.calc_input.main_skill.stat_set_idx)
        .ok()
        .filter(|&idx| idx > 0)
        .map(|idx| idx + 1)
        .unwrap_or(0);
    let main_group = build_skill_group_spec(
        ir,
        main_skill_ir,
        &skill_id,
        gem_level,
        main_quality,
        main_skill_part,
        &supports,
        true,
    );
    let mut skill_groups = vec![main_group];

    let aux_fallback: Vec<ActiveSkillInput>;
    let aux_sources: &[ActiveSkillInput] = if !candidate.calc_input.auxiliary_skills.is_empty() {
        &candidate.calc_input.auxiliary_skills
    } else if !candidate.auxiliary_skill_names.is_empty() {
        let default_aux_lvl = candidate.stage.gem_level().min(level as u16);
        let default_aux_qual = if candidate.stage == ProgressionStage::Early {
            0
        } else {
            20
        };
        aux_fallback = candidate
            .auxiliary_skill_names
            .iter()
            .map(|name| {
                let mut a = ActiveSkillInput::new(name, default_aux_lvl);
                a.quality = default_aux_qual;
                a
            })
            .collect();
        &aux_fallback
    } else {
        &[]
    };

    for aux in aux_sources {
        let aux_ir = find_skill_ir(ir, &aux.skill_id).with_context(|| {
            format!(
                "candidate {} auxiliary skill `{}` not found in IR",
                candidate.id, aux.skill_id
            )
        })?;
        let aux_id = aux_ir.id.clone();
        let aux_lvl = clamp_gem_level(ir, &aux_id, aux.level.max(1), level);
        let aux_qual = aux.quality.min(20);
        let raw_aux_sups: Vec<(String, u16, u8)> = aux
            .supports
            .iter()
            .map(|s| (s.skill_id.clone(), s.level, s.quality.min(20)))
            .collect();
        let aux_sups = resolve_support_gems(ir, &raw_aux_sups, level);

        let mut aux_input = ActiveSkillInput::new(&aux_id, aux_lvl);
        aux_input.quality = aux_qual;
        aux_input.stat_set_idx = aux.stat_set_idx;
        aux_input.dual_wield_mode = aux.dual_wield_mode;
        aux_input.source = aux.source;
        for (sup_id, sup_lvl, sup_qual) in &aux_sups {
            let mut sup = SupportGemInput::new(sup_id, *sup_lvl);
            sup.quality = *sup_qual;
            aux_input.supports.push(sup);
        }
        calc_input.auxiliary_skills.push(aux_input);

        let aux_skill_part = u32::try_from(aux.stat_set_idx)
            .ok()
            .filter(|&idx| idx > 0)
            .map(|idx| idx + 1)
            .unwrap_or(0);
        skill_groups.push(build_skill_group_spec(
            ir,
            aux_ir,
            &aux_id,
            aux_lvl,
            aux_qual,
            aux_skill_part,
            &aux_sups,
            false,
        ));
    }

    let build_name = label_override
        .map(str::to_string)
        .unwrap_or_else(|| format!("poe2-forge {}", candidate.id));
    let mut spec = BuildSpec {
        name: build_name,
        description: format!(
            "Lv {level} {ascendancy_name} {} ({:?}) {skill_display_name}",
            class.name, candidate.stage
        ),
        level,
        class_name: class.name.clone(),
        ascendancy_name,
        class_id: class.class_id,
        ascend_class_id,
        tree_version: ir.pob_version.clone(),
        target_version: "0_1".to_string(),
        main_socket_group: 1,
        use_second_weapon_set: active_weapon_set == 2,
        passive_nodes: all_nodes,
        weapon_set1_nodes: exported_ws1.into_iter().map(u64::from).collect(),
        weapon_set2_nodes: exported_ws2.into_iter().map(u64::from).collect(),
        ascendancy_nodes: exported_ascendancy.into_iter().map(u64::from).collect(),
        attribute_str_nodes: str_nodes.into_iter().map(u64::from).collect(),
        attribute_dex_nodes: dex_nodes.into_iter().map(u64::from).collect(),
        attribute_int_nodes: int_nodes.into_iter().map(u64::from).collect(),
        items: item_specs,
        jewel_sockets: Vec::new(),
        skill_groups,
        // Clean baseline enemy configuration; earned buffs emitted below only when produced.
        config: vec![
            ConfigInput::number("enemyLevel", 82.0),
            ConfigInput::string("enemyIsBoss", "Pinnacle"),
        ],
    };

    // Socketed jewels: render each jewel's global mods as a rare jewel item
    // and map it to its tree socket node in `<Sockets>`.
    if !candidate.calc_input.jewels.is_empty() {
        let allocated: std::collections::HashSet<u32> = spec
            .passive_nodes
            .iter()
            .chain(spec.ascendancy_nodes.iter())
            .filter_map(|&n| u32::try_from(n).ok())
            .collect();
        let first_jewel_id = spec.items.iter().map(|i| i.id).max().unwrap_or(0) + 1;
        for (offset, jewel) in candidate
            .calc_input
            .jewels
            .iter()
            .filter(|j| allocated.contains(&j.node_id))
            .enumerate()
        {
            let next_jewel_id = first_jewel_id + u32::try_from(offset).unwrap_or(u32::MAX);
            let mut tmp = ParsedItem::new(&jewel.base_name);
            tmp.global_mods = jewel.mods.clone();
            let lines =
                enforce_affix_limits(translate_item_mods(ir, Some(&tmp), ItemCategory::Jewellery));
            let mod_texts: Vec<String> = lines.iter().map(|l| l.text.clone()).collect();
            let raw = format_item_text(
                &jewel.name,
                &jewel.base_name,
                level,
                "",
                0,
                &[],
                &[],
                &mod_texts,
            );
            spec.items.push(ItemSpec {
                id: next_jewel_id,
                raw,
                slot: None,
            });
            spec.jewel_sockets.push(pob_oracle::JewelSocketSpec {
                item_id: next_jewel_id,
                node_id: u64::from(jewel.node_id),
            });
        }
    }

    // Flasks & charms: render equipped flask/charm items so the exported
    // build carries the same flask economy and charm mods the optimizer
    // evaluated (previously dropped from both the XML and the paired input).
    {
        let mut next_id = spec.items.iter().map(|i| i.id).max().unwrap_or(0) + 1;
        for flask in candidate.calc_input.flasks.iter().filter(|f| f.active) {
            let mut tmp = ParsedItem::new(&flask.name);
            tmp.global_mods = flask.mods.clone();
            let lines =
                enforce_affix_limits(translate_item_mods(ir, Some(&tmp), ItemCategory::Jewellery));
            let mut mod_texts: Vec<String> = lines.iter().map(|l| l.text.clone()).collect();
            if flask.charges_per_s > 0.0 {
                mod_texts.push(format!("Gains {} Charges per Second", flask.charges_per_s));
            }
            let raw = format_item_text(
                &flask.name,
                &flask.name,
                level,
                "Quality: 20\n",
                0,
                &[],
                &[],
                &mod_texts,
            );
            // PoB2 only equips a life flask in Flask 1 and a mana flask in
            // Flask 2; any other pairing is silently dropped on load.
            let slot = match flask.kind {
                pob_calc::input::FlaskKind::Life => 1,
                pob_calc::input::FlaskKind::Mana => 2,
            };
            spec.items.push(ItemSpec {
                id: next_id,
                raw,
                slot: Some(format!("Flask {slot}")),
            });
            next_id += 1;
        }
        for (idx, charm) in candidate
            .calc_input
            .charms
            .iter()
            .filter(|c| c.active)
            .enumerate()
        {
            let mut tmp = ParsedItem::new(&charm.name);
            tmp.global_mods = charm.mods.clone();
            let lines =
                enforce_affix_limits(translate_item_mods(ir, Some(&tmp), ItemCategory::Jewellery));
            let mod_texts: Vec<String> = lines.iter().map(|l| l.text.clone()).collect();
            let raw = format_item_text(
                &charm.name,
                &charm.name,
                level,
                "Quality: 20\n",
                0,
                &[],
                &[],
                &mod_texts,
            );
            spec.items.push(ItemSpec {
                id: next_id,
                raw,
                slot: Some(format!("Charm {}", idx + 1)),
            });
            next_id += 1;
        }
    }

    // Non-default engagement distance (e.g. 4.5m for bow builds) must be emitted
    // explicitly or PoB2 would evaluate distance-ramp mods at its 2m default.
    if (candidate.calc_input.enemy_config.enemy_distance - 20.0).abs() > f32::EPSILON {
        spec.config.push(ConfigInput::number(
            "enemyDistance",
            f64::from(candidate.calc_input.enemy_config.enemy_distance),
        ));
    }

    // 5. Emit earned `<Config>` inputs ONLY when BOTH requested in `earned_conditions`
    //    AND backed by an equipped producer skill/passive in the exported build.
    let producers = detect_earned_producers(ir, &spec);
    let earned = &candidate.calc_input.earned_conditions;
    if earned.use_power_charges && producers.power {
        spec.config
            .push(ConfigInput::boolean("usePowerCharges", true));
        calc_input.earned_conditions.use_power_charges = true;
        if let Some(ovr) = earned.power_charges_override {
            spec.config
                .push(ConfigInput::number("overridePowerCharges", f64::from(ovr)));
            calc_input.earned_conditions.power_charges_override = Some(ovr);
        }
    }
    if earned.use_frenzy_charges && producers.frenzy {
        spec.config
            .push(ConfigInput::boolean("useFrenzyCharges", true));
        calc_input.earned_conditions.use_frenzy_charges = true;
        if let Some(ovr) = earned.frenzy_charges_override {
            spec.config
                .push(ConfigInput::number("overrideFrenzyCharges", f64::from(ovr)));
            calc_input.earned_conditions.frenzy_charges_override = Some(ovr);
        }
    }
    if earned.use_endurance_charges && producers.endurance {
        spec.config
            .push(ConfigInput::boolean("useEnduranceCharges", true));
        calc_input.earned_conditions.use_endurance_charges = true;
        if let Some(ovr) = earned.endurance_charges_override {
            spec.config.push(ConfigInput::number(
                "overrideEnduranceCharges",
                f64::from(ovr),
            ));
            calc_input.earned_conditions.endurance_charges_override = Some(ovr);
        }
    }
    if let Some(stacks) = earned.wind_dancer_stacks
        && producers.wind_dancer
    {
        let clamped = stacks.min(MAX_WIND_DANCER_STACKS);
        spec.config
            .push(ConfigInput::number("windDancerStacks", f64::from(clamped)));
        calc_input.earned_conditions.wind_dancer_stacks = Some(clamped);
    }

    let xml = generate_pob2_xml(&spec);
    let share_code = encode_share_code(&xml)?;

    Ok(ExportedBuild {
        build_id: candidate.id.clone(),
        stage: candidate.stage,
        spec,
        calc_input,
        xml,
        share_code,
    })
}

fn resolve_support_gems(
    ir: &GameIr,
    raw_supports: &[(String, u16, u8)],
    char_level: u32,
) -> Vec<(String, u16, u8)> {
    raw_supports
        .iter()
        .map(|(sup_id, req_lvl, qual)| {
            let resolved_id =
                find_skill_ir(ir, sup_id).map_or_else(|| sup_id.clone(), |s| s.id.clone());
            let lvl = clamp_gem_level(ir, &resolved_id, (*req_lvl).max(1), char_level);
            (resolved_id, lvl, *qual)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn build_skill_group_spec(
    ir: &GameIr,
    skill_ir: &SkillIr,
    skill_id: &str,
    gem_level: u16,
    gem_quality: u8,
    skill_part: u32,
    supports: &[(String, u16, u8)],
    include_in_full_dps: bool,
) -> SkillGroupSpec {
    let display_name = skill_ir.name.clone();
    let mut gems = vec![SkillGemSpec {
        name_spec: display_name.clone(),
        skill_id: skill_id.to_string(),
        gem_id: skill_ir.gem_id.clone(),
        variant_id: skill_ir.variant_id.clone(),
        level: u32::from(gem_level),
        quality: u32::from(gem_quality),
        enabled: true,
        skill_part,
    }];
    for (sup_id, sup_lvl, sup_qual) in supports {
        let sup_ir = find_skill_ir(ir, sup_id);
        gems.push(SkillGemSpec {
            name_spec: sup_ir.map_or_else(|| sup_id.clone(), |s| s.name.clone()),
            skill_id: sup_id.clone(),
            gem_id: sup_ir.map_or_else(String::new, |s| s.gem_id.clone()),
            variant_id: sup_ir.map_or_else(String::new, |s| s.variant_id.clone()),
            level: u32::from(*sup_lvl),
            quality: u32::from(*sup_qual),
            enabled: true,
            skill_part: 0,
        });
    }
    SkillGroupSpec {
        label: display_name,
        enabled: true,
        include_in_full_dps,
        main_active_skill: 1,
        gems,
    }
}

/// Detect which charge types and Wind Dancer stacks are genuinely produced by
/// equipped skills/supports/passives in an exported [`BuildSpec`].
pub(crate) fn detect_earned_producers(ir: &GameIr, spec: &BuildSpec) -> EarnedProducerCapabilities {
    let mut raw_power = false;
    let mut raw_frenzy = false;
    let mut raw_endurance = false;
    let mut wind_dancer = false;
    let mut has_resonance = false;
    // Combat Frenzy only earns charges on an actual Freeze/Electrocute/Pin.
    // Capability is post-support: a group whose supports block the ailment
    // (e.g. Elemental Focus -> CannotFreeze) never triggers it, even when
    // gear grants the chance.
    let mut combat_frenzy = false;
    let item_text_lower = spec
        .items
        .iter()
        .map(|i| i.raw.to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join("\n");
    let gear_pin_chance = item_text_lower.contains("chance to pin");
    let mut tree_pin = false;
    let mut group_can_freeze = false;
    let mut group_can_electrocute = false;
    let mut group_can_pin = false;
    let mut group_can_deal_phys = false;

    for group in &spec.skill_groups {
        if !group.enabled {
            continue;
        }
        let mut g_cannot_freeze = false;
        let mut g_cannot_electrocute = false;
        let mut g_cannot_pin = false;
        let mut g_cold = false;
        let mut g_lightning = false;
        let mut g_phys = false;
        let mut g_freeze_trigger = false;
        let mut g_electrocute_trigger = false;
        let mut g_pin_trigger = false;
        for gem in &group.gems {
            if !gem.enabled {
                continue;
            }
            let skill_ir =
                find_skill_ir(ir, &gem.skill_id).or_else(|| find_skill_ir(ir, &gem.name_spec));
            let resolved_id = skill_ir.map_or(gem.skill_id.as_str(), |s| s.id.as_str());
            let resolved_name = skill_ir.map_or(gem.name_spec.as_str(), |s| s.name.as_str());

            if resolved_id.eq_ignore_ascii_case("WindDancerPlayer")
                || resolved_name.eq_ignore_ascii_case("Wind Dancer")
            {
                wind_dancer = true;
            }

            if let Some(s) = skill_ir {
                let mut ranges: Vec<(u32, u16)> = vec![(s.mod_offset, s.mod_len)];
                for ss in &s.stat_sets {
                    ranges.push((ss.mod_offset, ss.mod_len));
                    if let Some(level) = ss.levels.iter().find(|l| u32::from(l.level) == gem.level)
                    {
                        ranges.push((level.mod_offset, level.mod_len));
                        if level.flat_cold_max > 0.0 {
                            g_cold = true;
                        }
                        if level.flat_lightning_max > 0.0 {
                            g_lightning = true;
                        }
                        if level.flat_phys_max > 0.0 {
                            g_phys = true;
                        }
                    }
                }
                for (offset, len) in ranges {
                    let start = offset as usize;
                    for m in ir
                        .mods
                        .get(start..start.saturating_add(len as usize))
                        .unwrap_or(&[])
                    {
                        match m.stat_id() {
                            StatId::CannotFreeze | StatId::ColdCannotFreeze => {
                                g_cannot_freeze = true;
                            }
                            StatId::CannotElectrocute => g_cannot_electrocute = true,
                            StatId::CannotPin => g_cannot_pin = true,
                            StatId::ColdMin | StatId::ColdMax => g_cold = true,
                            StatId::LightningMin | StatId::LightningMax => g_lightning = true,
                            StatId::PhysicalMin | StatId::PhysicalMax => g_phys = true,
                            StatId::FreezeChance if m.value > 0.0 => g_freeze_trigger = true,
                            StatId::ElectrocuteBuildup if m.value > 0.0 => {
                                g_electrocute_trigger = true;
                            }
                            StatId::AggravateBleedingOnPinChance if m.value > 0.0 => {
                                g_pin_trigger = true;
                            }
                            _ => {}
                        }
                    }
                }
            }
            if resolved_id.eq_ignore_ascii_case("CombatFrenzyPlayer")
                || resolved_name.eq_ignore_ascii_case("Combat Frenzy")
            {
                combat_frenzy = true;
            }
            let is_frenzy_producer = matches!(
                resolved_id,
                "SnipersMarkPlayer"
                    | "CullTheWeakPlayer"
                    | "DisengagePlayer"
                    | "SummonMistRavenPlayer"
                    | "SupportFrenziedRipostePlayer"
            ) || matches!(
                resolved_name,
                "Sniper's Mark" | "Cull the Weak" | "Disengage" | "Mist Raven" | "Frenzied Riposte"
            );
            if is_frenzy_producer {
                raw_frenzy = true;
            }

            // Dodge-/kill-based producers (Lingering Illusion, Killing Palm) are
            // not assumed as permanent uptime against a pinnacle boss.
            let is_power_producer = matches!(
                resolved_id,
                "ProfaneRitualPlayer"
                    | "SiphoningStrikePlayer"
                    | "PowerSiphonPlayer"
                    | "WyvernDevourPlayer"
                    | "WingBlastPlayer"
                    | "SupportAilithLineagePlayer"
                    | "SupportGuatelitzisAblationPlayer"
            ) || matches!(
                resolved_name,
                "Profane Ritual"
                    | "Siphoning Strike"
                    | "Power Siphon"
                    | "Devour"
                    | "Wing Blast"
                    | "Ailith's Chimes"
                    | "Guatelitzi's Ablation"
            );
            if is_power_producer {
                raw_power = true;
            }

            let is_endurance_producer = matches!(
                resolved_id,
                "MagmaBarrierPlayer"
                    | "SupportArmourBreakPlayerTwo"
                    | "SupportArmourBreakPlayerThree"
                    | "SupportHeavyStunEndurancePlayerOne"
                    | "SupportHeavyStunEndurancePlayerTwo"
                    | "SupportPerfectEndurancePlayer"
            ) || matches!(
                resolved_name,
                "Magma Barrier"
                    | "Armour Break II"
                    | "Armour Break III"
                    | "Enduring Impact I"
                    | "Enduring Impact II"
                    | "Perfected Endurance"
            );
            if is_endurance_producer {
                raw_endurance = true;
            }
        }
        if !g_cannot_freeze && (g_cold || g_freeze_trigger) {
            group_can_freeze = true;
        }
        if !g_cannot_electrocute && (g_lightning || g_electrocute_trigger) {
            group_can_electrocute = true;
        }
        if !g_cannot_pin && g_phys && g_pin_trigger {
            group_can_pin = true;
        }
        if !g_cannot_pin && g_phys {
            group_can_deal_phys = true;
        }
    }

    let inactive_nodes = if spec.use_second_weapon_set {
        &spec.weapon_set1_nodes
    } else {
        &spec.weapon_set2_nodes
    };
    for &nid in spec.passive_nodes.iter().chain(&spec.ascendancy_nodes) {
        if inactive_nodes.contains(&nid) {
            continue;
        }
        let Ok(nid_u32) = u32::try_from(nid) else {
            continue;
        };
        let Some(node) = ir.passive_graph.node(nid_u32) else {
            continue;
        };
        if node.node_type == PassiveNodeType::Keystone
            && node.name.eq_ignore_ascii_case("Resonance")
        {
            has_resonance = true;
        }
        if node.name.eq_ignore_ascii_case("Infusion of Power") {
            raw_power = true;
        }
        if node.name.eq_ignore_ascii_case("Cranial Impact") {
            raw_endurance = true;
        }
        let (mod_offset, mod_len) =
            ir.passive_graph
                .node_mod_range_for_node(node, spec.class_id, spec.ascend_class_id);
        let start = mod_offset as usize;
        let end = start.saturating_add(mod_len as usize);
        for compiled in ir.mods.get(start..end).unwrap_or(&[]) {
            if compiled.value > 0.0 {
                match compiled.stat_id() {
                    StatId::PowerChargesMin => raw_power = true,
                    StatId::FrenzyChargesMin => raw_frenzy = true,
                    StatId::EnduranceChargesMin => raw_endurance = true,
                    StatId::AggravateBleedingOnPinChance => tree_pin = true,
                    StatId::FreezeChance | StatId::ElectrocuteBuildup => {}
                    _ => {}
                }
            }
        }
    }

    let ailment_trigger = group_can_freeze
        || group_can_electrocute
        || group_can_pin
        || (group_can_deal_phys && (tree_pin || gear_pin_chance));
    if combat_frenzy && ailment_trigger {
        raw_frenzy = true;
    }

    if has_resonance {
        EarnedProducerCapabilities {
            power: raw_frenzy,
            frenzy: raw_endurance,
            endurance: raw_power,
            wind_dancer,
        }
    } else {
        EarnedProducerCapabilities {
            power: raw_power,
            frenzy: raw_frenzy,
            endurance: raw_endurance,
            wind_dancer,
        }
    }
}

fn find_skill_ir<'a>(ir: &'a GameIr, id: &str) -> Option<&'a SkillIr> {
    ir.skills
        .iter()
        .find(|s| s.id == id)
        .or_else(|| {
            ir.skills.iter().find(|s| {
                !s.hidden
                    && (s.id.eq_ignore_ascii_case(id)
                        || s.name.eq_ignore_ascii_case(id)
                        || (!s.gem_id.is_empty() && s.gem_id.eq_ignore_ascii_case(id)))
            })
        })
        .or_else(|| {
            ir.skills.iter().find(|s| {
                s.id.eq_ignore_ascii_case(id)
                    || s.name.eq_ignore_ascii_case(id)
                    || (!s.gem_id.is_empty() && s.gem_id.eq_ignore_ascii_case(id))
            })
        })
}

fn clamp_gem_level(ir: &GameIr, skill_id: &str, requested: u16, char_level: u32) -> u16 {
    let Some(skill) = ir.skills.iter().find(|s| s.id == skill_id) else {
        return requested.clamp(1, 20);
    };
    let Some(stat_set) = skill.stat_sets.first() else {
        return requested.clamp(1, 20);
    };
    stat_set
        .levels
        .iter()
        .filter(|lvl| lvl.level <= requested.max(1) && u32::from(lvl.req_level) <= char_level)
        .map(|lvl| lvl.level)
        .max()
        .unwrap_or(1)
        .max(1)
}

#[allow(clippy::type_complexity)]
fn export_passive_tree(
    ir: &GameIr,
    candidate: &CandidateBuild,
    active_weapon_set: u8,
) -> (
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
    HighwayAttributePool,
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
) {
    let dedupe_valid = |nodes: &[u32], skip: &HashSet<u32>| -> Vec<u32> {
        let mut out = Vec::with_capacity(nodes.len());
        let mut seen = HashSet::new();
        for &nid in nodes {
            if !skip.contains(&nid) && ir.passive_graph.node(nid).is_some() && seen.insert(nid) {
                out.push(nid);
            }
        }
        out
    };

    let empty = HashSet::new();
    let shared = dedupe_valid(&candidate.shared_nodes, &empty);
    let mut used: HashSet<u32> = shared.iter().copied().collect();
    let ws1 = dedupe_valid(&candidate.weapon_set1_nodes, &used);
    used.extend(&ws1);
    let ws2 = dedupe_valid(&candidate.weapon_set2_nodes, &used);

    let raw_asc = if !candidate.ascendancy_nodes.is_empty() {
        candidate.ascendancy_nodes.as_slice()
    } else {
        candidate.calc_input.ascendancy_nodes.as_slice()
    };
    let ascendancy = dedupe_valid(raw_asc, &empty);

    // Collect active highway attribute nodes from `shared + active_ws`.
    let active_ws = if active_weapon_set == 2 { &ws2 } else { &ws1 };
    let mut avail_hw = Vec::new();
    let mut hw_seen = HashSet::new();
    for &nid in shared.iter().chain(active_ws) {
        if let Some(node) = ir.passive_graph.node(nid)
            && node.is_attribute_node
            && hw_seen.insert(nid)
        {
            avail_hw.push(nid);
        }
    }

    let orig_pool = &candidate.highway_pool;
    let s_n = usize::from(orig_pool.str_count).min(avail_hw.len());
    let d_n = usize::from(orig_pool.dex_count).min(avail_hw.len().saturating_sub(s_n));
    let i_n = usize::from(orig_pool.int_count).min(avail_hw.len().saturating_sub(s_n + d_n));

    let str_nodes = avail_hw[..s_n].to_vec();
    let dex_nodes = avail_hw[s_n..s_n + d_n].to_vec();
    let int_nodes = avail_hw[s_n + d_n..s_n + d_n + i_n].to_vec();

    let pool = HighwayAttributePool {
        available_nodes: avail_hw,
        str_count: u16::try_from(str_nodes.len()).unwrap_or(u16::MAX),
        dex_count: u16::try_from(dex_nodes.len()).unwrap_or(u16::MAX),
        int_count: u16::try_from(int_nodes.len()).unwrap_or(u16::MAX),
    };

    (
        shared, ws1, ws2, ascendancy, pool, str_nodes, dex_nodes, int_nodes,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ItemCategory {
    Weapon,
    Armour,
    OffHand,
    Jewellery,
}

#[derive(Debug, Clone)]
struct ExportModLine {
    text: String,
    is_prefix: bool,
    priority: u8,
    mods: Vec<CompiledMod>,
}

fn simple_compiled(
    stat: StatId,
    mod_type: ModType,
    value: f32,
    flags: ModFlags,
    keyword_flags: u64,
) -> CompiledMod {
    CompiledMod {
        stat: stat.as_u16(),
        mod_type,
        value,
        flags: flags.bits(),
        keyword_flags,
        tag_offset: 0,
        tag_len: 0,
    }
}

struct StagedSlot<'a> {
    slot_enum: ItemSlot,
    slot_name: &'static str,
    base: &'a BaseItemIr,
    category: ItemCategory,
    quality: u32,
    catalyst: CatalystQuality,
    runes: Vec<&'a str>,
    lines: Vec<ExportModLine>,
    id: u32,
}

#[allow(clippy::too_many_arguments)]
fn export_and_legalize_equipment(
    ir: &GameIr,
    candidate: &CandidateBuild,
    weapon_kind: &str,
    level: u32,
    class_id: u32,
    ascendancy_id: u32,
    shared_nodes: &[u32],
    ws1_nodes: &[u32],
    ws2_nodes: &[u32],
    ascendancy_nodes: &[u32],
    attribute_pool: &HighwayAttributePool,
    active_weapon_set: u8,
    anoint_names: &[String],
) -> (Vec<ItemSpec>, EquipmentSet) {
    let mut specs = Vec::new();
    let mut parsed = EquipmentSet::default();
    let mut next_id = 1_u32;

    let orig = &candidate.calc_input.items;
    let lines_for = |slot, category| translate_candidate_item_mods(ir, candidate, slot, category);

    // Main weapon
    if weapon_kind != "None" {
        let (w1_spec, w1_parsed) = export_weapon_slot(
            ir,
            orig.weapon1.as_ref(),
            weapon_kind,
            level,
            next_id,
            "Weapon 1",
            lines_for(ItemSlot::Weapon1, ItemCategory::Weapon),
        );
        specs.push(w1_spec);
        parsed.weapon1 = Some(w1_parsed);
        next_id += 1;
    }

    // Off-hand (preserve candidate's off-hand type if present)
    let offhand_type = orig
        .weapon2
        .as_ref()
        .map(|w| w.item_type.as_str())
        .filter(|s| !s.is_empty());
    if let Some(off_type) = offhand_type {
        let (off_spec, off_parsed) = export_nonweapon_slot(
            ir,
            orig.weapon2.as_ref(),
            off_type,
            level,
            next_id,
            "Weapon 2",
            lines_for(ItemSlot::Weapon2, offhand_category(off_type)),
        );
        specs.push(off_spec);
        parsed.weapon2 = Some(off_parsed);
        next_id += 1;
    }

    // Swap set if active_weapon_set == 2 or swap items were populated
    if weapon_kind != "None" && (active_weapon_set == 2 || orig.weapon1_swap.is_some()) {
        let (ws1_spec, ws1_parsed) = export_weapon_slot(
            ir,
            orig.weapon1_swap.as_ref().or(orig.weapon1.as_ref()),
            weapon_kind,
            level,
            next_id,
            "Weapon 1 Swap",
            lines_for(
                if orig.weapon1_swap.is_some() {
                    ItemSlot::Weapon1Swap
                } else {
                    ItemSlot::Weapon1
                },
                ItemCategory::Weapon,
            ),
        );
        specs.push(ws1_spec);
        parsed.weapon1_swap = Some(ws1_parsed);
        next_id += 1;

        if let Some(off_type) = offhand_type {
            let (ws2_spec, ws2_parsed) = export_nonweapon_slot(
                ir,
                orig.weapon2_swap.as_ref().or(orig.weapon2.as_ref()),
                off_type,
                level,
                next_id,
                "Weapon 2 Swap",
                lines_for(
                    if orig.weapon2_swap.is_some() {
                        ItemSlot::Weapon2Swap
                    } else {
                        ItemSlot::Weapon2
                    },
                    offhand_category(off_type),
                ),
            );
            specs.push(ws2_spec);
            parsed.weapon2_swap = Some(ws2_parsed);
            next_id += 1;
        }
    }

    // Stage all 8 armour & jewellery slots so we can place/swap attribute suffixes cleanly.
    let slots = [
        (ItemSlot::Ring1, "Ring 1", "Ring", ItemCategory::Jewellery),
        (ItemSlot::Ring2, "Ring 2", "Ring", ItemCategory::Jewellery),
        (
            ItemSlot::Amulet,
            "Amulet",
            "Amulet",
            ItemCategory::Jewellery,
        ),
        (ItemSlot::Belt, "Belt", "Belt", ItemCategory::Jewellery),
        (ItemSlot::Helmet, "Helmet", "Helmet", ItemCategory::Armour),
        (ItemSlot::Gloves, "Gloves", "Gloves", ItemCategory::Armour),
        (ItemSlot::Boots, "Boots", "Boots", ItemCategory::Armour),
        (
            ItemSlot::BodyArmour,
            "Body Armour",
            "Body Armour",
            ItemCategory::Armour,
        ),
    ];

    let mut staged: Vec<StagedSlot<'_>> = Vec::with_capacity(slots.len());
    for (slot_enum, slot_name, base_type, orig_category) in slots {
        let base = pick_matching_base(ir, orig.get(slot_enum), base_type, level, false);
        let category = if base.item_type.eq_ignore_ascii_case("Quiver") {
            ItemCategory::Jewellery
        } else {
            orig_category
        };
        let quality = if matches!(category, ItemCategory::Armour | ItemCategory::OffHand) {
            orig.get(slot_enum)
                .map_or(0, |i| u32::from(i.quality.min(20)))
        } else {
            0
        };
        let catalyst = orig
            .get(slot_enum)
            .map_or(CatalystQuality::default(), |i| i.catalyst);
        let runes = if matches!(category, ItemCategory::Armour | ItemCategory::OffHand) {
            resolve_runes(ir, orig.get(slot_enum), base, category)
        } else {
            Vec::new()
        };
        let lines = enforce_affix_limits(lines_for(slot_enum, category));
        staged.push(StagedSlot {
            slot_enum,
            slot_name,
            base,
            category,
            quality,
            catalyst,
            runes,
            lines,
            id: next_id,
        });
        next_id += 1;
    }

    // Assemble once to evaluate current Str/Dex/Int against all item requirements.
    let mut trial_parsed = parsed.clone();
    for st in &staged {
        let (_, item) = assemble_item(
            ir,
            st.base,
            level,
            st.quality,
            st.catalyst,
            st.runes.len(),
            &st.runes,
            &st.lines,
            st.category,
            st.id,
            st.slot_name,
        );
        set_equipment_slot(&mut trial_parsed, st.slot_enum, item);
    }

    let mut probe = CalcBuildInput::new(level, class_id);
    probe.ascendancy_id = ascendancy_id;
    probe.shared_nodes = shared_nodes.to_vec();
    probe.weapon_set1_nodes = ws1_nodes.to_vec();
    probe.weapon_set2_nodes = ws2_nodes.to_vec();
    probe.ascendancy_nodes = ascendancy_nodes.to_vec();
    probe.attribute_pool = attribute_pool.clone();
    probe.disconnected_allocations = candidate.disconnected.clone();
    probe.active_weapon_set = active_weapon_set;
    probe.quest_rewards = QuestRewards::campaign();
    probe.items = trial_parsed;

    let eval = CalcEngine::new().evaluate(ir, &probe, &mut ScratchEval::new());
    let mut req_str = 0.0_f64;
    let mut req_dex = 0.0_f64;
    let mut req_int = 0.0_f64;
    for (slot, item) in probe.items.iter() {
        let inactive = (active_weapon_set == 2
            && matches!(slot, ItemSlot::Weapon1 | ItemSlot::Weapon2))
            || (active_weapon_set != 2
                && matches!(slot, ItemSlot::Weapon1Swap | ItemSlot::Weapon2Swap));
        if inactive {
            continue;
        }
        req_str = req_str.max(f64::from(item.req_strength));
        req_dex = req_dex.max(f64::from(item.req_dexterity));
        req_int = req_int.max(f64::from(item.req_intelligence));
    }

    let mut def_str = (req_str - eval.str).ceil().max(0.0);
    let mut def_dex = (req_dex - eval.dex).ceil().max(0.0);
    let mut def_int = (req_int - eval.int).ceil().max(0.0);

    // Repair any attribute deficit by filling open suffixes first, then replacing
    // non-attribute offensive/utility suffixes (and resists only as last resort).
    let is_attr_line = |l: &ExportModLine| {
        l.mods
            .iter()
            .any(|m| matches!(m.stat_id(), StatId::Str | StatId::Dex | StatId::Int))
    };
    let is_res_line = |l: &ExportModLine| {
        l.mods.iter().any(|m| {
            matches!(
                m.stat_id(),
                StatId::FireResist
                    | StatId::ColdResist
                    | StatId::LightningResist
                    | StatId::ChaosResist
            )
        })
    };

    for (stat, label, deficit) in [
        (StatId::Dex, "Dexterity", &mut def_dex),
        (StatId::Int, "Intelligence", &mut def_int),
        (StatId::Str, "Strength", &mut def_str),
    ] {
        while *deficit > 0.0 {
            let add_val = (*deficit as f32).clamp(1.0, 35.0);
            let new_line = ExportModLine {
                text: format!("+{add_val:.0} to {label}"),
                is_prefix: false,
                priority: 10,
                mods: vec![simple_compiled(
                    stat,
                    ModType::Base,
                    add_val,
                    ModFlags::empty(),
                    0,
                )],
            };

            let mut placed = false;
            // Pass 1: open suffix slot (< 3 suffixes)
            for st in &mut staged {
                let suf_count = st.lines.iter().filter(|l| !l.is_prefix).count();
                if suf_count < 3 {
                    st.lines.push(new_line.clone());
                    placed = true;
                    break;
                }
            }
            // Pass 2: replace a non-attribute, non-resist suffix
            if !placed {
                'outer_off: for st in &mut staged {
                    for line in &mut st.lines {
                        if !line.is_prefix && !is_attr_line(line) && !is_res_line(line) {
                            *line = new_line.clone();
                            placed = true;
                            break 'outer_off;
                        }
                    }
                }
            }
            // Pass 3: replace any non-attribute suffix (e.g. lowest priority resist)
            if !placed {
                'outer_any: for st in &mut staged {
                    for line in &mut st.lines {
                        if !line.is_prefix && !is_attr_line(line) {
                            *line = new_line.clone();
                            placed = true;
                            break 'outer_any;
                        }
                    }
                }
            }
            if !placed {
                break;
            }
            *deficit -= f64::from(add_val);
        }
    }

    for st in staged {
        let (mut spec, item) = assemble_item(
            ir,
            st.base,
            level,
            st.quality,
            st.catalyst,
            st.runes.len(),
            &st.runes,
            &st.lines,
            st.category,
            st.id,
            st.slot_name,
        );
        if st.slot_enum == ItemSlot::Amulet && !anoint_names.is_empty() {
            for anoint in anoint_names {
                spec.raw.push_str(&format!("Allocates {anoint}\n"));
            }
        }
        specs.push(spec);
        set_equipment_slot(&mut parsed, st.slot_enum, item);
    }

    (specs, parsed)
}

fn export_weapon_slot(
    ir: &GameIr,
    orig: Option<&ParsedItem>,
    weapon_kind: &str,
    level: u32,
    id: u32,
    slot_name: &str,
    mut lines: Vec<ExportModLine>,
) -> (ItemSpec, ParsedItem) {
    let base = pick_matching_base(ir, orig, weapon_kind, level, true);
    let quality = orig.map_or(0, |i| u32::from(i.quality.min(20)));
    let runes = resolve_runes(ir, orig, base, ItemCategory::Weapon);
    let sockets = runes.len();

    if orig.is_none() && !lines.iter().any(|l| l.is_prefix) {
        lines.push(ExportModLine {
            text: "Adds 15 to 30 Physical Damage".to_string(),
            is_prefix: true,
            priority: 20,
            mods: vec![
                simple_compiled(
                    StatId::PhysicalMin,
                    ModType::Base,
                    15.0,
                    ModFlags::empty(),
                    0,
                ),
                simple_compiled(
                    StatId::PhysicalMax,
                    ModType::Base,
                    30.0,
                    ModFlags::empty(),
                    0,
                ),
            ],
        });
    }
    let bounded = enforce_affix_limits(lines);
    assemble_item(
        ir,
        base,
        level,
        quality,
        CatalystQuality::default(),
        sockets,
        &runes,
        &bounded,
        ItemCategory::Weapon,
        id,
        slot_name,
    )
}

fn offhand_category(item_type: &str) -> ItemCategory {
    if item_type.eq_ignore_ascii_case("Quiver") {
        ItemCategory::Jewellery
    } else {
        ItemCategory::OffHand
    }
}

fn export_nonweapon_slot(
    ir: &GameIr,
    orig: Option<&ParsedItem>,
    base_type: &str,
    level: u32,
    id: u32,
    slot_name: &str,
    lines: Vec<ExportModLine>,
) -> (ItemSpec, ParsedItem) {
    let base = pick_matching_base(ir, orig, base_type, level, false);
    let category = offhand_category(&base.item_type);
    let quality = if matches!(category, ItemCategory::Armour | ItemCategory::OffHand) {
        orig.map_or(0, |i| u32::from(i.quality.min(20)))
    } else {
        0
    };
    let runes = if matches!(category, ItemCategory::Armour | ItemCategory::OffHand) {
        resolve_runes(ir, orig, base, category)
    } else {
        Vec::new()
    };
    let sockets = runes.len();

    let bounded = enforce_affix_limits(lines);
    assemble_item(
        ir,
        base,
        level,
        quality,
        CatalystQuality::default(),
        sockets,
        &runes,
        &bounded,
        category,
        id,
        slot_name,
    )
}

fn pick_matching_base<'a>(
    ir: &'a GameIr,
    orig: Option<&ParsedItem>,
    expected_type: &str,
    level: u32,
    is_weapon: bool,
) -> &'a BaseItemIr {
    let type_matches = |base_type: &str| -> bool {
        if base_type.eq_ignore_ascii_case(expected_type) {
            return true;
        }
        match expected_type {
            "Quarterstaff" => base_type.eq_ignore_ascii_case("Staff"),
            "Buckler" => base_type.eq_ignore_ascii_case("Shield"),
            _ => false,
        }
    };
    let valid_base = |b: &&BaseItemIr| -> bool {
        if !type_matches(&b.item_type) {
            return false;
        }
        if u32::from(b.req_level) > level {
            return false;
        }
        if b.name.starts_with("Runeforged") || b.name.starts_with("Runemastered") {
            return false;
        }
        if is_weapon {
            b.phys_max > 0.0 && b.aps_base > 0.0 && b.crit_base > 0.0
        } else if b.item_type.eq_ignore_ascii_case("Shield")
            || b.item_type.eq_ignore_ascii_case("Buckler")
        {
            b.block_chance > 0.0 && (b.armour > 0.0 || b.evasion > 0.0 || b.energy_shield > 0.0)
        } else if matches!(b.item_type.as_str(), "Quiver" | "Amulet" | "Ring" | "Belt") {
            true
        } else {
            b.armour > 0.0 || b.evasion > 0.0 || b.energy_shield > 0.0
        }
    };

    if let Some(orig_item) = orig
        && !orig_item.base_name.is_empty()
        && let Some(found) = ir
            .bases
            .iter()
            .find(|b| b.name.eq_ignore_ascii_case(&orig_item.base_name))
    {
        return found;
    }

    ir.bases
        .iter()
        .filter(valid_base)
        .max_by_key(|b| b.req_level)
        .or_else(|| {
            ir.bases
                .iter()
                .find(|b| type_matches(&b.item_type) && u32::from(b.req_level) <= level)
        })
        .or_else(|| ir.bases.iter().find(|b| type_matches(&b.item_type)))
        .expect("IR contains matching base item")
}

fn resolve_runes<'a>(
    ir: &'a GameIr,
    orig: Option<&ParsedItem>,
    base: &BaseItemIr,
    category: ItemCategory,
) -> Vec<&'a str> {
    let Some(item) = orig else {
        return Vec::new();
    };
    let item_type_lower = base.item_type.to_ascii_lowercase();
    let sub_type_lower = base.sub_type.to_ascii_lowercase();
    let mut allowed_slots: Vec<String> = Vec::new();
    match category {
        ItemCategory::Weapon => {
            if matches!(item_type_lower.as_str(), "wand" | "sceptre")
                || (item_type_lower == "staff" && sub_type_lower != "warstaff")
            {
                allowed_slots.push("caster".to_string());
            } else {
                allowed_slots.push("weapon".to_string());
                allowed_slots.push("martial weapon".to_string());
            }
            if sub_type_lower == "warstaff" {
                allowed_slots.push("quarterstaff".to_string());
            }
            allowed_slots.push(item_type_lower);
        }
        ItemCategory::Armour | ItemCategory::OffHand => {
            allowed_slots.push("armour".to_string());
            if item_type_lower == "shield" && sub_type_lower == "evasion" {
                allowed_slots.push("buckler".to_string());
            }
            allowed_slots.push(item_type_lower);
        }
        ItemCategory::Jewellery => {}
    }

    let mut out = Vec::new();
    for socket in item.runes.iter().take(2) {
        if let Some(rune) = ir.runes.iter().find(|r| {
            r.name.eq_ignore_ascii_case(&socket.rune_name)
                && (r.slot_type.eq_ignore_ascii_case("All")
                    || allowed_slots
                        .iter()
                        .any(|s| r.slot_type.eq_ignore_ascii_case(s)))
                && r.mod_len > 0
        }) {
            out.push(rune.name.as_str());
        }
    }
    out
}

/// Signature key for one mod (stat/type/flags/keywords/tags) used to look up
/// IR-verified text templates.
fn template_mod_key(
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

struct TemplateIndexes<'a> {
    singles: HashMap<String, &'a ModTemplateIr>,
    pairs: HashMap<(u16, u16, u64, u64), &'a ModTemplateIr>,
}

type MergedMod = (
    StatId,
    ModType,
    f32,
    ModFlags,
    u64,
    f32,
    String,
    CompiledMod,
);

fn build_template_indexes(ir: &GameIr) -> TemplateIndexes<'_> {
    let mut singles: HashMap<String, &ModTemplateIr> = HashMap::new();
    let mut pairs: HashMap<(u16, u16, u64, u64), &ModTemplateIr> = HashMap::new();
    for template in &ir.mod_templates {
        if template.mods.len() == 1 && template.mods[0].mod_type != ModType::List {
            let m = &template.mods[0];
            let key = template_mod_key(
                StatId::from_u16(m.stat),
                m.mod_type,
                m.flags,
                m.keyword_flags,
                &m.tags,
            );
            singles.entry(key).or_insert(template);
        } else if let Some((a, b)) = template.flat_pair() {
            pairs
                .entry((a.stat, b.stat, a.flags, a.keyword_flags))
                .or_insert(template);
        }
    }
    TemplateIndexes { singles, pairs }
}

fn template_priority(template: &ModTemplateIr) -> u8 {
    if template.sort_order == 0 {
        16
    } else {
        u8::try_from(template.sort_order.min(250)).unwrap_or(250)
    }
}

fn format_template_value(value: f64, decimals: u8) -> String {
    let formatted = format!("{value:.prec$}", prec = decimals as usize);
    if decimals == 0 {
        formatted
    } else {
        formatted
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

/// Render a verified template with concrete values, or `None` when a value
/// is not representable at the template's precision or sign. A template
/// such as "{}% reduced ..." already contains the wording that negates
/// the displayed number when PoB parses it.
fn render_mod_template(template: &ModTemplateIr, values: &[f64]) -> Option<String> {
    let placeholders = template.text.matches("{}").count();
    if template.values.is_empty() {
        return (placeholders == 0).then(|| template.text.clone());
    }
    if placeholders != values.len() || template.values.len() != values.len() {
        return None;
    }
    for (value, meta) in values.iter().zip(&template.values) {
        if !meta.accepts(*value) {
            return None;
        }
    }
    let mut out = String::with_capacity(template.text.len() + 16);
    let mut rest = template.text.as_str();
    for (value, meta) in values.iter().zip(&template.values) {
        let idx = rest.find("{}")?;
        out.push_str(&rest[..idx]);
        out.push_str(&format_template_value(value.abs(), meta.decimals));
        rest = &rest[idx + 2..];
    }
    out.push_str(rest);
    Some(out)
}

fn translate_candidate_item_mods(
    ir: &GameIr,
    candidate: &CandidateBuild,
    slot: ItemSlot,
    category: ItemCategory,
) -> Vec<ExportModLine> {
    let Some(mut item) = candidate.calc_input.items.get(slot).cloned() else {
        return Vec::new();
    };
    let mut lines = Vec::new();
    if !item.is_unique {
        for pick in candidate
            .affix_picks
            .iter()
            .filter(|pick| pick.slot == slot)
        {
            let affix = &ir.affixes[pick.affix_index];
            if affix.canonical_lines.is_empty() {
                continue;
            }
            let start = affix.mod_offset as usize;
            let mods = &ir.mods[start..start + usize::from(affix.mod_len)];
            // A later gear trial can replace this slot. Only consume an affix
            // if every member of its original modifier group is still present.
            let mut local = item.local_mods.clone();
            let mut global = item.global_mods.clone();
            if !mods.iter().all(|modifier| {
                if let Some(index) = local.iter().position(|m| m == modifier) {
                    local.remove(index);
                    true
                } else if let Some(index) = global.iter().position(|m| m == modifier) {
                    global.remove(index);
                    true
                } else {
                    false
                }
            }) {
                continue;
            }
            item.local_mods = local;
            item.global_mods = global;
            let mut offset = 0;
            for (text, count) in &affix.canonical_lines {
                let end = offset + usize::from(*count);
                lines.push(ExportModLine {
                    text: text.clone(),
                    is_prefix: affix.affix_type == "Prefix",
                    priority: 16,
                    mods: mods[offset..end].to_vec(),
                });
                offset = end;
            }
        }
    }
    lines.extend(translate_item_mods(ir, Some(&item), category));
    lines
}

fn translate_item_mods(
    ir: &GameIr,
    orig: Option<&ParsedItem>,
    category: ItemCategory,
) -> Vec<ExportModLine> {
    let Some(item) = orig else {
        return Vec::new();
    };
    let mut lines = Vec::new();
    let templates = build_template_indexes(ir);

    // Merge flat min/max pairs across local_mods and global_mods (preserving attack/global keyword scope).
    let all_mods: Vec<CompiledMod> = item
        .local_mods
        .iter()
        .chain(&item.global_mods)
        .copied()
        .collect();

    for kw_flags in [0_u64, KeywordFlags::Attack.bits()] {
        for (min_stat, max_stat, dmg_label) in [
            (StatId::PhysicalMin, StatId::PhysicalMax, "Physical"),
            (StatId::ColdMin, StatId::ColdMax, "Cold"),
            (StatId::LightningMin, StatId::LightningMax, "Lightning"),
            (StatId::FireMin, StatId::FireMax, "Fire"),
            (StatId::ChaosMin, StatId::ChaosMax, "Chaos"),
        ] {
            let min_val: f32 = all_mods
                .iter()
                .filter(|m| {
                    m.stat_id() == min_stat
                        && m.mod_type == ModType::Base
                        && m.tag_len == 0
                        && m.flags == 0
                        && m.keyword_flags == kw_flags
                })
                .map(|m| m.value)
                .sum();
            let max_val: f32 = all_mods
                .iter()
                .filter(|m| {
                    m.stat_id() == max_stat
                        && m.mod_type == ModType::Base
                        && m.tag_len == 0
                        && m.flags == 0
                        && m.keyword_flags == kw_flags
                })
                .map(|m| m.value)
                .sum();
            let lo = min_val.round();
            let hi = max_val.round();
            let pair_template =
                templates
                    .pairs
                    .get(&(min_stat.as_u16(), max_stat.as_u16(), 0, kw_flags));
            let mut rendered_pair = false;
            if let Some(template) = pair_template
                && lo >= 1.0
                && hi >= lo
                && let Some(text) =
                    render_mod_template(template, &[f64::from(min_val), f64::from(max_val)])
            {
                let mut min_mod = simple_compiled(
                    min_stat,
                    ModType::Base,
                    min_val,
                    ModFlags::empty(),
                    kw_flags,
                );
                let mut max_mod = simple_compiled(
                    max_stat,
                    ModType::Base,
                    max_val,
                    ModFlags::empty(),
                    kw_flags,
                );
                if let Some(orig) = all_mods.iter().find(|m| {
                    m.stat_id() == min_stat
                        && m.mod_type == ModType::Base
                        && m.tag_len == 0
                        && m.flags == 0
                        && m.keyword_flags == kw_flags
                }) {
                    min_mod = *orig;
                    min_mod.value = min_val;
                }
                if let Some(orig) = all_mods.iter().find(|m| {
                    m.stat_id() == max_stat
                        && m.mod_type == ModType::Base
                        && m.tag_len == 0
                        && m.flags == 0
                        && m.keyword_flags == kw_flags
                }) {
                    max_mod = *orig;
                    max_mod.value = max_val;
                }
                lines.push(ExportModLine {
                    text,
                    is_prefix: template.is_prefix,
                    priority: template_priority(template),
                    mods: vec![min_mod, max_mod],
                });
                rendered_pair = true;
            }
            if lo >= 1.0 && hi >= lo && !rendered_pair {
                let text = if kw_flags == KeywordFlags::Attack.bits() {
                    format!("Adds {lo:.0} to {hi:.0} {dmg_label} Damage to Attacks")
                } else {
                    format!("Adds {lo:.0} to {hi:.0} {dmg_label} Damage")
                };
                lines.push(ExportModLine {
                    text,
                    is_prefix: true,
                    priority: 20,
                    mods: vec![
                        simple_compiled(min_stat, ModType::Base, lo, ModFlags::empty(), kw_flags),
                        simple_compiled(max_stat, ModType::Base, hi, ModFlags::empty(), kw_flags),
                    ],
                });
            }
        }
    }

    // Translate tagged `+X to Level of all ... Skills` (`StatId::GemLevelBonus`).
    let mut gem_level_groups: Vec<(Vec<String>, CompiledMod, f32)> = Vec::new();
    for &m in &all_mods {
        if m.stat_id() != StatId::GemLevelBonus || m.mod_type != ModType::Base {
            continue;
        }
        let Some(mut gem_tags) = extract_gem_tags(ir, &m) else {
            continue;
        };
        gem_tags.sort();
        let val = m.value.round();
        if val < 1.0 {
            continue;
        }
        if let Some(existing) = gem_level_groups
            .iter_mut()
            .find(|(tags, _, _)| *tags == gem_tags)
        {
            existing.2 += val;
        } else {
            gem_level_groups.push((gem_tags, m, val));
        }
    }
    for (gem_tags, mut template_mod, val) in gem_level_groups {
        let v = val.round();
        let template_key = template_mod_key(
            StatId::GemLevelBonus,
            ModType::Base,
            template_mod.flags,
            template_mod.keyword_flags,
            template_mod.tags(&ir.tags),
        );
        let mut rendered = false;
        if let Some(mod_template) = templates.singles.get(&template_key)
            && let Some(text) = render_mod_template(mod_template, &[f64::from(val)])
        {
            template_mod.value = val;
            lines.push(ExportModLine {
                text,
                is_prefix: mod_template.is_prefix,
                priority: template_priority(mod_template),
                mods: vec![template_mod],
            });
            rendered = true;
        }
        if !rendered && let Some(text) = gem_level_bonus_line(&gem_tags, v) {
            template_mod.value = v;
            lines.push(ExportModLine {
                text,
                is_prefix: false,
                priority: 25,
                mods: vec![template_mod],
            });
        }
    }

    // Group remaining single-stat mods, coalescing identical
    // `(stat, mod_type, flags, keyword_flags, tags)`. Entries carry both the
    // legacy rounded value and the raw summed value so IR-verified templates
    // can render exact values when representable.
    let mut merged: Vec<MergedMod> = Vec::new();
    for m in all_mods {
        let stat = m.stat_id();
        if stat == StatId::GemLevelBonus
            || matches!(
                stat,
                StatId::PhysicalMin
                    | StatId::PhysicalMax
                    | StatId::ColdMin
                    | StatId::ColdMax
                    | StatId::LightningMin
                    | StatId::LightningMax
                    | StatId::FireMin
                    | StatId::FireMax
                    | StatId::ChaosMin
                    | StatId::ChaosMax
            )
        {
            continue;
        }
        let preserve_decimal = category == ItemCategory::Weapon
            && stat == StatId::CritChance
            && m.mod_type == ModType::Base;
        let rounded = if m.mod_type == ModType::Flag {
            if m.value == 0.0 { 0.0 } else { 1.0 }
        } else if preserve_decimal {
            (m.value * 100.0).round() / 100.0
        } else {
            m.value.round()
        };
        let raw_val = if m.mod_type == ModType::Flag {
            if m.value == 0.0 { 0.0 } else { 1.0 }
        } else {
            m.value
        };
        if rounded <= 0.0 && raw_val >= 0.0 {
            continue;
        }
        let flags = ModFlags::from_bits_truncate(m.flags);
        let tagsig = format!("{:?}", m.tags(&ir.tags));
        if let Some(existing) = merged.iter_mut().find(|(s, t, _, f, kw, _, ts, _)| {
            *s == stat && *t == m.mod_type && *f == flags && *kw == m.keyword_flags && *ts == tagsig
        }) {
            if m.mod_type != ModType::Flag {
                existing.2 += rounded;
                existing.5 += raw_val;
            }
        } else {
            merged.push((
                stat,
                m.mod_type,
                rounded,
                flags,
                m.keyword_flags,
                raw_val,
                tagsig,
                m,
            ));
        }
    }

    // Combine matching equal-magnitude armour % increased mods into a single PoE2 hybrid prefix.
    if matches!(category, ItemCategory::Armour | ItemCategory::OffHand) {
        coalesce_hybrid_armour_inc(&mut merged);
    }

    for (stat, mod_type, val, flags, keyword_flags, raw_sum, tagsig, first) in merged {
        let template_key = template_mod_key(
            stat,
            mod_type,
            flags.bits(),
            keyword_flags,
            first.tags(&ir.tags),
        );
        if let Some(mod_template) = templates.singles.get(&template_key) {
            let values: Vec<f64> = if mod_template.values.is_empty() {
                Vec::new()
            } else {
                vec![f64::from(raw_sum)]
            };
            if let Some(text) = render_mod_template(mod_template, &values) {
                let mut paired = first;
                paired.value = raw_sum;
                lines.push(ExportModLine {
                    text,
                    is_prefix: mod_template.is_prefix,
                    priority: template_priority(mod_template),
                    mods: vec![paired],
                });
                continue;
            }
        }
        // Legacy path cannot represent tagged mods (it would drop tags).
        if tagsig != "[]" {
            continue;
        }
        if val <= 0.0 {
            continue;
        }
        if let Some(line) = single_mod_to_line(stat, mod_type, val, flags, keyword_flags, category)
        {
            lines.push(line);
        }
    }

    lines
}

fn extract_gem_tags(ir: &GameIr, m: &CompiledMod) -> Option<Vec<String>> {
    let mut tags = Vec::new();
    for tag in m.tags(&ir.tags) {
        match *tag {
            Tag::Condition { var_id, neg: false } => {
                let s = ir.tag_strings.get(var_id as usize)?.as_str();
                let kw = s.strip_prefix("GemTag:")?;
                tags.push(kw.to_ascii_lowercase());
            }
            _ => return None,
        }
    }
    Some(tags)
}

fn gem_level_bonus_line(sorted_tags: &[String], v: f32) -> Option<String> {
    let text = match sorted_tags {
        [] => format!("+{v:.0} to Level of all Skills"),
        [t] => match t.as_str() {
            "all" | "skill" => format!("+{v:.0} to Level of all Skills"),
            "projectile" => format!("+{v:.0} to Level of all Projectile Skills"),
            "melee" => format!("+{v:.0} to Level of all Melee Skills"),
            "attack" => format!("+{v:.0} to Level of all Attack Skills"),
            "chaos" => format!("+{v:.0} to Level of all Chaos Skills"),
            "cold" => format!("+{v:.0} to Level of all Cold Skills"),
            "lightning" => format!("+{v:.0} to Level of all Lightning Skills"),
            "fire" => format!("+{v:.0} to Level of all Fire Skills"),
            "physical" => format!("+{v:.0} to Level of all Physical Skills"),
            "spell" => format!("+{v:.0} to Level of all Spell Skills"),
            "minion" => format!("+{v:.0} to Level of all Minion Skills"),
            "elemental" => format!("+{v:.0} to Level of all Elemental Skills"),
            "curse" => format!("+{v:.0} to Level of all Curse Skills"),
            "trap" => format!("+{v:.0} to Level of all Trap Skill Gems"),
            _ => return None,
        },
        [a, b] => match (a.as_str(), b.as_str()) {
            ("chaos", "spell") => format!("+{v:.0} to Level of all Chaos Spell Skills"),
            ("cold", "spell") => format!("+{v:.0} to Level of all Cold Spell Skills"),
            ("fire", "spell") => format!("+{v:.0} to Level of all Fire Spell Skills"),
            ("lightning", "spell") => format!("+{v:.0} to Level of all Lightning Spell Skills"),
            ("physical", "spell") => format!("+{v:.0} to Level of all Physical Spell Skills"),
            _ => return None,
        },
        _ => return None,
    };
    Some(text)
}

fn coalesce_hybrid_armour_inc(merged: &mut Vec<MergedMod>) {
    for (a, b, hybrid) in [
        (
            StatId::Evasion,
            StatId::EnergyShield,
            StatId::EvasionAndEnergyShield,
        ),
        (StatId::Armour, StatId::Evasion, StatId::ArmourAndEvasion),
        (
            StatId::Armour,
            StatId::EnergyShield,
            StatId::ArmourAndEnergyShield,
        ),
    ] {
        let idx_a = merged.iter().position(|(s, t, _, f, kw, _, ts, _)| {
            *s == a && *t == ModType::Inc && f.is_empty() && *kw == 0 && ts == "[]"
        });
        let idx_b = merged.iter().position(|(s, t, _, f, kw, _, ts, _)| {
            *s == b && *t == ModType::Inc && f.is_empty() && *kw == 0 && ts == "[]"
        });
        if let (Some(ia), Some(ib)) = (idx_a, idx_b)
            && (merged[ia].2 - merged[ib].2).abs() < 1e-3
        {
            let val = merged[ia].2;
            let (hi, lo) = if ia > ib { (ia, ib) } else { (ib, ia) };
            merged.remove(hi);
            merged.remove(lo);
            merged.insert(
                lo,
                (
                    hybrid,
                    ModType::Inc,
                    val,
                    ModFlags::empty(),
                    0,
                    val,
                    "[]".to_string(),
                    simple_compiled(hybrid, ModType::Inc, val, ModFlags::empty(), 0),
                ),
            );
            return;
        }
    }
}

fn single_mod_to_line(
    stat: StatId,
    mod_type: ModType,
    val: f32,
    flags: ModFlags,
    keyword_flags: u64,
    category: ItemCategory,
) -> Option<ExportModLine> {
    if stat == StatId::CritChance
        && mod_type == ModType::Base
        && category == ItemCategory::Weapon
        && keyword_flags == 0
    {
        let v = (val * 100.0).round() / 100.0;
        if v < 0.01 {
            return None;
        }
        return Some(ExportModLine {
            text: format!("+{v:.2}% to Critical Hit Chance"),
            is_prefix: false,
            priority: 25,
            mods: vec![simple_compiled(
                stat,
                ModType::Base,
                v,
                ModFlags::empty(),
                0,
            )],
        });
    }

    if stat == StatId::ProjectileSpeedAppliesToBowDamage
        && mod_type == ModType::Flag
        && keyword_flags == 0
    {
        return Some(ExportModLine {
            text: "Increases and Reductions to Projectile Speed also apply to Damage with Bows"
                .to_string(),
            is_prefix: true,
            priority: 15,
            mods: vec![simple_compiled(
                stat,
                ModType::Flag,
                1.0,
                ModFlags::empty(),
                0,
            )],
        });
    }

    let v = val.round();
    if v < 1.0 {
        return None;
    }

    if stat == StatId::Damage && mod_type == ModType::Inc {
        if flags == ModFlags::Spell && keyword_flags == 0 {
            return Some(ExportModLine {
                text: format!("{v:.0}% increased Spell Damage"),
                is_prefix: true,
                priority: 16,
                mods: vec![simple_compiled(
                    StatId::Damage,
                    ModType::Inc,
                    v,
                    ModFlags::Spell,
                    0,
                )],
            });
        }
        if flags == ModFlags::Attack && keyword_flags == 0 {
            return Some(ExportModLine {
                text: format!("{v:.0}% increased Attack Damage"),
                is_prefix: true,
                priority: 16,
                mods: vec![simple_compiled(
                    StatId::Damage,
                    ModType::Inc,
                    v,
                    ModFlags::Attack,
                    0,
                )],
            });
        }
    }

    if stat == StatId::Damage && mod_type == ModType::Inc && flags.is_empty() {
        if keyword_flags == KeywordFlags::Bow.bits() {
            return Some(ExportModLine {
                text: format!("{v:.0}% increased Damage with Bow Skills"),
                is_prefix: true,
                priority: 18,
                mods: vec![simple_compiled(
                    StatId::Damage,
                    ModType::Inc,
                    v,
                    ModFlags::empty(),
                    KeywordFlags::Bow.bits(),
                )],
            });
        }
        if keyword_flags == 0 {
            return Some(ExportModLine {
                text: format!("{v:.0}% increased Damage"),
                is_prefix: true,
                priority: 12,
                mods: vec![simple_compiled(
                    StatId::Damage,
                    ModType::Inc,
                    v,
                    ModFlags::empty(),
                    0,
                )],
            });
        }
        return None;
    }

    if keyword_flags != 0 {
        return None;
    }

    // Conversion / gain-as-extra lines rendered from the stat name.
    if mod_type == ModType::Base && flags.is_empty() {
        let stat_name = stat.as_str();
        if let Some((from, to)) = stat_name.split_once("DamageConvertTo") {
            return Some(ExportModLine {
                text: format!("{v:.0}% of {from} Damage Converted to {to} Damage"),
                is_prefix: true,
                priority: 16,
                mods: vec![simple_compiled(stat, mod_type, v, ModFlags::empty(), 0)],
            });
        }
        if let Some((from, to)) = stat_name.split_once("DamageGainAs") {
            return Some(ExportModLine {
                text: format!("Gain {v:.0}% of {from} Damage as Extra {to} Damage"),
                is_prefix: true,
                priority: 16,
                mods: vec![simple_compiled(stat, mod_type, v, ModFlags::empty(), 0)],
            });
        }
    }

    let line = |text: String, is_prefix: bool, priority: u8, out_flags: ModFlags| ExportModLine {
        text,
        is_prefix,
        priority,
        mods: vec![simple_compiled(stat, mod_type, v, out_flags, 0)],
    };

    match (stat, mod_type) {
        (StatId::Spirit, ModType::Base) => Some(line(
            format!("+{v:.0} to Spirit"),
            true,
            30,
            ModFlags::empty(),
        )),
        (StatId::Life, ModType::Base) => Some(line(
            format!("+{v:.0} to maximum Life"),
            true,
            16,
            ModFlags::empty(),
        )),
        (StatId::Life, ModType::Inc) => Some(line(
            format!("{v:.0}% increased maximum Life"),
            true,
            8,
            ModFlags::empty(),
        )),
        (StatId::Mana, ModType::Base) => Some(line(
            format!("+{v:.0} to maximum Mana"),
            true,
            6,
            ModFlags::empty(),
        )),
        (StatId::ManaRegen, ModType::Inc) => Some(line(
            format!("{v:.0}% increased Mana Regeneration Rate"),
            false,
            10,
            ModFlags::empty(),
        )),
        (StatId::Armour, ModType::Base) => Some(line(
            format!("+{v:.0} to Armour"),
            true,
            14,
            ModFlags::empty(),
        )),
        (StatId::Armour, ModType::Inc)
            if matches!(category, ItemCategory::Armour | ItemCategory::OffHand) =>
        {
            Some(line(
                format!("{v:.0}% increased Armour"),
                true,
                12,
                ModFlags::empty(),
            ))
        }
        (StatId::Evasion, ModType::Base) => Some(line(
            format!("+{v:.0} to Evasion Rating"),
            true,
            14,
            ModFlags::empty(),
        )),
        (StatId::Evasion, ModType::Inc)
            if matches!(category, ItemCategory::Armour | ItemCategory::OffHand) =>
        {
            Some(line(
                format!("{v:.0}% increased Evasion Rating"),
                true,
                12,
                ModFlags::empty(),
            ))
        }
        (StatId::EnergyShield, ModType::Base) => Some(line(
            format!("+{v:.0} to maximum Energy Shield"),
            true,
            14,
            ModFlags::empty(),
        )),
        (StatId::EnergyShield, ModType::Inc)
            if matches!(category, ItemCategory::Armour | ItemCategory::OffHand) =>
        {
            Some(line(
                format!("{v:.0}% increased Energy Shield"),
                true,
                12,
                ModFlags::empty(),
            ))
        }
        (StatId::ArmourAndEvasion, ModType::Inc)
            if matches!(category, ItemCategory::Armour | ItemCategory::OffHand) =>
        {
            Some(line(
                format!("{v:.0}% increased Armour and Evasion"),
                true,
                15,
                ModFlags::empty(),
            ))
        }
        (StatId::ArmourAndEnergyShield, ModType::Inc)
            if matches!(category, ItemCategory::Armour | ItemCategory::OffHand) =>
        {
            Some(line(
                format!("{v:.0}% increased Armour and Energy Shield"),
                true,
                15,
                ModFlags::empty(),
            ))
        }
        (StatId::EvasionAndEnergyShield, ModType::Inc)
            if matches!(category, ItemCategory::Armour | ItemCategory::OffHand) =>
        {
            Some(line(
                format!("{v:.0}% increased Evasion and Energy Shield"),
                true,
                15,
                ModFlags::empty(),
            ))
        }
        (StatId::BlockChance, ModType::Base)
            if matches!(category, ItemCategory::Armour | ItemCategory::OffHand) =>
        {
            Some(line(
                format!("+{v:.0}% to Block chance"),
                false,
                14,
                ModFlags::empty(),
            ))
        }
        (StatId::PhysicalDamage, ModType::Inc) if flags.is_empty() => Some(line(
            format!("{v:.0}% increased Physical Damage"),
            true,
            22,
            ModFlags::empty(),
        )),
        (StatId::ProjectileSpeed, ModType::Inc) => Some(line(
            format!("{v:.0}% increased Projectile Speed"),
            true,
            14,
            ModFlags::empty(),
        )),
        (StatId::MovementSpeed, ModType::Inc) => Some(line(
            format!("{v:.0}% increased Movement Speed"),
            true,
            20,
            ModFlags::empty(),
        )),
        (StatId::DeflectionRating, ModType::Base) => Some(line(
            format!("+{v:.0} to Deflection Rating"),
            true,
            12,
            ModFlags::empty(),
        )),
        (StatId::DeflectionRating, ModType::Inc) => Some(line(
            format!("{v:.0}% increased Deflection Rating"),
            false,
            12,
            ModFlags::empty(),
        )),
        (StatId::Str, ModType::Base) => Some(line(
            format!("+{v:.0} to Strength"),
            false,
            10,
            ModFlags::empty(),
        )),
        (StatId::Dex, ModType::Base) => Some(line(
            format!("+{v:.0} to Dexterity"),
            false,
            10,
            ModFlags::empty(),
        )),
        (StatId::Int, ModType::Base) => Some(line(
            format!("+{v:.0} to Intelligence"),
            false,
            10,
            ModFlags::empty(),
        )),
        (StatId::FireResist, ModType::Base) => Some(line(
            format!("+{v:.0}% to Fire Resistance"),
            false,
            12,
            ModFlags::empty(),
        )),
        (StatId::ColdResist, ModType::Base) => Some(line(
            format!("+{v:.0}% to Cold Resistance"),
            false,
            12,
            ModFlags::empty(),
        )),
        (StatId::LightningResist, ModType::Base) => Some(line(
            format!("+{v:.0}% to Lightning Resistance"),
            false,
            12,
            ModFlags::empty(),
        )),
        (StatId::ChaosResist, ModType::Base) => Some(line(
            format!("+{v:.0}% to Chaos Resistance"),
            false,
            12,
            ModFlags::empty(),
        )),
        (StatId::FlaskChargesGained, ModType::Inc) => Some(line(
            format!("{v:.0}% increased Flask Charges gained"),
            false,
            11,
            ModFlags::empty(),
        )),
        (StatId::ManaFlaskChargesGained, ModType::Inc) => Some(line(
            format!("{v:.0}% increased Mana Flask Charges gained"),
            false,
            11,
            ModFlags::empty(),
        )),
        (StatId::Speed, ModType::Inc) if flags.contains(ModFlags::Spell) => Some(line(
            format!("{v:.0}% increased Cast Speed"),
            false,
            18,
            ModFlags::Spell,
        )),
        (StatId::Speed, ModType::Inc)
            if (category != ItemCategory::Weapon || flags.contains(ModFlags::Attack)) =>
        {
            Some(line(
                format!("{v:.0}% increased Attack Speed"),
                false,
                18,
                ModFlags::Attack,
            ))
        }
        (StatId::SpellDamage, ModType::Inc) if flags.is_empty() => {
            // PoB parses "% increased Spell Damage" as Damage/INC with the
            // Spell flag; the paired mod must match that exactly.
            Some(ExportModLine {
                text: format!("{v:.0}% increased Spell Damage"),
                is_prefix: true,
                priority: 16,
                mods: vec![simple_compiled(
                    StatId::Damage,
                    ModType::Inc,
                    v,
                    ModFlags::Spell,
                    0,
                )],
            })
        }
        (StatId::ElementalDamage, ModType::Inc) if flags.is_empty() => Some(line(
            format!("{v:.0}% increased Elemental Damage"),
            true,
            16,
            ModFlags::empty(),
        )),
        (StatId::FireDamage, ModType::Inc) if flags.is_empty() => Some(line(
            format!("{v:.0}% increased Fire Damage"),
            true,
            16,
            ModFlags::empty(),
        )),
        (StatId::ColdDamage, ModType::Inc) if flags.is_empty() => Some(line(
            format!("{v:.0}% increased Cold Damage"),
            true,
            16,
            ModFlags::empty(),
        )),
        (StatId::LightningDamage, ModType::Inc) if flags.is_empty() => Some(line(
            format!("{v:.0}% increased Lightning Damage"),
            true,
            16,
            ModFlags::empty(),
        )),
        (StatId::EnergyShieldRecharge, ModType::Inc) if flags.is_empty() => Some(line(
            format!("{v:.0}% increased Energy Shield Recharge Rate"),
            false,
            10,
            ModFlags::empty(),
        )),
        (StatId::FreezeBuildup, ModType::Inc) if flags.is_empty() => Some(line(
            format!("{v:.0}% increased Freeze Buildup"),
            false,
            10,
            ModFlags::empty(),
        )),
        (StatId::LifeRegen, ModType::Base) if flags.is_empty() => Some(line(
            format!("{v:.0} Life Regeneration per second"),
            false,
            10,
            ModFlags::empty(),
        )),
        (StatId::LootRarity, ModType::Inc) if flags.is_empty() => Some(line(
            format!("{v:.0}% increased Rarity of Items found"),
            false,
            6,
            ModFlags::empty(),
        )),
        (StatId::CritChance, ModType::Inc) => {
            if flags.contains(ModFlags::Attack) {
                Some(line(
                    format!("{v:.0}% increased Critical Hit Chance for Attacks"),
                    false,
                    16,
                    ModFlags::Attack,
                ))
            } else if flags.contains(ModFlags::Spell) {
                Some(line(
                    format!("{v:.0}% increased Critical Hit Chance for Spells"),
                    false,
                    16,
                    ModFlags::Spell,
                ))
            } else {
                Some(line(
                    format!("{v:.0}% increased Critical Hit Chance"),
                    false,
                    16,
                    ModFlags::empty(),
                ))
            }
        }
        (StatId::CritMultiplier, ModType::Inc) => {
            if flags.contains(ModFlags::Attack) {
                Some(line(
                    format!("{v:.0}% increased Critical Damage Bonus for Attack Damage"),
                    false,
                    16,
                    ModFlags::Attack,
                ))
            } else {
                Some(line(
                    format!("{v:.0}% increased Critical Damage Bonus"),
                    false,
                    16,
                    ModFlags::empty(),
                ))
            }
        }
        (StatId::CritMultiplier, ModType::Base) => Some(line(
            format!("+{v:.0}% to Critical Damage Bonus"),
            false,
            16,
            ModFlags::empty(),
        )),
        (StatId::Accuracy, ModType::Base) => Some(line(
            format!("+{v:.0} to Accuracy Rating"),
            false,
            12,
            ModFlags::empty(),
        )),
        (StatId::PoisonChance, ModType::Base) => Some(line(
            format!("{v:.0}% chance to Poison on Hit"),
            false,
            15,
            ModFlags::empty(),
        )),
        (StatId::ChaosDamage, ModType::Inc) => Some(line(
            format!("{v:.0}% increased Chaos Damage"),
            false,
            14,
            ModFlags::empty(),
        )),
        (StatId::Damage, ModType::Inc) if flags.is_empty() => Some(line(
            format!("{v:.0}% increased Damage"),
            false,
            14,
            ModFlags::empty(),
        )),
        (StatId::PierceChance, ModType::Base) => Some(line(
            format!("{v:.0}% chance to Pierce an Enemy"),
            false,
            13,
            ModFlags::empty(),
        )),
        (StatId::EvasionGainAsDeflection, ModType::Base) => Some(line(
            format!("Gain Deflection Rating equal to {v:.0}% of Evasion Rating"),
            false,
            11,
            ModFlags::empty(),
        )),
        (StatId::CharmLimit, ModType::Base) => Some(line(
            format!("Has {v:.0} Charm Slots"),
            false,
            10,
            ModFlags::empty(),
        )),
        (StatId::CharmChargesUsed, ModType::Inc) => {
            if v < 0.0 {
                Some(line(
                    format!("{:.0}% reduced Charm Charges used", v.abs()),
                    false,
                    10,
                    ModFlags::empty(),
                ))
            } else {
                Some(line(
                    format!("{v:.0}% increased Charm Charges used"),
                    false,
                    10,
                    ModFlags::empty(),
                ))
            }
        }
        (StatId::FlaskLifeRecoveryRate, ModType::Inc) => Some(line(
            format!("{v:.0}% increased Life Flask Recovery Rate"),
            false,
            11,
            ModFlags::empty(),
        )),
        _ => None,
    }
}

/// Order rendered lines prefixes-first by priority.
///
/// Deliberately does NOT truncate to 3 lines per side: PoB2's rare limit is
/// 3 *affixes* per side, and multi-stat hybrid affixes (e.g. Fire and Chaos
/// Resistance) legitimately render as several lines. The optimizer tracks
/// affix counts directly, so its items are legal by construction; truncating
/// lines here silently dropped hybrid-affix lines (and misclassified stats
/// such as Accuracy), breaking zero-drift export parity.
fn enforce_affix_limits(lines: Vec<ExportModLine>) -> Vec<ExportModLine> {
    let mut prefixes = Vec::new();
    let mut suffixes = Vec::new();
    for line in lines {
        if line.is_prefix {
            prefixes.push(line);
        } else {
            suffixes.push(line);
        }
    }
    prefixes.sort_by_key(|line| std::cmp::Reverse(line.priority));
    suffixes.sort_by_key(|line| std::cmp::Reverse(line.priority));
    prefixes.extend(suffixes);
    prefixes
}

#[allow(clippy::too_many_arguments)]
fn assemble_item(
    ir: &GameIr,
    base: &BaseItemIr,
    level: u32,
    quality: u32,
    catalyst: CatalystQuality,
    sockets: usize,
    runes: &[&str],
    lines: &[ExportModLine],
    category: ItemCategory,
    id: u32,
    slot_name: &str,
) -> (ItemSpec, ParsedItem) {
    let mut mod_lines = Vec::with_capacity(lines.len());
    let mut parsed = ParsedItem::new(base.name.clone());
    parsed.item_type = base.item_type.clone();
    parsed.required_level = base.req_level;
    parsed.req_strength = base.req_str;
    parsed.req_dexterity = base.req_dex;
    parsed.req_intelligence = base.req_int;
    parsed.quality = u8::try_from(quality).unwrap_or(20);
    parsed.skip_base_implicits = true;

    // Render base implicits explicitly: PoB2 auto-applies them only when no
    // Implicits section is present, and paired items skip them — emitting
    // the section keeps candidate, paired, and oracle in agreement.
    let implicit_mods: Vec<CompiledMod> = ir
        .mods
        .get(
            base.implicit_mod_offset as usize
                ..base.implicit_mod_offset as usize + base.implicit_mod_len as usize,
        )
        .map(<[CompiledMod]>::to_vec)
        .unwrap_or_default();
    let implicit_lines: Vec<ExportModLine> = if implicit_mods.is_empty() {
        Vec::new()
    } else {
        let mut tmp = ParsedItem::new(base.name.clone());
        tmp.global_mods = implicit_mods.clone();
        let translated = translate_item_mods(ir, Some(&tmp), category);
        let covered: usize = translated.iter().map(|l| l.mods.len()).sum();
        if covered == implicit_mods.len() {
            translated
        } else {
            Vec::new()
        }
    };
    let implicit_texts: Vec<String> = implicit_lines.iter().map(|l| l.text.clone()).collect();
    for line in &implicit_lines {
        add_parsed_mods(&mut parsed, &line.mods, category);
    }

    let catalyst_descriptor = match catalyst.kind {
        CatalystKind::Flesh => Some(("Life", "life")),
        CatalystKind::Neural => Some(("Mana", "mana")),
        CatalystKind::Carapace => Some(("Defence", "defences")),
        CatalystKind::Physical => Some(("Physical", "physical")),
        CatalystKind::Fire => Some(("Fire", "fire")),
        CatalystKind::Cold => Some(("Cold", "cold")),
        CatalystKind::Lightning => Some(("Lightning", "lightning")),
        CatalystKind::Chaos => Some(("Chaos", "chaos")),
        CatalystKind::Attack => Some(("Attack", "attack")),
        CatalystKind::Caster => Some(("Caster", "caster")),
        CatalystKind::Speed => Some(("Speed", "speed")),
        CatalystKind::Attribute => Some(("Attribute", "attribute")),
        CatalystKind::None | CatalystKind::All => None,
    };
    let catalyst_header = catalyst_descriptor
        .filter(|_| catalyst.effective_quality() > 0)
        .map(|(descriptor, tag)| {
            parsed.catalyst = catalyst;
            (
                format!(
                    "Quality ({descriptor} Modifiers): +{}%\n",
                    catalyst.effective_quality()
                ),
                tag,
            )
        });
    let mut prefixes = 0_u8;
    let mut suffixes = 0_u8;
    for line in lines {
        let text = match &catalyst_header {
            Some((_, tag))
                if !line.mods.is_empty()
                    && line.mods.iter().all(|modifier| {
                        catalyst.kind.matches_stat(modifier.stat_id().as_str())
                    }) =>
            {
                format!("{{tags:{tag}}}{}", line.text)
            }
            _ => line.text.clone(),
        };
        mod_lines.push(text);
        if line.is_prefix {
            prefixes = prefixes.saturating_add(1);
        } else {
            suffixes = suffixes.saturating_add(1);
        }
        add_parsed_mods(&mut parsed, &line.mods, category);
    }
    parsed.prefix_count = prefixes.min(3);
    parsed.suffix_count = suffixes.min(3);

    for &rune in runes {
        parsed.runes.push(RuneSocket::new(rune));
    }

    let text = format_item_text(
        &format!("{slot_name} of the Forge"),
        &base.name,
        u32::from(base.req_level).max(level),
        catalyst_header
            .map_or_else(
                || {
                    if quality > 0 {
                        format!("Quality: {quality}\n")
                    } else {
                        String::new()
                    }
                },
                |(header, _)| header,
            )
            .as_str(),
        sockets,
        runes,
        &implicit_texts,
        &mod_lines,
    );

    (
        ItemSpec {
            id,
            raw: text,
            slot: Some(slot_name.to_string()),
        },
        parsed,
    )
}

#[allow(clippy::too_many_arguments)]
fn format_item_text(
    name: &str,
    base: &str,
    item_level: u32,
    quality_line: &str,
    sockets: usize,
    runes: &[&str],
    implicits: &[String],
    mods: &[String],
) -> String {
    let mut raw = format!("Rarity: RARE\n{name}\n{base}\n--------\nItem Level: {item_level}\n");
    raw.push_str(quality_line);
    if sockets > 0 {
        let sockets_line = std::iter::repeat_n("S", sockets)
            .collect::<Vec<_>>()
            .join(" ");
        raw.push_str(&format!("Sockets: {sockets_line}\n"));
        for index in 0..sockets {
            let rune = runes.get(index).copied().unwrap_or("None");
            raw.push_str(&format!("Rune: {rune}\n"));
        }
    }
    if !implicits.is_empty() {
        raw.push_str(&format!("Implicits: {}\n", implicits.len()));
        for implicit in implicits {
            raw.push_str(implicit);
            raw.push('\n');
        }
    }
    raw.push_str("--------\n");
    for modifier in mods {
        raw.push_str(modifier);
        raw.push('\n');
    }
    raw
}

fn add_parsed_mods(parsed: &mut ParsedItem, mods: &[CompiledMod], category: ItemCategory) {
    for &compiled in mods {
        let stat = compiled.stat_id();
        let local = match category {
            ItemCategory::Weapon => pob_calc::weapon::is_local_weapon_mod(stat.as_str(), &compiled),
            ItemCategory::Armour | ItemCategory::OffHand => {
                pob_calc::weapon::is_local_armour_stat(stat.as_str())
            }
            ItemCategory::Jewellery => false,
        };
        if local {
            parsed.local_mods.push(compiled);
        } else {
            parsed.global_mods.push(compiled);
        }
    }
}

fn set_equipment_slot(equipment: &mut EquipmentSet, slot: ItemSlot, item: ParsedItem) {
    *slot_mut(equipment, slot) = Some(item);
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
