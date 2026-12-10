//! Block Coordinate Descent (BCD) alternating:
//! 1. Graph-Aware Simulated Annealing on the contracted passive tree (`evaluate_tree_delta`).
//! 2. Bounded Affix, Unique, Synergy-Pair, Catalyst, Rune, and Suffix-Pool knapsack.
//! 3. Pruned exhaustive sweep over candidate support gems.

use std::cmp::Ordering;

use pob_calc::{
    ActiveSkillInput, ArmourBaseStats, CalcBuildInput, CalcEngine, CalcOutput, CatalystKind,
    CatalystQuality, CharmInput, CompiledMod, EquipmentSet, FlaskInput, FlaskKind, ItemSlot,
    KeywordFlags, ModFlags, ModType, ParsedItem, PersistentSpiritSkill, QuestRewards, RuneSocket,
    ScratchEval, StatId, SupportGemInput, WeaponBaseStats,
};
use pob_ir::schema::{BaseItemIr, GameIr, SkillIr};
use pob_ir::{DisconnectedAllocations, HighwayAttributePool, PassiveNodeType, Tag};
use pob_sim::{EarnedSources, SimConfig};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rustc_hash::FxHashSet;

use crate::affix_pool::{AffixPick, pick_affixes, route_affix_mods, slot_pool};
use crate::contract::ContractedTree;
use crate::objective::{evaluate_candidate, fast_scalar_score_from_calc};
use crate::prune::PrunedSearchSpace;
use crate::suffix_pool::{
    compute_suffix_tax, materialize_legal_suffixes, solve_highway_attributes,
};
use crate::synergy::{SynergyPiece, atomic_pair_mutation};
use crate::types::{
    CandidateBuild, DefenseAxis, EvaluatedCandidate, JewelRadiusMod, NicheKey, OffenseAxis,
    OptimizerConfig, ProgressionStage, StageBudget, SuffixPoolTax, SynergyPair,
};

const MAX_SUPPORT_COMBO_EVALS: usize = 16;

/// Output of running Block Coordinate Descent for one `(NicheKey, ProgressionStage)` pair.
#[derive(Debug, Clone)]
pub struct BcdOutcome {
    pub best: EvaluatedCandidate,
    pub cycle_snapshots: Vec<EvaluatedCandidate>,
    pub evaluations_performed: u64,
}

/// Run `config.bcd_cycles` cycles of Block Coordinate Descent for `(niche, stage)`.
#[allow(clippy::too_many_arguments)]
pub fn run_bcd(
    ir: &GameIr,
    niche: &NicheKey,
    stage: ProgressionStage,
    pruned: &PrunedSearchSpace,
    synergy_pairs: &[SynergyPair],
    synergy_pieces: &[SynergyPiece],
    config: &OptimizerConfig,
    rng: &mut ChaCha8Rng,
) -> BcdOutcome {
    let budget = StageBudget::for_stage(stage);
    let (class_id, class_start) = resolve_class_for_niche(ir, niche);
    let jewel_radii = discover_jewel_radii(ir, class_start, &budget);
    let contracted = ContractedTree::build(
        ir,
        class_start,
        niche,
        config.max_terminals.max(16),
        &jewel_radii,
    );
    run_bcd_with_tree(
        ir,
        niche,
        stage,
        class_id,
        class_start,
        &jewel_radii,
        &contracted,
        pruned,
        synergy_pairs,
        synergy_pieces,
        config,
        rng,
    )
}

/// Run `config.bcd_cycles` cycles of Block Coordinate Descent using a
/// pre-built [`ContractedTree`] (shared across skills/stages to avoid
/// redundant all-pairs Dijkstra precomputation).
#[allow(clippy::too_many_arguments)]
pub fn run_bcd_with_tree(
    ir: &GameIr,
    niche: &NicheKey,
    stage: ProgressionStage,
    class_id: u32,
    class_start: u32,
    jewel_radii: &[JewelRadiusMod],
    contracted: &ContractedTree,
    pruned: &PrunedSearchSpace,
    synergy_pairs: &[SynergyPair],
    synergy_pieces: &[SynergyPiece],
    config: &OptimizerConfig,
    rng: &mut ChaCha8Rng,
) -> BcdOutcome {
    let budget = StageBudget::for_stage(stage);
    let sim_cfg = SimConfig {
        seed: config.seed,
        shadow_overlay: config.shadow_overlay.clone(),
        ..SimConfig::default()
    };

    let (mut candidate, mut selected_terminals) = build_initial_candidate(
        ir,
        niche,
        &budget,
        class_id,
        class_start,
        contracted,
        jewel_radii,
        pruned,
    );

    let engine = CalcEngine::new();
    let mut scratch = ScratchEval::new();
    let mut evals = 0_u64;

    let cycles = config.bcd_cycles.max(1);
    for cycle in 0..cycles {
        // Block 1: Freeze gear/supports -> Graph-Aware SA over contracted passive tree.
        let b1_evals = optimize_tree_sa(
            ir,
            &engine,
            contracted,
            &budget,
            &mut candidate,
            &mut selected_terminals,
            config.sa_iterations_per_cycle.max(10),
            &mut scratch,
            rng,
        );
        evals += b1_evals;

        // Block 2: Freeze tree/supports -> Bounded affix, unique, catalyst, rune & suffix-tax knapsack.
        let b2_evals = optimize_gear_knapsack(
            ir,
            &engine,
            &budget,
            pruned,
            synergy_pairs,
            synergy_pieces,
            &mut candidate,
            &mut scratch,
            cycle,
            rng,
        );
        evals += b2_evals;

        // Block 3: Freeze tree/gear -> Pruned exhaustive sweep over candidate supports.
        let b3_evals = optimize_supports_sweep(
            ir,
            &engine,
            &budget,
            pruned,
            config.top_support_candidates,
            cycle,
            &mut candidate,
            &mut scratch,
        );
        evals += b3_evals;
    }

    if stage != ProgressionStage::Early && !ir.skills.is_empty() {
        evals += optimize_auxiliary_skills(ir, &engine, &budget, &mut candidate, &mut scratch);
    }
    let summary = evaluate_candidate(ir, &engine, &candidate, &budget, &sim_cfg, &mut scratch);
    evals += 1;
    let best = EvaluatedCandidate {
        candidate,
        eval: summary,
    };

    BcdOutcome {
        cycle_snapshots: vec![best.clone()],
        best,
        evaluations_performed: evals,
    }
}

#[allow(dead_code)]
fn _compare_eval_cand(a: &EvaluatedCandidate, b: &EvaluatedCandidate) -> Ordering {
    match (a.eval.feasible, b.eval.feasible) {
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => a
            .eval
            .scalar_score
            .partial_cmp(&b.eval.scalar_score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| b.candidate.id.cmp(&a.candidate.id)),
    }
}

/// Resolve the PoB2 `(class_id, start_node_id)` for a niche dynamically from `ir.passive_graph.classes`.
#[must_use]
pub fn resolve_class_for_niche(ir: &GameIr, niche: &NicheKey) -> (u32, u32) {
    if niche.class_id != 0
        && let Some(class) = ir
            .passive_graph
            .classes
            .iter()
            .find(|c| c.class_id == niche.class_id)
    {
        return (class.class_id, class.start_node_id);
    }

    let is_shadow_quad = |name: &str| matches!(name, "Monk" | "Ranger" | "Huntress" | "Shadow");
    if niche.ascendancy_id != 0 {
        for class in ir
            .passive_graph
            .classes
            .iter()
            .filter(|c| is_shadow_quad(&c.name))
        {
            if class
                .ascendancies
                .iter()
                .any(|asc| u32::from(asc.ascend_id) == niche.ascendancy_id)
            {
                return (class.class_id, class.start_node_id);
            }
        }
    }
    for preferred in ["Monk", "Ranger", "Huntress", "Shadow"] {
        if let Some(class) = ir
            .passive_graph
            .classes
            .iter()
            .find(|c| c.name == preferred)
        {
            return (class.class_id, class.start_node_id);
        }
    }
    ir.passive_graph
        .classes
        .first()
        .map_or((0, 0), |c| (c.class_id, c.start_node_id))
}

/// Discover nearby jewel socket radius modifiers when allowed by the stage budget.
#[must_use]
pub fn discover_jewel_radii(
    ir: &GameIr,
    class_start: u32,
    budget: &StageBudget,
) -> Vec<JewelRadiusMod> {
    if !budget.allow_jewel_radius {
        return Vec::new();
    }
    let Some(start) = ir.passive_graph.node(class_start) else {
        return Vec::new();
    };
    let mut sockets: Vec<(f64, u32)> = ir
        .passive_graph
        .nodes
        .iter()
        .filter(|n| n.node_type == PassiveNodeType::JewelSocket)
        .map(|n| {
            let dx = f64::from(n.x - start.x);
            let dy = f64::from(n.y - start.y);
            (dx * dx + dy * dy, n.id)
        })
        .collect();
    sockets.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    sockets
        .into_iter()
        .take(2)
        .enumerate()
        .map(|(idx, (_, socket_node_id))| JewelRadiusMod {
            socket_node_id,
            radius: 1200.0,
            label: if idx == 0 {
                "Against the Darkness".to_string()
            } else {
                "Time-Lost Diamond".to_string()
            },
            small_node_bonus_pct: 12.0,
            notable_bonus_pct: 25.0,
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn build_initial_candidate(
    ir: &GameIr,
    niche: &NicheKey,
    budget: &StageBudget,
    class_id: u32,
    class_start: u32,
    contracted: &ContractedTree,
    jewel_radii: &[JewelRadiusMod],
    pruned: &PrunedSearchSpace,
) -> (CandidateBuild, Vec<usize>) {
    let stage = budget.stage;
    let level = stage.level();
    let max_points = stage.max_passive_points();
    let gem_quality = stage_gem_quality(stage);

    let ascendancy_nodes = crate::contract::select_best_ascendancy_nodes(
        ir,
        class_id,
        niche.ascendancy_id,
        niche,
        max_ascendancy_points(stage),
    );

    let initial_term_count = match stage {
        ProgressionStage::Early => 4,
        ProgressionStage::Mid => 10,
        ProgressionStage::Late => 34,
    };
    let selected_terminals: Vec<usize> = (1..contracted.terminals.len())
        .take(initial_term_count)
        .collect();
    let connected_nodes = contracted.materialize_connected_tree(&selected_terminals, max_points);
    let shared_nodes = connected_nodes;
    let ws1_nodes = Vec::new();
    let ws2_nodes = Vec::new();

    let highway_nodes = collect_highway_nodes(ir, &shared_nodes, &ws1_nodes, &ws2_nodes);
    let highway_pool = solve_highway_attributes(&highway_nodes, 10.0, 40.0, 20.0);

    let skill_ir = find_active_skill(ir, &niche.main_skill);
    let main_skill_name = skill_ir
        .map(|s| s.name.clone())
        .unwrap_or_else(|| niche.main_skill.clone());
    let gem_level = clamp_skill_level_for_char(skill_ir, stage.gem_level(), level);

    let initial_supports: Vec<SupportGemInput> = pruned
        .candidate_supports
        .iter()
        .take(stage.max_support_count().min(2))
        .map(|id| {
            let lvl = clamp_skill_level_for_char(find_any_skill(ir, id), gem_level, level);
            let mut sup = SupportGemInput::new(id, lvl);
            sup.quality = gem_quality;
            sup
        })
        .collect();
    let support_names: Vec<String> = initial_supports
        .iter()
        .map(|s| s.skill_id.clone())
        .collect();

    let (weapon_type, offhand_type) = choose_weapon_types(skill_ir, niche);
    let skill_tag = skill_gem_level_tag(skill_ir, weapon_type, niche);
    let (weapon1, weapon_base_name) = if weapon_type == "None" {
        (None, "Unarmed".to_string())
    } else {
        let weapon_base = pick_best_base(ir, weapon_type, level, true, niche.defense);
        let name = weapon_base
            .map(|b| b.name.clone())
            .unwrap_or_else(|| format!("Rare {weapon_type}"));
        (
            Some(build_weapon_item(
                ir,
                weapon_base,
                weapon_type,
                skill_tag,
                niche,
                budget,
            )),
            name,
        )
    };

    let weapon2 = offhand_type.map(|off_type| {
        let off_base = pick_best_base(ir, off_type, level, false, niche.defense);
        build_offhand_item(ir, off_base, off_type, niche, budget)
    });
    let mut equipment = EquipmentSet {
        weapon1,
        weapon2,
        helmet: Some(build_armour_item(
            ir,
            pick_best_base(ir, "Helmet", level, false, niche.defense),
            "Helmet",
            skill_tag,
            niche,
            budget,
            1,
        )),
        body_armour: Some(build_armour_item(
            ir,
            pick_best_base(ir, "Body Armour", level, false, niche.defense),
            "Body Armour",
            skill_tag,
            niche,
            budget,
            2,
        )),
        gloves: Some(build_armour_item(
            ir,
            pick_best_base(ir, "Gloves", level, false, niche.defense),
            "Gloves",
            skill_tag,
            niche,
            budget,
            1,
        )),
        boots: Some(build_armour_item(
            ir,
            pick_best_base(ir, "Boots", level, false, niche.defense),
            "Boots",
            skill_tag,
            niche,
            budget,
            1,
        )),
        amulet: Some(build_jewellery_item(
            ir,
            pick_best_base(ir, "Amulet", level, false, niche.defense),
            "Amulet",
            skill_tag,
            niche,
            budget,
        )),
        ring1: Some(build_jewellery_item(
            ir,
            pick_best_base(ir, "Ring", level, false, niche.defense),
            "Ring",
            skill_tag,
            niche,
            budget,
        )),
        ring2: Some(build_jewellery_item(
            ir,
            pick_best_base(ir, "Ring", level, false, niche.defense),
            "Ring",
            skill_tag,
            niche,
            budget,
        )),
        belt: Some(build_jewellery_item(
            ir,
            pick_best_base(ir, "Belt", level, false, niche.defense),
            "Belt",
            skill_tag,
            niche,
            budget,
        )),
        ..EquipmentSet::default()
    };

    // Replace synthetic template mods with real per-slot IR affix picks
    // (3P/3S, group-exclusive, export-renderable) on every slot.
    let affix_picks = apply_initial_affixes(ir, &mut equipment, niche, budget, pruned);

    let earned_sources = EarnedSources::default();
    let earned_conditions = pob_calc::EarnedConditions::new();

    let disconnected = DisconnectedAllocations::default();

    let flasks = default_flasks(stage, niche.defense);
    let charms = default_charms(stage);
    let persistent_spirit_skills = if stage == ProgressionStage::Early || !ir.skills.is_empty() {
        Vec::new()
    } else {
        default_spirit_skills(niche, stage)
    };

    // Secondary skill parts (e.g. Snipe's Explosion) are damage components of
    // the main part, not standalone main parts: PoB2 evaluates the selected
    // part's own base multipliers and channel timing only for part 1, so the
    // optimizer keeps the main part and relies on hit-time modeling for cost.
    let main_stat_set_idx = 0_usize;

    let mut calc_input = CalcBuildInput {
        level,
        class_id,
        ascendancy_id: niche.ascendancy_id,
        shared_nodes: shared_nodes.clone(),
        weapon_set1_nodes: ws1_nodes.clone(),
        weapon_set2_nodes: ws2_nodes.clone(),
        ascendancy_nodes: ascendancy_nodes.clone(),
        attribute_pool: highway_pool.clone(),
        disconnected_allocations: disconnected.clone(),
        active_weapon_set: 1,
        items: equipment,
        charms,
        flasks,
        jewels: Vec::new(),
        persistent_spirit_skills,
        main_skill: ActiveSkillInput {
            skill_id: niche.main_skill.clone(),
            level: gem_level,
            quality: gem_quality,
            stat_set_idx: main_stat_set_idx,
            dual_wield_mode: pob_calc::DualWieldMode::Alternating,
            source: pob_ir::GrantedSkillSource::UncutGem,
            supports: initial_supports,
        },
        auxiliary_skills: Vec::new(),
        enemy_config: Default::default(),
        quest_rewards: QuestRewards::campaign(),
        earned_conditions,
    };

    // Bow/projectile builds fight at range: distance-sensitive ramp mods
    // (e.g. Close Combat II, full bonus only within ~1m) must not be assumed
    // at melee range. IR tags are lowercase, so compare case-insensitively
    // (this also covers thrown Concoctions, which are projectiles).
    let is_ranged = skill_ir.is_some_and(|s| {
        s.tags.iter().any(|t| {
            t.eq_ignore_ascii_case("projectile") || t.eq_ignore_ascii_case("bow")
        }) || s.weapon_types.iter().any(|w| w.eq_ignore_ascii_case("Bow"))
    });
    if is_ranged {
        calc_input.enemy_config.enemy_distance = 45.0;
    }

    let _ = class_start;
    let id = format!(
        "{:?}-{}-{:?}-{:?}-c{}-asc{}",
        stage, niche.main_skill, niche.offense, niche.defense, class_id, niche.ascendancy_id
    );

    let mut candidate = CandidateBuild {
        id,
        stage,
        niche: niche.clone(),
        class_id,
        ascendancy_id: niche.ascendancy_id,
        level,
        main_skill_id: niche.main_skill.clone(),
        main_skill_name,
        support_names,
        shared_nodes,
        weapon_set1_nodes: ws1_nodes,
        weapon_set2_nodes: ws2_nodes,
        ascendancy_nodes,
        auxiliary_skill_names: Vec::new(),
        disconnected,
        highway_pool,
        jewel_radii: jewel_radii.to_vec(),
        affix_picks,
        unique_names: Vec::new(),
        weapon_base: weapon_base_name,
        suffix_tax: SuffixPoolTax::default(),
        earned_sources,
        calc_input,
    };

    // Ensure initial gear satisfies suffix tax, resists, and auxiliary skills immediately.
    let engine = CalcEngine::new();
    let mut scratch = ScratchEval::new();
    let suffix_tax = rebalance_suffix_pool(
        ir,
        &engine,
        &mut candidate.calc_input,
        &candidate.affix_picks,
        budget,
        &mut scratch,
    );
    candidate.suffix_tax = suffix_tax;
    candidate.highway_pool = candidate.calc_input.attribute_pool.clone();
    if stage != ProgressionStage::Early && !ir.skills.is_empty() {
        optimize_auxiliary_skills(ir, &engine, budget, &mut candidate, &mut scratch);
    }
    sync_earned_conditions(ir, &mut candidate);

    (candidate, selected_terminals)
}

fn base_sub_type(ir: &GameIr, item: &ParsedItem) -> String {
    ir.bases
        .iter()
        .find(|b| b.name.eq_ignore_ascii_case(&item.base_name))
        .map_or_else(|| item.item_type.clone(), |b| b.sub_type.clone())
}

/// Replace template mods on every equipped slot with real per-slot IR affix
/// picks (group-exclusive, <= 3P/<= 3S, export-renderable).
fn apply_initial_affixes(
    ir: &GameIr,
    equipment: &mut EquipmentSet,
    niche: &NicheKey,
    budget: &StageBudget,
    pruned: &PrunedSearchSpace,
) -> Vec<AffixPick> {
    let _ = budget;
    let mut picks = Vec::new();
    for slot in [
        ItemSlot::Weapon1,
        ItemSlot::Weapon2,
        ItemSlot::Helmet,
        ItemSlot::BodyArmour,
        ItemSlot::Gloves,
        ItemSlot::Boots,
        ItemSlot::Amulet,
        ItemSlot::Ring1,
        ItemSlot::Ring2,
        ItemSlot::Belt,
    ] {
        let sub_type = match slot_mut(equipment, slot).as_ref() {
            Some(item) if !item.is_unique => base_sub_type(ir, item),
            _ => continue,
        };
        let item = slot_mut(equipment, slot).as_mut().expect("checked above");
        let pool = slot_pool(
            ir,
            &pruned.candidate_affix_indices,
            slot,
            &item.item_type.clone(),
            &sub_type,
            is_two_hand_weapon(&item.item_type),
            niche,
        );
        // Reserve one suffix slot per item for the defensive suffix tax
        // (resists/chaos/attributes); offensive suffixes are topped up by
        // `fill_remaining_offensive_suffixes` after the tax is placed.
        let chosen = pick_affixes(ir, &pool, 3, 2);
        if chosen.is_empty() {
            continue;
        }
        let mut local = Vec::new();
        let mut globals = Vec::new();
        let mut prefixes = 0_u8;
        let mut suffixes = 0_u8;
        for &idx in &chosen {
            route_affix_mods(ir, slot, &item.item_type.clone(), idx, &mut local, &mut globals);
            match ir.affixes[idx].affix_type.as_str() {
                "Prefix" => prefixes = prefixes.saturating_add(1),
                _ => suffixes = suffixes.saturating_add(1),
            }
            picks.push(AffixPick {
                slot,
                affix_index: idx,
            });
        }
        item.local_mods = local;
        item.global_mods = globals;
        item.prefix_count = prefixes;
        item.suffix_count = suffixes;
    }
    picks
}

fn default_flasks(stage: ProgressionStage, defense: DefenseAxis) -> Vec<FlaskInput> {
    let (life_rec, mana_rec) = match stage {
        ProgressionStage::Early => (220.0, 120.0),
        ProgressionStage::Mid => (650.0, 320.0),
        ProgressionStage::Late => (1050.0, 480.0),
    };
    let mut flasks = vec![FlaskInput {
        name: "Ultimate Mana Flask".to_string(),
        kind: FlaskKind::Mana,
        active: true,
        recovery_amount: mana_rec,
        duration_s: 3.5,
        instant_fraction: 0.25,
        // Ultimate Mana Flask: 80 max charges, 10 per use; passive generation
        // 0.15/s base (scales with stage flask quality/tree belt mods in calc).
        max_charges: 80.0,
        charges_per_use: 10.0,
        charges_per_s: 0.15,
        mods: vec![],
    }];
    if defense != DefenseAxis::Ci {
        flasks.push(FlaskInput {
            name: "Ultimate Life Flask".to_string(),
            kind: FlaskKind::Life,
            active: true,
            recovery_amount: life_rec,
            duration_s: 3.5,
            instant_fraction: 0.25,
            max_charges: 50.0,
            charges_per_use: 10.0,
            charges_per_s: 0.0,
            mods: vec![],
        });
    }
    flasks
}

fn default_charms(stage: ProgressionStage) -> Vec<CharmInput> {
    let res_val = match stage {
        ProgressionStage::Early => 10.0,
        ProgressionStage::Mid => 15.0,
        ProgressionStage::Late => 20.0,
    };
    vec![CharmInput {
        name: "Thawing Charm".to_string(),
        active: true,
        mods: vec![cmod(StatId::ColdResist, ModType::Base, res_val)],
        charges_used: 40,
        max_charges: 80,
        duration_s: 3.0,
    }]
}

fn default_spirit_skills(niche: &NicheKey, stage: ProgressionStage) -> Vec<PersistentSpiritSkill> {
    if stage == ProgressionStage::Early {
        return Vec::new();
    }
    let mut skills = Vec::new();
    match niche.defense {
        DefenseAxis::EvasionEs | DefenseAxis::Ci => {
            skills.push(PersistentSpiritSkill {
                skill_id: "Ghost Dance".to_string(),
                spirit_cost: 30.0,
                active_in_ws1: true,
                active_in_ws2: true,
                mods: vec![
                    cmod(StatId::Evasion, ModType::Inc, 20.0),
                    cmod(StatId::EnergyShieldRecharge, ModType::Inc, 20.0),
                ],
            });
        }
        DefenseAxis::LifeEvasion => {
            skills.push(PersistentSpiritSkill {
                skill_id: "Wind Dancer".to_string(),
                spirit_cost: 30.0,
                active_in_ws1: true,
                active_in_ws2: true,
                mods: vec![cmod(StatId::Evasion, ModType::More, 15.0)],
            });
        }
    }
    if stage == ProgressionStage::Late {
        skills.push(PersistentSpiritSkill {
            skill_id: "Combat Precision".to_string(),
            spirit_cost: 30.0,
            active_in_ws1: true,
            active_in_ws2: false,
            mods: vec![
                cmod(StatId::CritChance, ModType::Inc, 30.0),
                cmod(StatId::Accuracy, ModType::Inc, 25.0),
            ],
        });
    }
    skills
}

/// Block 1: Graph-Aware Simulated Annealing over `ContractedTree`.
#[allow(clippy::too_many_arguments)]
fn optimize_tree_sa(
    ir: &GameIr,
    engine: &CalcEngine,
    contracted: &ContractedTree,
    budget: &StageBudget,
    candidate: &mut CandidateBuild,
    selected_terminals: &mut Vec<usize>,
    iterations: usize,
    scratch: &mut ScratchEval,
    rng: &mut ChaCha8Rng,
) -> u64 {
    let mut evals = 0_u64;
    let max_points = budget.stage.max_passive_points();

    // Freeze gear and supports in an empty-tree snapshot so every SA proposal
    // evaluates via zero-allocation `evaluate_tree_delta` with `removed_mods = &[]`.
    let mut snapshot_input = candidate.calc_input.clone();
    snapshot_input.shared_nodes.clear();
    snapshot_input.weapon_set1_nodes.clear();
    snapshot_input.weapon_set2_nodes.clear();
    snapshot_input.disconnected_allocations = DisconnectedAllocations::default();
    snapshot_input.attribute_pool = HighwayAttributePool::default();
    let snapshot = engine.prepare_snapshot(ir, &snapshot_input);

    let mut current_nodes = contracted.materialize_connected_tree(selected_terminals, max_points);
    let mut added_mods = Vec::with_capacity(256);

    let (mut current_score, _) = eval_tree_delta_with_mods(
        ir,
        engine,
        &snapshot,
        &current_nodes,
        &candidate.disconnected,
        candidate.niche.defense,
        budget,
        &mut added_mods,
        scratch,
    );
    evals += 1;

    let mut best_terminals = selected_terminals.clone();
    let mut best_nodes = current_nodes.clone();
    let mut best_score = current_score;

    for iter in 0..iterations {
        let progress = (iter as f64) / (iterations.max(1) as f64);
        let temp = (2.0 * (0.02_f64).powf(progress)).max(0.03);

        let (prop_terms, prop_nodes) =
            contracted.mutate_tree_terminals(rng, selected_terminals, max_points);
        let (prop_score, _) = eval_tree_delta_with_mods(
            ir,
            engine,
            &snapshot,
            &prop_nodes,
            &candidate.disconnected,
            candidate.niche.defense,
            budget,
            &mut added_mods,
            scratch,
        );
        evals += 1;

        let delta = prop_score - current_score;
        let accept = delta >= 0.0 || rng.r#gen::<f64>() < (delta / temp).exp();
        if accept {
            *selected_terminals = prop_terms;
            current_nodes = prop_nodes;
            current_score = prop_score;
            if current_score > best_score {
                best_score = current_score;
                best_terminals = selected_terminals.clone();
                best_nodes = current_nodes.clone();
            }
        }
    }

    *selected_terminals = best_terminals;

    // Optional 0-cost Anoint optimization (disconnected Notable).
    if budget.allow_anoint {
        let best_set: FxHashSet<u32> = best_nodes.iter().copied().collect();
        let mut best_anoint = candidate
            .disconnected
            .anoints
            .first()
            .copied()
            .filter(|a| !best_set.contains(a));
        let mut best_anoint_score = best_score;

        let mut tested = 0_usize;
        for &node_id in &contracted.terminals {
            if best_set.contains(&node_id) {
                continue;
            }
            let Some(node) = ir.passive_graph.node(node_id) else {
                continue;
            };
            if node.node_type != PassiveNodeType::Notable || node.ascendancy_id.is_some() {
                continue;
            }
            let mut trial_disc = candidate.disconnected.clone();
            trial_disc.anoints = vec![node_id];
            let (score, _) = eval_tree_delta_with_mods(
                ir,
                engine,
                &snapshot,
                &best_nodes,
                &trial_disc,
                candidate.niche.defense,
                budget,
                &mut added_mods,
                scratch,
            );
            evals += 1;
            if score > best_anoint_score {
                best_anoint_score = score;
                best_anoint = Some(node_id);
            }
            tested += 1;
            if tested >= 10 {
                break;
            }
        }
        candidate.disconnected.anoints = best_anoint.into_iter().collect();
    } else {
        candidate.disconnected.anoints.clear();
    }

    // Alternate passive allocations are useful only if the build equips a swap.
    let (shared_nodes, ws1_nodes, ws2_nodes) = if candidate.calc_input.items.weapon1_swap.is_some()
        || candidate.calc_input.items.weapon2_swap.is_some()
    {
        split_terminals_for_weapon_sets(
            ir,
            contracted,
            &best_nodes,
            selected_terminals,
            budget.stage.max_weapon_set_points(),
        )
    } else {
        (best_nodes.clone(), Vec::new(), Vec::new())
    };

    // Solve flexible +5 STR/DEX/INT highway attribute pool from allocated attribute nodes.
    let (_, pre_attr_calc) = eval_tree_delta_with_mods(
        ir,
        engine,
        &snapshot,
        &best_nodes,
        &candidate.disconnected,
        candidate.niche.defense,
        budget,
        &mut added_mods,
        scratch,
    );
    evals += 1;
    let avail_highway = collect_highway_nodes(ir, &shared_nodes, &ws1_nodes, &ws2_nodes);
    let (req_str, req_dex, req_int) = max_item_attr_reqs(&candidate.calc_input.items);
    let highway_pool = solve_highway_attributes(
        &avail_highway,
        (req_str - pre_attr_calc.str).max(0.0),
        (req_dex - pre_attr_calc.dex).max(0.0),
        (req_int - pre_attr_calc.int).max(0.0),
    );

    candidate.shared_nodes = shared_nodes.clone();
    candidate.weapon_set1_nodes = ws1_nodes.clone();
    candidate.weapon_set2_nodes = ws2_nodes.clone();
    candidate.highway_pool = highway_pool.clone();

    candidate.calc_input.shared_nodes = shared_nodes;
    candidate.calc_input.weapon_set1_nodes = ws1_nodes;
    candidate.calc_input.weapon_set2_nodes = ws2_nodes;
    candidate.calc_input.disconnected_allocations = candidate.disconnected.clone();
    candidate.calc_input.attribute_pool = highway_pool;
    sync_earned_conditions(ir, candidate);

    evals
}

#[allow(clippy::too_many_arguments)]
fn eval_tree_delta_with_mods(
    ir: &GameIr,
    engine: &CalcEngine,
    snapshot: &pob_calc::CalcSnapshot,
    nodes: &[u32],
    disconnected: &DisconnectedAllocations,
    defense: DefenseAxis,
    budget: &StageBudget,
    added_mods: &mut Vec<CompiledMod>,
    scratch: &mut ScratchEval,
) -> (f64, CalcOutput) {
    added_mods.clear();
    let mut attr_nodes = 0_usize;
    let mut notables = 0_usize;
    for &node_id in nodes {
        if let Some(node) = ir.passive_graph.node(node_id) {
            notables += usize::from(node.node_type == PassiveNodeType::Notable);
            if node.is_attribute_node {
                attr_nodes += 1;
            }
            let (mod_offset, mod_len) = ir.passive_graph.node_mod_range_for_node(
                node,
                snapshot.class_id,
                snapshot.ascendancy_id,
            );
            let start = mod_offset as usize;
            let end = start.saturating_add(mod_len as usize);
            if let Some(slice) = ir.mods.get(start..end) {
                added_mods.extend_from_slice(slice);
            }
        }
    }
    for node_id in disconnected.iter() {
        if !nodes.contains(&node_id)
            && let Some((mod_offset, mod_len)) =
                ir.passive_graph
                    .node_mod_range(node_id, snapshot.class_id, snapshot.ascendancy_id)
        {
            let start = mod_offset as usize;
            let end = start.saturating_add(mod_len as usize);
            if let Some(slice) = ir.mods.get(start..end) {
                added_mods.extend_from_slice(slice);
            }
        }
    }
    if attr_nodes > 0 {
        let dex_nodes = (attr_nodes * 2) / 3;
        let int_nodes = attr_nodes - dex_nodes;
        if dex_nodes > 0 {
            added_mods.push(cmod(StatId::Dex, ModType::Base, 5.0 * (dex_nodes as f32)));
        }
        if int_nodes > 0 {
            let stat = if defense == DefenseAxis::LifeEvasion {
                StatId::Str
            } else {
                StatId::Int
            };
            added_mods.push(cmod(stat, ModType::Base, 5.0 * (int_nodes as f32)));
        }
    }

    let calc = engine.evaluate_tree_delta(ir, snapshot, added_mods, &[], scratch);
    let mut score = fast_scalar_score_from_calc(&calc, budget);
    if budget.stage == ProgressionStage::Late {
        // Favor stat packages over long runs of travel nodes, while keeping
        // the normal stat and feasibility scoring within dense trees.
        score -= 0.08 * (22_usize.saturating_sub(notables) as f64);
    }
    (score, calc)
}

fn split_terminals_for_weapon_sets(
    ir: &GameIr,
    contracted: &ContractedTree,
    all_nodes: &[u32],
    selected_terminals: &[usize],
    max_ws_points: usize,
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    if selected_terminals.len() < 4 || max_ws_points == 0 {
        return (all_nodes.to_vec(), Vec::new(), Vec::new());
    }
    let split_idx = selected_terminals.len() / 2;
    let ws1_terms = &selected_terminals[split_idx.saturating_sub(1)..split_idx];
    let ws2_terms =
        &selected_terminals[split_idx..split_idx.saturating_add(1).min(selected_terminals.len())];
    contracted.split_dual_weapon_sets(ir, all_nodes, max_ws_points, ws1_terms, ws2_terms)
}

fn collect_highway_nodes(ir: &GameIr, shared: &[u32], ws1: &[u32], ws2: &[u32]) -> Vec<u32> {
    let mut seen = FxHashSet::default();
    let mut out = Vec::new();
    for &node_id in shared.iter().chain(ws1).chain(ws2) {
        if seen.insert(node_id)
            && ir
                .passive_graph
                .node(node_id)
                .is_some_and(|n| n.is_attribute_node)
        {
            out.push(node_id);
        }
    }
    out
}

fn max_item_attr_reqs(equipment: &EquipmentSet) -> (f64, f64, f64) {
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

/// Block 2: Bounded Affix, Unique, Synergy Pair, Catalyst, Rune & Suffix-Pool Knapsack.
#[allow(clippy::too_many_arguments)]
const GEAR_SLOTS_ALL: [ItemSlot; 10] = [
    ItemSlot::Weapon1,
    ItemSlot::Weapon2,
    ItemSlot::Helmet,
    ItemSlot::BodyArmour,
    ItemSlot::Gloves,
    ItemSlot::Boots,
    ItemSlot::Amulet,
    ItemSlot::Ring1,
    ItemSlot::Ring2,
    ItemSlot::Belt,
];

fn mod_eq(a: &CompiledMod, b: &CompiledMod) -> bool {
    a.stat == b.stat
        && a.mod_type == b.mod_type
        && a.value == b.value
        && a.flags == b.flags
        && a.keyword_flags == b.keyword_flags
        && a.tag_offset == b.tag_offset
        && a.tag_len == b.tag_len
}

fn remove_mod_once(item: &mut ParsedItem, needle: &CompiledMod) {
    if let Some(pos) = item.local_mods.iter().position(|m| mod_eq(m, needle)) {
        item.local_mods.remove(pos);
    } else if let Some(pos) = item.global_mods.iter().position(|m| mod_eq(m, needle)) {
        item.global_mods.remove(pos);
    }
}

/// Per-slot prefix swap trials against the recorded IR affix picks.
fn affix_prefix_swap_trials(
    ir: &GameIr,
    engine: &CalcEngine,
    pruned: &PrunedSearchSpace,
    best_cand: &mut CandidateBuild,
    best_score: &mut f64,
    scratch: &mut ScratchEval,
) -> u64 {
    let mut evals = 0_u64;
    for slot in GEAR_SLOTS_ALL {
        let slot_picks: Vec<usize> = best_cand
            .affix_picks
            .iter()
            .filter(|p| p.slot == slot && ir.affixes[p.affix_index].affix_type == "Prefix")
            .map(|p| p.affix_index)
            .collect();
        if slot_picks.is_empty() {
            continue;
        }
        let Some(item) = best_cand.calc_input.items.get(slot) else {
            continue;
        };
        if item.is_unique {
            continue;
        }
        let item_type = item.item_type.clone();
        let sub_type = base_sub_type(ir, item);
        let weakest = slot_picks
            .iter()
            .copied()
            .min_by(|&a, &b| {
                let sa = crate::affix_pool::score_affix(
                    ir,
                    crate::affix_pool::affix_mods(ir, a),
                    &best_cand.niche,
                    slot,
                );
                let sb = crate::affix_pool::score_affix(
                    ir,
                    crate::affix_pool::affix_mods(ir, b),
                    &best_cand.niche,
                    slot,
                );
                sa.partial_cmp(&sb).unwrap_or(Ordering::Equal)
            })
            .expect("non-empty picks");
        let picked_groups: Vec<String> = slot_picks
            .iter()
            .filter_map(|&pi| ir.affixes.get(pi))
            .map(|a| a.group.clone())
            .collect();
        let pool = slot_pool(
            ir,
            &pruned.candidate_affix_indices,
            slot,
            &item_type,
            &sub_type,
            is_two_hand_weapon(&item_type),
            &best_cand.niche,
        );
        let alts: Vec<usize> = pool
            .iter()
            .filter(|e| e.is_prefix)
            .map(|e| e.index)
            .filter(|idx| !slot_picks.contains(idx))
            .filter(|&idx| {
                ir.affixes
                    .get(idx)
                    .is_none_or(|a| a.group.is_empty() || !picked_groups.contains(&a.group))
            })
            .take(2)
            .collect();
        for alt in alts {
            let mut trial = best_cand.clone();
            let item = slot_mut(&mut trial.calc_input.items, slot)
                .as_mut()
                .expect("checked above");
            for m in crate::affix_pool::affix_mods(ir, weakest).to_vec() {
                remove_mod_once(item, &m);
            }
            let mut local = Vec::new();
            let mut globals = Vec::new();
            route_affix_mods(ir, slot, &item.item_type.clone(), alt, &mut local, &mut globals);
            item.local_mods.extend(local);
            item.global_mods.extend(globals);
            for pick in &mut trial.affix_picks {
                if pick.slot == slot && pick.affix_index == weakest {
                    pick.affix_index = alt;
                    break;
                }
            }
            let calc = engine.evaluate(ir, &trial.calc_input, scratch);
            evals += 1;
            if calc.legality.is_legal() {
                let score = fast_scalar_score_from_calc(&calc, &StageBudget::for_stage(trial.stage));
                if score > *best_score {
                    *best_score = score;
                    *best_cand = trial;
                    break;
                }
            }
        }
    }
    evals
}

/// Build candidate 4-mod rare jewel mod sets (balanced / crit / speed).
fn jewel_variants(
    ir: &GameIr,
    pruned: &PrunedSearchSpace,
    niche: &NicheKey,
    budget: &StageBudget,
) -> Vec<Vec<CompiledMod>> {
    let _ = budget;
    let mut pool: Vec<(f64, usize)> = Vec::new();
    for &idx in &pruned.candidate_affix_indices {
        let Some(affix) = ir.affixes.get(idx) else {
            continue;
        };
        if !matches!(affix.affix_type.as_str(), "Prefix" | "Suffix") {
            continue;
        }
        if !affix
            .weight_keys
            .iter()
            .any(|k| matches!(k.as_str(), "jewel" | "dexjewel" | "intjewel" | "strjewel"))
        {
            continue;
        }
        if !crate::affix_pool::affix_renderable(ir, idx, ItemSlot::Amulet, "Amulet") {
            continue;
        }
        let score = crate::affix_pool::score_affix(ir, crate::affix_pool::affix_mods(ir, idx), niche, ItemSlot::Ring1);
        if score > 0.0 {
            pool.push((score, idx));
        }
    }
    pool.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal).then_with(|| a.1.cmp(&b.1)));

    let build = |boost: &dyn Fn(StatId, &str) -> f64| -> Vec<CompiledMod> {
        let mut scored: Vec<(f64, usize)> = pool
            .iter()
            .map(|&(s, idx)| {
                let extra: f64 = crate::affix_pool::affix_mods(ir, idx)
                    .iter()
                    .map(|m| boost(m.stat_id(), m.stat_id().as_str()))
                    .sum();
                (s + extra, idx)
            })
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal).then_with(|| a.1.cmp(&b.1)));
        let mut mods: Vec<CompiledMod> = Vec::new();
        let mut groups: Vec<String> = Vec::new();
        let mut picked = 0_usize;
        for (_, idx) in scored {
            if picked >= 4 {
                break;
            }
            let Some(affix) = ir.affixes.get(idx) else {
                continue;
            };
            if !affix.group.is_empty() && groups.iter().any(|g| g == &affix.group) {
                continue;
            }
            let cand = crate::affix_pool::affix_mods(ir, idx);
            if cand
                .iter()
                .any(|m| mods.iter().any(|e| e.stat == m.stat && e.mod_type == m.mod_type))
            {
                continue;
            }
            if !affix.group.is_empty() {
                groups.push(affix.group.clone());
            }
            mods.extend(cand.iter().copied());
            picked += 1;
        }
        mods
    };

    vec![
        build(&|_, _| 0.0),
        build(&|stat, _| {
            if matches!(stat, StatId::CritChance | StatId::CritMultiplier) {
                25.0
            } else {
                0.0
            }
        }),
        build(&|stat, _| {
            if stat == StatId::Speed || matches!(stat, StatId::Damage | StatId::SpellDamage) {
                25.0
            } else {
                0.0
            }
        }),
    ]
    .into_iter()
    .filter(|v| !v.is_empty())
    .collect()
}

/// Socket the best evaluated rare-jewel variant into each allocated tree
/// jewel socket (greedy, deterministic).
fn optimize_jewels(
    ir: &GameIr,
    engine: &CalcEngine,
    pruned: &PrunedSearchSpace,
    budget: &StageBudget,
    best_cand: &mut CandidateBuild,
    best_score: &mut f64,
    scratch: &mut ScratchEval,
) -> u64 {
    if budget.stage == ProgressionStage::Early {
        return 0;
    }
    let sockets: Vec<u32> = best_cand
        .shared_nodes
        .iter()
        .copied()
        .filter(|&nid| {
            ir.passive_graph
                .node(nid)
                .is_some_and(|n| n.node_type == PassiveNodeType::JewelSocket)
        })
        .collect();
    if sockets.is_empty() {
        return 0;
    }
    // Drop jewels socketed into nodes the tree SA has since deallocated.
    let socket_set: rustc_hash::FxHashSet<u32> = sockets.iter().copied().collect();
    best_cand
        .calc_input
        .jewels
        .retain(|j| socket_set.contains(&j.node_id));
    let variants = jewel_variants(ir, pruned, &best_cand.niche, budget);
    if variants.is_empty() {
        return 0;
    }
    let mut evals = 0_u64;
    for node_id in sockets {
        for variant in &variants {
            let mut trial = best_cand.clone();
            trial
                .calc_input
                .jewels
                .retain(|j| j.node_id != node_id);
            trial.calc_input.jewels.push(pob_calc::SocketedJewel {
                node_id,
                name: "Forged Sapphire".to_string(),
                base_name: "Sapphire".to_string(),
                mods: variant.clone(),
                radius_small_mods: Vec::new(),
                radius_notable_mods: Vec::new(),
                radius: 0.0,
            });
            let calc = engine.evaluate(ir, &trial.calc_input, scratch);
            evals += 1;
            if !calc.legality.is_legal() {
                continue;
            }
            let score = fast_scalar_score_from_calc(&calc, budget);
            if score > *best_score {
                *best_score = score;
                *best_cand = trial;
            }
        }
    }
    evals
}

#[allow(clippy::too_many_arguments)]
fn optimize_gear_knapsack(
    ir: &GameIr,
    engine: &CalcEngine,
    budget: &StageBudget,
    pruned: &PrunedSearchSpace,
    synergy_pairs: &[SynergyPair],
    synergy_pieces: &[SynergyPiece],
    candidate: &mut CandidateBuild,
    scratch: &mut ScratchEval,
    cycle: usize,
    _rng: &mut ChaCha8Rng,
) -> u64 {
    let mut evals = 0_u64;
    let mut best_cand = candidate.clone();
    let base_calc = engine.evaluate(ir, &best_cand.calc_input, scratch);
    evals += 1;
    let mut best_score = fast_scalar_score_from_calc(&base_calc, budget);

    // 1. Per-slot IR affix prefix swaps: try replacing the weakest picked
    // prefix on each slot with the next-best group-exclusive pool affixes.
    evals += affix_prefix_swap_trials(ir, engine, pruned, &mut best_cand, &mut best_score, scratch);

    // 2. Jewellery Catalyst optimization (capped at `budget.catalyst_quality_cap`).
    if cycle == 0 && budget.catalyst_quality_cap > 0 {
        let cat_quality = u8::try_from(budget.catalyst_quality_cap.min(40)).unwrap_or(40);
        let cat_candidates = match best_cand.niche.offense {
            OffenseAxis::HitCrit => [
                CatalystKind::Attack,
                CatalystKind::Physical,
                CatalystKind::Carapace,
                CatalystKind::Flesh,
            ],
            OffenseAxis::Poison => [
                CatalystKind::Chaos,
                CatalystKind::Speed,
                CatalystKind::Carapace,
                CatalystKind::Flesh,
            ],
            OffenseAxis::Trap => [
                CatalystKind::Speed,
                CatalystKind::Chaos,
                CatalystKind::Carapace,
                CatalystKind::Attribute,
            ],
        };

        for kind in cat_candidates {
            let mut trial = best_cand.clone();
            let q = CatalystQuality {
                kind,
                quality: cat_quality,
            };
            if let Some(item) = trial.calc_input.items.amulet.as_mut() {
                item.catalyst = q;
            }
            if let Some(item) = trial.calc_input.items.ring1.as_mut() {
                item.catalyst = q;
            }
            if let Some(item) = trial.calc_input.items.ring2.as_mut() {
                item.catalyst = q;
            }
            let calc = engine.evaluate(ir, &trial.calc_input, scratch);
            evals += 1;
            let score = fast_scalar_score_from_calc(&calc, budget);
            if score > best_score {
                best_score = score;
                best_cand = trial;
            }
        }
    }

    // 3. Atomic 2-piece synergy pair mutations (escaping 2-piece cliffs!).
    if cycle < 2 && !synergy_pairs.is_empty() && budget.max_uniques >= 1 {
        let try_count = synergy_pairs.len().min(2);
        let offset = cycle % synergy_pairs.len();
        for i in 0..try_count {
            let pair = &synergy_pairs[(offset + i) % synergy_pairs.len()];
            let mut trial = best_cand.clone();
            if atomic_pair_mutation(ir, &mut trial, pair, synergy_pieces, budget.max_uniques) {
                let calc = engine.evaluate(ir, &trial.calc_input, scratch);
                evals += 1;
                let score = fast_scalar_score_from_calc(&calc, budget);
                if score > best_score {
                    best_score = score;
                    best_cand = trial;
                }
            }
        }
    }

    // 4. Legal unique evaluation per slot: top-scored pruned uniques for
    // every slot (weapons included when the base matches the chosen weapon
    // type), gated by stage level requirements and `budget.max_uniques`.
    if cycle == 0 && budget.max_uniques > 0 && !pruned.candidate_unique_indices.is_empty() {
        let char_level = best_cand.level;
        let weapon_type = best_cand
            .calc_input
            .items
            .weapon1
            .as_ref()
            .map_or(String::new(), |w| w.item_type.clone());
        let offhand_type = best_cand
            .calc_input
            .items
            .weapon2
            .as_ref()
            .map_or(String::new(), |w| w.item_type.clone());
        let mut tried_per_slot: std::collections::HashMap<ItemSlot, usize> =
            std::collections::HashMap::new();
        for &u_idx in &pruned.candidate_unique_indices {
            let unique = &ir.uniques[u_idx];
            let Some(slot) = slot_for_unique_type(&unique.item_type) else {
                continue;
            };
            // Weapon/off-hand uniques must match the equipped weapon family
            // exactly (a shield unique on a bow build would be ignored by PoB2
            // alongside the two-handed bow but counted by the paired calc).
            let type_ok = match slot {
                ItemSlot::Weapon1 => unique.item_type.eq_ignore_ascii_case(&weapon_type),
                ItemSlot::Weapon2 => {
                    !offhand_type.is_empty()
                        && unique.item_type.eq_ignore_ascii_case(&offhand_type)
                }
                _ => true,
            };
            if !type_ok {
                continue;
            }
            let tried = tried_per_slot.entry(slot).or_insert(0);
            if *tried >= 3 {
                continue;
            }
            // Stage-appropriate: the unique's base must be equippable now.
            let base_req = ir
                .bases
                .iter()
                .find(|b| b.name.eq_ignore_ascii_case(&unique.base_name))
                .map_or(1, |b| u32::from(b.req_level));
            if base_req > char_level {
                continue;
            }
            *tried += 1;
            let mut trial = best_cand.clone();
            if equip_ir_unique(&mut trial, ir, unique, slot, budget.max_uniques) {
                let calc = engine.evaluate(ir, &trial.calc_input, scratch);
                evals += 1;
                if !calc.legality.is_legal() {
                    continue;
                }
                // Uniques whose template mods the exporter cannot render
                // would silently lose stats in the exported build; skip them.
                let renderable = slot_mut(&mut trial.calc_input.items, slot)
                    .as_ref()
                    .is_some_and(|item| {
                        let mut mods = item.local_mods.clone();
                        mods.extend(item.global_mods.iter().copied());
                        crate::affix_pool::unique_mods_renderable(
                            ir,
                            &mods,
                            slot,
                            &item.item_type,
                        )
                    });
                if !renderable {
                    continue;
                }
                let score = fast_scalar_score_from_calc(&calc, budget);
                if score > best_score {
                    best_score = score;
                    best_cand = trial;
                }
            }
        }
    }

    // 5. Socketed-jewel optimisation on allocated tree jewel sockets.
    if cycle < 2 {
        evals += optimize_jewels(ir, engine, pruned, budget, &mut best_cand, &mut best_score, scratch);
    }

    // 6. Final legal suffix-pool + open-offensive-suffix polish.
    let tax = rebalance_suffix_pool(
        ir,
        engine,
        &mut best_cand.calc_input,
        &best_cand.affix_picks,
        budget,
        scratch,
    );
    best_cand.suffix_tax = tax;
    best_cand.highway_pool = best_cand.calc_input.attribute_pool.clone();
    fill_remaining_offensive_suffixes(ir, pruned, &mut best_cand);
    sync_earned_conditions(ir, &mut best_cand);
    evals += 1;

    *candidate = best_cand;
    evals
}

fn rebalance_suffix_pool(
    ir: &GameIr,
    engine: &CalcEngine,
    input: &mut CalcBuildInput,
    affix_picks: &[AffixPick],
    budget: &StageBudget,
    scratch: &mut ScratchEval,
) -> SuffixPoolTax {
    strip_generated_suffixes(&mut input.items, ir, affix_picks);
    input.attribute_pool.str_count = 0;
    input.attribute_pool.dex_count = 0;
    input.attribute_pool.int_count = 0;

    let pre = engine.evaluate(ir, input, scratch);
    let (req_str, req_dex, req_int) = max_item_attr_reqs(&input.items);
    let def_str = (req_str - pre.str).max(0.0);
    let def_dex = (req_dex - pre.dex).max(0.0);
    let def_int = (req_int - pre.int).max(0.0);

    let avail_highway =
        u16::try_from(input.attribute_pool.available_nodes.len()).unwrap_or(u16::MAX);
    let free_suffix_slots = count_free_armour_jewellery_suffix_slots(&input.items);

    let tax = compute_suffix_tax(
        budget,
        pre.fire_res,
        pre.cold_res,
        pre.lightning_res,
        pre.chaos_res,
        def_str,
        def_dex,
        def_int,
        avail_highway,
        free_suffix_slots,
    );
    materialize_legal_suffixes(input, &tax, budget);

    // Verify no residual attribute deficit remains due to highway vs item requirement mismatch.
    let post = engine.evaluate(ir, input, scratch);
    let post_def_str = (req_str - post.str).max(0.0);
    let post_def_dex = (req_dex - post.dex).max(0.0);
    let post_def_int = (req_int - post.int).max(0.0);
    let attr_tier = match budget.stage {
        ProgressionStage::Early => 16.0_f32,
        ProgressionStage::Mid => 27.0_f32,
        ProgressionStage::Late => 35.0_f32,
    };
    for (stat, def) in [
        (StatId::Dex, post_def_dex),
        (StatId::Int, post_def_int),
        (StatId::Str, post_def_str),
    ] {
        if def > 0.0 {
            let needed = (def / f64::from(attr_tier)).ceil() as usize;
            for _ in 0..needed.min(3) {
                place_extra_suffix(&mut input.items, cmod(stat, ModType::Base, attr_tier));
            }
        }
    }

    tax
}

fn place_extra_suffix(equipment: &mut EquipmentSet, compiled: CompiledMod) -> bool {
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
    for slot in GEAR_SLOTS {
        if let Some(item) = slot_mut(equipment, slot).as_mut()
            && !item.is_unique
            && item.suffix_count < 3
        {
            item.global_mods.push(compiled);
            item.suffix_count += 1;
            return true;
        }
    }
    false
}

fn strip_generated_suffixes(
    equipment: &mut EquipmentSet,
    ir: &GameIr,
    affix_picks: &[AffixPick],
) {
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
    for slot in GEAR_SLOTS {
        if let Some(item) = slot_mut(equipment, slot).as_mut() {
            if item.is_unique {
                continue;
            }
            // The blacklist targets template/tax filler generated by the
            // suffix pool. Genuine IR affix picks may legitimately carry the
            // same stats (resists, attributes, crit), so preserve every mod
            // that belongs to a recorded pick on this slot.
            let mut preserved: Vec<CompiledMod> = affix_picks
                .iter()
                .filter(|p| p.slot == slot)
                .flat_map(|p| crate::affix_pool::affix_mods(ir, p.affix_index).iter().copied())
                .collect();
            let mut kept: Vec<CompiledMod> = Vec::with_capacity(item.global_mods.len());
            let mut removed = 0_u8;
            for m in item.global_mods.drain(..) {
                if let Some(pos) = preserved.iter().position(|p| mod_eq(p, &m)) {
                    preserved.remove(pos);
                    kept.push(m);
                    continue;
                }
                let is_def_base = m.mod_type == ModType::Base
                    && matches!(
                        m.stat_id(),
                        StatId::FireResist
                            | StatId::ColdResist
                            | StatId::LightningResist
                            | StatId::ChaosResist
                            | StatId::Str
                            | StatId::Dex
                            | StatId::Int
                            | StatId::Accuracy
                            | StatId::CritMultiplier
                            | StatId::PoisonChance
                    );
                let is_filler_inc = m.mod_type == ModType::Inc
                    && (matches!(
                        m.stat_id(),
                        StatId::CritChance | StatId::ChaosDamage | StatId::ManaRegen
                    ) || (m.stat_id() == StatId::Speed && slot != ItemSlot::Gloves));
                if is_def_base || is_filler_inc {
                    removed = removed.saturating_add(1);
                } else {
                    kept.push(m);
                }
            }
            item.global_mods = kept;
            item.suffix_count = item.suffix_count.saturating_sub(removed);
        }
    }
}

fn count_free_armour_jewellery_suffix_slots(equipment: &EquipmentSet) -> u8 {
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
    let mut free = 0_u8;
    for slot in GEAR_SLOTS {
        match equipment.get(slot) {
            None => free = free.saturating_add(3),
            Some(item) if !item.is_unique => {
                free = free.saturating_add(3_u8.saturating_sub(item.suffix_count));
            }
            Some(_) => {}
        }
    }
    free
}

/// Fill open suffix slots first with real IR affix suffixes, then with the
/// stage template values as a fallback.
fn fill_remaining_offensive_suffixes(
    ir: &GameIr,
    pruned: &PrunedSearchSpace,
    candidate: &mut CandidateBuild,
) {
    let budget = StageBudget::for_stage(candidate.stage);
    for slot in [
        ItemSlot::Gloves,
        ItemSlot::Amulet,
        ItemSlot::Ring1,
        ItemSlot::Ring2,
        ItemSlot::Helmet,
        ItemSlot::Belt,
        ItemSlot::Boots,
        ItemSlot::BodyArmour,
        ItemSlot::Weapon2,
    ] {
        let (item_type, sub_type) = match candidate.calc_input.items.get(slot) {
            Some(item) if !item.is_unique && item.suffix_count < 3 => {
                (item.item_type.clone(), base_sub_type(ir, item))
            }
            _ => continue,
        };
        let pool = slot_pool(
            ir,
            &pruned.candidate_affix_indices,
            slot,
            &item_type,
            &sub_type,
            is_two_hand_weapon(&item_type),
            &candidate.niche,
        );
        let picked_groups: Vec<String> = candidate
            .affix_picks
            .iter()
            .filter(|p| p.slot == slot)
            .filter_map(|p| ir.affixes.get(p.affix_index))
            .map(|a| a.group.clone())
            .collect();
        for entry in pool.iter().filter(|e| !e.is_prefix).take(12) {
            let item = slot_mut(&mut candidate.calc_input.items, slot)
                .as_mut()
                .expect("checked above");
            if item.suffix_count >= 3 {
                break;
            }
            let cand_mods = crate::affix_pool::affix_mods(ir, entry.index);
            let conflict = cand_mods.iter().any(|m| {
                item.local_mods
                    .iter()
                    .chain(&item.global_mods)
                    .any(|e| e.stat == m.stat && e.mod_type == m.mod_type)
            });
            if conflict {
                continue;
            }
            if let Some(affix) = ir.affixes.get(entry.index)
                && !affix.group.is_empty()
                && picked_groups.iter().any(|g| g == &affix.group)
            {
                continue;
            }
            let mut local = Vec::new();
            let mut globals = Vec::new();
            route_affix_mods(ir, slot, &item.item_type.clone(), entry.index, &mut local, &mut globals);
            item.local_mods.extend(local);
            item.global_mods.extend(globals);
            item.suffix_count += 1;
            candidate.affix_picks.push(AffixPick {
                slot,
                affix_index: entry.index,
            });
        }
    }
    fill_template_suffixes(&mut candidate.calc_input.items, &candidate.niche, &budget);
}

fn fill_template_suffixes(
    equipment: &mut EquipmentSet,
    niche: &NicheKey,
    budget: &StageBudget,
) {
    let scale = match budget.stage {
        ProgressionStage::Early => 0.45_f32,
        ProgressionStage::Mid => 0.80_f32,
        ProgressionStage::Late => 1.0_f32,
    };
    let offensive_pool: &[(StatId, ModType, f32, ModFlags)] = match niche.offense {
        OffenseAxis::HitCrit => &[
            (
                StatId::CritChance,
                ModType::Inc,
                36.0 * scale,
                ModFlags::empty(),
            ),
            (
                StatId::CritMultiplier,
                ModType::Base,
                34.0 * scale,
                ModFlags::empty(),
            ),
            (StatId::Speed, ModType::Inc, 9.0 * scale, ModFlags::Attack),
            (
                StatId::Accuracy,
                ModType::Base,
                350.0 * scale,
                ModFlags::empty(),
            ),
        ],
        OffenseAxis::Poison => &[
            (
                StatId::PoisonChance,
                ModType::Base,
                22.0 * scale,
                ModFlags::empty(),
            ),
            (
                StatId::ChaosDamage,
                ModType::Inc,
                35.0 * scale,
                ModFlags::empty(),
            ),
            (StatId::Speed, ModType::Inc, 9.0 * scale, ModFlags::Attack),
            (
                StatId::CritMultiplier,
                ModType::Base,
                26.0 * scale,
                ModFlags::empty(),
            ),
        ],
        OffenseAxis::Trap => &[
            (
                StatId::CritChance,
                ModType::Inc,
                34.0 * scale,
                ModFlags::empty(),
            ),
            (
                StatId::CritMultiplier,
                ModType::Base,
                30.0 * scale,
                ModFlags::empty(),
            ),
            (StatId::Speed, ModType::Inc, 9.0 * scale, ModFlags::Attack),
            (
                StatId::ManaRegen,
                ModType::Inc,
                40.0 * scale,
                ModFlags::empty(),
            ),
        ],
    };

    const SLOTS: [ItemSlot; 5] = [
        ItemSlot::Gloves,
        ItemSlot::Amulet,
        ItemSlot::Ring1,
        ItemSlot::Ring2,
        ItemSlot::Helmet,
    ];

    for (slot_idx, slot) in SLOTS.into_iter().enumerate() {
        let Some(item) = slot_mut(equipment, slot).as_mut() else {
            continue;
        };
        if item.is_unique {
            continue;
        }
        for offset in 0..offensive_pool.len() {
            if item.suffix_count >= 3 {
                break;
            }
            let (stat, mtype, val, flags) =
                offensive_pool[(slot_idx + offset) % offensive_pool.len()];
            // Attack Speed filler is only placed on Rings (Gloves already carries T1 Attack Speed).
            if stat == StatId::Speed && !matches!(slot, ItemSlot::Ring1 | ItemSlot::Ring2) {
                continue;
            }
            // Rings cannot roll increased Crit Chance in PoE 2.
            if stat == StatId::CritChance && matches!(slot, ItemSlot::Ring1 | ItemSlot::Ring2) {
                continue;
            }
            if !item
                .global_mods
                .iter()
                .any(|m| m.stat == stat.as_u16() && m.mod_type == mtype)
            {
                item.global_mods.push(CompiledMod {
                    stat: stat.as_u16(),
                    mod_type: mtype,
                    value: val.round().max(1.0),
                    flags: flags.bits(),
                    keyword_flags: 0,
                    tag_offset: 0,
                    tag_len: 0,
                });
                item.suffix_count += 1;
            }
        }
    }
}

/// Block 3: Freeze tree/gear -> Pruned exhaustive sweep over candidate supports.
#[allow(clippy::too_many_arguments)]
fn optimize_supports_sweep(
    ir: &GameIr,
    engine: &CalcEngine,
    budget: &StageBudget,
    pruned: &PrunedSearchSpace,
    top_k: usize,
    cycle: usize,
    candidate: &mut CandidateBuild,
    scratch: &mut ScratchEval,
) -> u64 {
    let max_supports = budget.stage.max_support_count();
    if max_supports == 0 || pruned.candidate_supports.is_empty() {
        return 0;
    }
    let gem_level = clamp_skill_level_for_char(
        find_active_skill(ir, &candidate.main_skill_id),
        budget.stage.gem_level(),
        budget.stage.level(),
    );
    let gem_quality = stage_gem_quality(budget.stage);

    let mut evals = 0_u64;
    let mut ranked: Vec<(f64, String, bool)> = Vec::new();
    let cap = if cycle == 0 {
        pruned.candidate_supports.len().min(top_k.clamp(8, 12))
    } else {
        pruned.candidate_supports.len().min(8)
    };

    // Step 3a: Score each candidate support individually on the frozen tree+gear.
    for sup_id in pruned.candidate_supports.iter().take(cap) {
        let is_lineage = ir
            .skills
            .iter()
            .find(|s| s.id == *sup_id || s.name == *sup_id)
            .is_some_and(|s| s.is_lineage);
        let mut trial_input = candidate.calc_input.clone();
        let sup_lvl = clamp_skill_level_for_char(
            find_any_skill(ir, sup_id),
            gem_level,
            budget.stage.level(),
        );
        let mut sup = SupportGemInput::new(sup_id, sup_lvl);
        sup.quality = gem_quality;
        trial_input.main_skill.supports = vec![sup];
        let calc = engine.evaluate(ir, &trial_input, scratch);
        evals += 1;
        let score = fast_scalar_score_from_calc(&calc, budget);
        ranked.push((score, sup_id.clone(), is_lineage));
    }

    ranked.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });

    // Deduplicate support families (using IR `gem_families` + normalized ID fallback)
    // so we never stack e.g. RapidAttacks I + II + III or same-family gems.
    let mut unique_ranked: Vec<(String, bool)> = Vec::new();
    let mut seen_families = FxHashSet::default();
    for (_, id, is_lineage) in ranked {
        let ir_families: Vec<String> = ir
            .skills
            .iter()
            .find(|s| s.id == id || s.name == id)
            .map(|s| {
                s.gem_families
                    .iter()
                    .map(|f| f.to_ascii_lowercase())
                    .collect()
            })
            .unwrap_or_default();
        let norm_fam = normalize_support_family(&id);
        let conflict = seen_families.contains(&norm_fam)
            || ir_families.iter().any(|f| seen_families.contains(f));
        if !conflict {
            seen_families.insert(norm_fam);
            for f in ir_families {
                seen_families.insert(f);
            }
            unique_ranked.push((id, is_lineage));
            if unique_ranked.len() >= 8 {
                break;
            }
        }
    }

    if unique_ranked.is_empty() {
        return evals;
    }

    // Step 3b: Pruned exhaustive sweep over valid combinations of size `<= max_supports`
    // enforcing `<= 1` Lineage support per build, bounded at `MAX_SUPPORT_COMBO_EVALS`.
    let target_len = max_supports.min(unique_ranked.len());
    let mut combos: Vec<Vec<String>> = Vec::new();
    let mut current = Vec::with_capacity(target_len);
    generate_support_combos(
        &unique_ranked,
        0,
        target_len,
        false,
        &mut current,
        &mut combos,
        MAX_SUPPORT_COMBO_EVALS,
    );

    if combos.is_empty() {
        // Fallback: greedy non-lineage + at most 1 lineage prefix.
        let mut fallback = Vec::new();
        let mut used_lineage = false;
        for (id, is_lin) in &unique_ranked {
            if *is_lin {
                if used_lineage {
                    continue;
                }
                used_lineage = true;
            }
            fallback.push(id.clone());
            if fallback.len() >= target_len {
                break;
            }
        }
        combos.push(fallback);
    }

    let mut best_supports = candidate.support_names.clone();
    let baseline_calc = engine.evaluate(ir, &candidate.calc_input, scratch);
    evals += 1;
    let mut best_score = fast_scalar_score_from_calc(&baseline_calc, budget);

    for combo in combos {
        let mut trial_input = candidate.calc_input.clone();
        trial_input.main_skill.supports = combo
            .iter()
            .map(|id| {
                let lvl = clamp_skill_level_for_char(
                    find_any_skill(ir, id),
                    gem_level,
                    budget.stage.level(),
                );
                let mut sup = SupportGemInput::new(id, lvl);
                sup.quality = gem_quality;
                sup
            })
            .collect();
        let calc = engine.evaluate(ir, &trial_input, scratch);
        evals += 1;
        let score = fast_scalar_score_from_calc(&calc, budget);
        if score > best_score {
            best_score = score;
            best_supports = combo;
        }
    }

    candidate.support_names = best_supports.clone();
    candidate.calc_input.main_skill.supports = best_supports
        .into_iter()
        .map(|id| {
            let lvl = clamp_skill_level_for_char(
                find_any_skill(ir, &id),
                gem_level,
                budget.stage.level(),
            );
            let mut sup = SupportGemInput::new(id, lvl);
            sup.quality = gem_quality;
            sup
        })
        .collect();

    evals
}

fn generate_support_combos(
    pool: &[(String, bool)],
    start: usize,
    target_len: usize,
    has_lineage: bool,
    current: &mut Vec<String>,
    out: &mut Vec<Vec<String>>,
    limit: usize,
) {
    if out.len() >= limit {
        return;
    }
    if current.len() == target_len {
        out.push(current.clone());
        return;
    }
    let remaining_needed = target_len - current.len();
    if start + remaining_needed > pool.len() {
        return;
    }
    for idx in start..pool.len() {
        if out.len() >= limit {
            break;
        }
        let (ref id, is_lineage) = pool[idx];
        if is_lineage && has_lineage {
            continue;
        }
        current.push(id.clone());
        generate_support_combos(
            pool,
            idx + 1,
            target_len,
            has_lineage || is_lineage,
            current,
            out,
            limit,
        );
        current.pop();
    }
}

fn normalize_support_family(id: &str) -> String {
    let mut s = id.strip_prefix("Support").unwrap_or(id);
    for suffix in ["PlayerThree", "PlayerTwo", "Player", "Three", "Two"] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped;
        }
    }
    s.to_ascii_lowercase()
}

fn find_active_skill<'a>(ir: &'a GameIr, skill_id: &str) -> Option<&'a SkillIr> {
    ir.skills.iter().find(|s| {
        !s.is_support
            && (s.id.eq_ignore_ascii_case(skill_id)
                || s.name.eq_ignore_ascii_case(skill_id)
                || s.gem_id.eq_ignore_ascii_case(skill_id))
    })
}

/// Like [`find_active_skill`] but also matches support gems. Support level
/// clamping must see the support's own (single-entry) level table instead
/// of falling back to the main-gem level target.
fn find_any_skill<'a>(ir: &'a GameIr, skill_id: &str) -> Option<&'a SkillIr> {
    ir.skills.iter().find(|s| {
        s.id.eq_ignore_ascii_case(skill_id)
            || s.name.eq_ignore_ascii_case(skill_id)
            || s.gem_id.eq_ignore_ascii_case(skill_id)
    })
}

fn clamp_skill_level_for_char(
    skill: Option<&SkillIr>,
    target_gem_lvl: u16,
    char_level: u32,
) -> u16 {
    let Some(skill) = skill else {
        return target_gem_lvl.min(char_level as u16).max(1);
    };
    let Some(stat_set) = skill.stat_sets.first() else {
        return target_gem_lvl.min(char_level as u16).max(1);
    };
    stat_set
        .levels
        .iter()
        .filter(|entry| entry.level <= target_gem_lvl && u32::from(entry.req_level) <= char_level)
        .map(|entry| entry.level)
        .max()
        .unwrap_or(1)
        .max(1)
}

fn choose_weapon_types(
    skill: Option<&SkillIr>,
    niche: &NicheKey,
) -> (&'static str, Option<&'static str>) {
    if let Some(s) = skill {
        if !s.weapon_types.is_empty() && s.weapon_types.iter().all(|w| w == "None") {
            return ("None", None);
        }
        for wt in &s.weapon_types {
            match wt.as_str() {
                "Quarterstaff" | "Staff" | "Warstaff" => return ("Quarterstaff", None),
                "Bow" => return ("Bow", Some("Quiver")),
                "Spear" => return ("Spear", Some("Buckler")),
                "Claw" => return ("Claw", Some("Buckler")),
                "Dagger" => return ("Dagger", Some("Buckler")),
                "Crossbow" => return ("Crossbow", None),
                _ => {}
            }
        }
        if s.id.to_ascii_lowercase().contains("arrow")
            || s.id.to_ascii_lowercase().contains("snipe")
        {
            return ("Bow", Some("Quiver"));
        }
        if s.id.to_ascii_lowercase().contains("whirling") {
            return ("Spear", Some("Buckler"));
        }
    }
    match niche.offense {
        OffenseAxis::HitCrit => ("Quarterstaff", None),
        OffenseAxis::Poison => ("Bow", Some("Quiver")),
        OffenseAxis::Trap => ("Dagger", Some("Buckler")),
    }
}

fn pick_best_base<'a>(
    ir: &'a GameIr,
    item_type: &str,
    level: u32,
    is_weapon: bool,
    defense: DefenseAxis,
) -> Option<&'a BaseItemIr> {
    let candidates: Vec<&BaseItemIr> = ir
        .bases
        .iter()
        .filter(|b| b.item_type.eq_ignore_ascii_case(item_type))
        .filter(|b| u32::from(b.req_level) <= level)
        .filter(|b| !b.name.starts_with("Runeforged") && !b.name.starts_with("Runemastered"))
        .filter(|b| {
            if is_weapon {
                b.phys_max > 0.0 && b.aps_base > 0.0
            } else {
                true
            }
        })
        .collect();

    if candidates.is_empty() {
        return ir
            .bases
            .iter()
            .find(|b| b.item_type.eq_ignore_ascii_case(item_type));
    }

    candidates.into_iter().max_by(|a, b| {
        let sa = score_base_for_defense(a, is_weapon, defense);
        let sb = score_base_for_defense(b, is_weapon, defense);
        sa.partial_cmp(&sb)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.req_level.cmp(&b.req_level))
            .then_with(|| a.name.cmp(&b.name))
    })
}

fn score_base_for_defense(base: &BaseItemIr, is_weapon: bool, defense: DefenseAxis) -> f64 {
    if is_weapon {
        let avg_phys = f64::from(base.phys_min + base.phys_max) * 0.5;
        return avg_phys * base.aps_base * (1.0 + base.crit_base / 100.0)
            + f64::from(base.req_level) * 0.5;
    }
    let def_score = match defense {
        DefenseAxis::Ci => f64::from(base.energy_shield) * 3.0 + f64::from(base.evasion) * 0.2,
        DefenseAxis::EvasionEs => {
            let hybrid_bonus = if base.evasion > 0.0 && base.energy_shield > 0.0 {
                40.0
            } else {
                0.0
            };
            f64::from(base.evasion) * 0.5 + f64::from(base.energy_shield) * 1.8 + hybrid_bonus
        }
        DefenseAxis::LifeEvasion => f64::from(base.evasion) * 1.2 + f64::from(base.armour) * 0.3,
    };
    def_score + f64::from(base.req_level) * 0.8 + f64::from(base.spirit) * 2.0
}

fn stage_gem_quality(stage: ProgressionStage) -> u8 {
    match stage {
        ProgressionStage::Early => 0,
        ProgressionStage::Mid => 10,
        ProgressionStage::Late => 20,
    }
}

const fn max_ascendancy_points(stage: ProgressionStage) -> usize {
    match stage {
        ProgressionStage::Early => 2,
        ProgressionStage::Mid => 6,
        ProgressionStage::Late => 8,
    }
}

fn skill_gem_level_tag(
    skill: Option<&SkillIr>,
    weapon_type: &str,
    niche: &NicheKey,
) -> &'static str {
    if let Some(s) = skill {
        if s.tags.iter().any(|t| t.eq_ignore_ascii_case("projectile")) {
            return "projectile";
        }
        if s.tags.iter().any(|t| t.eq_ignore_ascii_case("melee")) {
            return "melee";
        }
        if s.tags.iter().any(|t| t.eq_ignore_ascii_case("spell")) {
            return "spell";
        }
    }
    match weapon_type {
        "Bow" | "Crossbow" => "projectile",
        "Quarterstaff" | "Spear" | "Claw" | "Dagger" => "melee",
        _ => match niche.offense {
            OffenseAxis::Poison => "projectile",
            OffenseAxis::HitCrit | OffenseAxis::Trap => "attack",
        },
    }
}

fn gem_level_bonus_mod(ir: &GameIr, tag_lower: &str, value: f32) -> Option<CompiledMod> {
    if value <= 0.0 || ir.affixes.is_empty() {
        return None;
    }
    for candidate_tag in [tag_lower, "attack", "all", "skill"] {
        let needle = format!("GemTag:{candidate_tag}");
        for aff in &ir.affixes {
            let start = aff.mod_offset as usize;
            let end = start.saturating_add(aff.mod_len as usize);
            for compiled in ir.mods.get(start..end).unwrap_or(&[]) {
                if compiled.stat_id() == StatId::GemLevelBonus
                    && compiled.tags(&ir.tags).len() == 1
                    && compiled.tags(&ir.tags).iter().any(|t| match *t {
                        Tag::Condition { var_id, neg } => {
                            !neg && ir
                                .tag_strings
                                .get(var_id as usize)
                                .is_some_and(|s| s.eq_ignore_ascii_case(&needle))
                        }
                        _ => false,
                    })
                {
                    let mut m = *compiled;
                    m.value = value;
                    return Some(m);
                }
            }
        }
    }
    None
}

fn is_two_hand_weapon(weapon_type: &str) -> bool {
    matches!(
        weapon_type.to_ascii_lowercase().as_str(),
        "quarterstaff"
            | "staff"
            | "warstaff"
            | "crossbow"
            | "two hand sword"
            | "two hand axe"
            | "two hand mace"
            | "talisman"
    )
}

fn iron_runes_for_weapon(ir: &GameIr, weapon_type: &str, stage: ProgressionStage) -> Vec<String> {
    let count = match stage {
        ProgressionStage::Early => 0,
        ProgressionStage::Mid | ProgressionStage::Late => {
            if is_two_hand_weapon(weapon_type) || weapon_type.eq_ignore_ascii_case("bow") {
                2
            } else {
                1
            }
        }
    };
    if count == 0 || weapon_type == "None" {
        return Vec::new();
    }
    if let Some(iron) = ir.runes.iter().find(|r| {
        r.name.eq_ignore_ascii_case("Iron Rune")
            && (r.slot_type.eq_ignore_ascii_case("Weapon")
                || r.slot_type.eq_ignore_ascii_case("Martial Weapon")
                || r.slot_type.eq_ignore_ascii_case("All"))
            && r.mod_len > 0
    }) {
        return vec![iron.name.clone(); count];
    }
    ir.runes
        .iter()
        .filter(|r| {
            r.slot_type.eq_ignore_ascii_case("Weapon")
                || r.slot_type.eq_ignore_ascii_case("Martial Weapon")
                || r.slot_type.eq_ignore_ascii_case("All")
        })
        .filter(|r| r.mod_len > 0)
        .take(count)
        .map(|r| r.name.clone())
        .collect()
}

fn stage_scale(stage: ProgressionStage) -> f32 {
    match stage {
        ProgressionStage::Early => 0.35,
        ProgressionStage::Mid => 0.80,
        ProgressionStage::Late => 1.0,
    }
}

fn build_weapon_item(
    ir: &GameIr,
    base: Option<&BaseItemIr>,
    weapon_type: &str,
    skill_tag: &str,
    niche: &NicheKey,
    budget: &StageBudget,
) -> ParsedItem {
    let stage = budget.stage;
    let is_2h = is_two_hand_weapon(weapon_type);
    let mut item = match base {
        Some(b) => {
            let mut p = ParsedItem::new(&b.name);
            p.item_type = b.item_type.clone();
            p.required_level = b.req_level;
            p.req_strength = b.req_str;
            p.req_dexterity = b.req_dex;
            p.req_intelligence = b.req_int;
            p.base_weapon = Some(WeaponBaseStats {
                phys_min: b.phys_min,
                phys_max: b.phys_max,
                crit: b.crit_base.max(5.0),
                aps: b.aps_base.max(1.1),
                range: b.range,
            });
            p
        }
        None => {
            let mut p = ParsedItem::new(format!("Rare {weapon_type}"));
            p.item_type = weapon_type.to_string();
            p.required_level = 1;
            p.base_weapon = Some(WeaponBaseStats {
                phys_min: 35.0,
                phys_max: 75.0,
                crit: 7.0,
                aps: 1.4,
                range: 13.0,
            });
            p
        }
    };

    let (flat_min, flat_max, ipd, hybrid_ipd, hybrid_acc, base_crit, atk_spd, plus_lvl) =
        match stage {
            ProgressionStage::Early => (8.0, 15.0, 52.0, 20.0, 45.0, 1.2, 10.0, 1.0),
            ProgressionStage::Mid => (
                if is_2h { 30.0 } else { 22.0 },
                if is_2h { 52.0 } else { 38.0 },
                125.0,
                50.0,
                120.0,
                2.8,
                18.0,
                3.0,
            ),
            ProgressionStage::Late => (
                if is_2h { 48.0 } else { 35.0 },
                if is_2h { 82.0 } else { 60.0 },
                175.0,
                75.0,
                185.0,
                4.5,
                25.0,
                if is_2h && skill_tag == "melee" {
                    5.0
                } else {
                    4.0
                },
            ),
        };

    item.quality = stage_gem_quality(stage);
    item.runes = iron_runes_for_weapon(ir, weapon_type, stage)
        .into_iter()
        .map(RuneSocket::new)
        .collect();
    item.prefix_count = 3;
    item.local_mods = vec![
        cmod(StatId::PhysicalMin, ModType::Base, flat_min),
        cmod(StatId::PhysicalMax, ModType::Base, flat_max),
        cmod(StatId::PhysicalDamage, ModType::Inc, ipd),
        cmod(StatId::PhysicalDamage, ModType::Inc, hybrid_ipd),
        cmod(StatId::CritChance, ModType::Base, base_crit),
        cmod_flags(StatId::Speed, ModType::Inc, atk_spd, ModFlags::Attack),
    ];

    let mut global_mods = vec![cmod(StatId::Accuracy, ModType::Base, hybrid_acc)];
    let mut suffix_count = 2_u8;
    if let Some(lvl_mod) = gem_level_bonus_mod(ir, skill_tag, plus_lvl) {
        global_mods.push(lvl_mod);
        suffix_count = 3;
    } else if niche.offense == OffenseAxis::HitCrit {
        global_mods.push(cmod(
            StatId::CritMultiplier,
            ModType::Base,
            match stage {
                ProgressionStage::Early => 11.0,
                ProgressionStage::Mid => 18.0,
                ProgressionStage::Late => 25.0,
            },
        ));
        suffix_count = 3;
    }
    if niche.offense == OffenseAxis::Poison {
        // Poison preset keeps Chaos/Poison synergy available via weapon_presets.
        item.global_mods = global_mods;
    } else {
        item.global_mods = global_mods;
    }
    item.suffix_count = suffix_count;
    item
}

fn build_offhand_item(
    ir: &GameIr,
    base: Option<&BaseItemIr>,
    off_type: &str,
    niche: &NicheKey,
    budget: &StageBudget,
) -> ParsedItem {
    let stage = budget.stage;
    let scale = stage_scale(stage);
    let mut item = match base {
        Some(b) => {
            let mut p = ParsedItem::new(&b.name);
            p.item_type = b.item_type.clone();
            p.required_level = b.req_level;
            p.req_strength = b.req_str;
            p.req_dexterity = b.req_dex;
            p.req_intelligence = b.req_int;
            p.base_armour = Some(ArmourBaseStats {
                armour: b.armour,
                evasion: b.evasion,
                energy_shield: b.energy_shield,
                ward: 0.0,
                block_chance: b.block_chance,
                spirit: b.spirit,
            });
            p
        }
        None => {
            let mut p = ParsedItem::new(format!("Rare {off_type}"));
            p.item_type = off_type.to_string();
            p.required_level = 1;
            p
        }
    };
    if off_type == "Quiver" {
        let (phys_lo, phys_hi, bow_inc, atk_spd, crit_inc, crit_multi, proj_lvl) = match stage {
            ProgressionStage::Early => (3.0, 7.0, 18.0, 6.0, 14.0, 12.0, 0.0),
            ProgressionStage::Mid => (11.0, 20.0, 42.0, 11.0, 25.0, 24.0, 1.0),
            ProgressionStage::Late => (17.0, 30.0, 56.0, 15.0, 36.0, 34.0, 2.0),
        };
        let bow_damage = CompiledMod {
            keyword_flags: KeywordFlags::Bow.bits(),
            ..cmod(StatId::Damage, ModType::Inc, bow_inc)
        };
        let mut globals = match niche.offense {
            OffenseAxis::Poison => vec![
                cmod(StatId::PhysicalMin, ModType::Base, phys_lo),
                cmod(StatId::PhysicalMax, ModType::Base, phys_hi),
                bow_damage,
                cmod(
                    StatId::ChaosMin,
                    ModType::Base,
                    (12.0 * scale).round().max(2.0),
                ),
                cmod(
                    StatId::ChaosMax,
                    ModType::Base,
                    (26.0 * scale).round().max(5.0),
                ),
                cmod_flags(StatId::Speed, ModType::Inc, atk_spd, ModFlags::Attack),
            ],
            _ => vec![
                cmod(StatId::PhysicalMin, ModType::Base, phys_lo),
                cmod(StatId::PhysicalMax, ModType::Base, phys_hi),
                bow_damage,
                if niche.defense == DefenseAxis::Ci {
                    cmod(StatId::Accuracy, ModType::Base, (450.0 * scale).round())
                } else {
                    cmod(
                        StatId::Life,
                        ModType::Base,
                        (85.0 * scale).round().max(20.0),
                    )
                },
                cmod_flags(StatId::Speed, ModType::Inc, atk_spd, ModFlags::Attack),
                cmod(StatId::CritChance, ModType::Inc, crit_inc),
            ],
        };
        let mut suf = 2_u8;
        if let Some(lvl_mod) = gem_level_bonus_mod(ir, "projectile", proj_lvl) {
            globals.push(lvl_mod);
            suf = 3;
        } else if niche.offense != OffenseAxis::Poison {
            globals.push(cmod(StatId::CritMultiplier, ModType::Inc, crit_multi));
            suf = 3;
        }
        item.prefix_count = 3;
        item.suffix_count = suf;
        item.global_mods = globals;
    } else {
        item.quality = stage_gem_quality(stage);
        item.prefix_count = 3;
        item.suffix_count = 1;
        item.local_mods = vec![
            cmod(StatId::Evasion, ModType::Base, (90.0 * scale).round()),
            cmod(StatId::Evasion, ModType::Inc, (95.0 * scale).round()),
            cmod(StatId::BlockChance, ModType::Base, 8.0),
        ];
        item.global_mods = vec![match niche.defense {
            DefenseAxis::Ci => cmod(StatId::EnergyShield, ModType::Base, (65.0 * scale).round()),
            _ => cmod(StatId::Life, ModType::Base, (85.0 * scale).round()),
        }];
    }
    item
}

fn build_armour_item(
    ir: &GameIr,
    base: Option<&BaseItemIr>,
    slot_type: &str,
    skill_tag: &str,
    niche: &NicheKey,
    budget: &StageBudget,
    mult: u16,
) -> ParsedItem {
    let stage = budget.stage;
    let scale = stage_scale(stage);
    let m = f32::from(mult);
    let mut item = match base {
        Some(b) => {
            let mut p = ParsedItem::new(&b.name);
            p.item_type = b.item_type.clone();
            p.required_level = b.req_level;
            p.req_strength = b.req_str;
            p.req_dexterity = b.req_dex;
            p.req_intelligence = b.req_int;
            p.base_armour = Some(ArmourBaseStats {
                armour: b.armour,
                evasion: b.evasion,
                energy_shield: b.energy_shield,
                ward: 0.0,
                block_chance: b.block_chance,
                spirit: b.spirit,
            });
            p
        }
        None => {
            let mut p = ParsedItem::new(format!("Rare {slot_type}"));
            p.item_type = slot_type.to_string();
            p.required_level = 1;
            p.base_armour = Some(ArmourBaseStats {
                evasion: 120.0 * m,
                energy_shield: 45.0 * m,
                ..ArmourBaseStats::default()
            });
            p
        }
    };

    item.quality = stage_gem_quality(stage);
    item.prefix_count = 3;
    item.suffix_count = 0;

    let is_body = slot_type == "Body Armour";
    let is_gloves = slot_type == "Gloves";
    let is_boots = slot_type == "Boots";

    match niche.defense {
        DefenseAxis::Ci => {
            let flat_es = if is_body {
                (145.0 * scale).round()
            } else if is_gloves {
                (55.0 * scale).round()
            } else {
                (75.0 * scale).round()
            };
            let inc_es = if is_body || slot_type == "Helmet" {
                (105.0 * scale).round()
            } else {
                (95.0 * scale).round()
            };
            item.local_mods = vec![
                cmod(StatId::EnergyShield, ModType::Base, flat_es),
                cmod(StatId::EnergyShield, ModType::Inc, inc_es),
            ];
            if !is_body && !is_gloves && !is_boots {
                item.global_mods
                    .push(cmod(StatId::Mana, ModType::Base, (65.0 * scale).round()));
            }
        }
        DefenseAxis::EvasionEs => {
            let flat_ev = if is_body {
                (150.0 * scale).round()
            } else {
                (95.0 * scale).round()
            };
            let flat_es = if is_body {
                (75.0 * scale).round()
            } else {
                (45.0 * scale).round()
            };
            let inc_def = (95.0 * scale).round();
            item.local_mods = vec![
                cmod(StatId::Evasion, ModType::Base, flat_ev),
                cmod(StatId::EnergyShield, ModType::Base, flat_es),
                cmod(StatId::Evasion, ModType::Inc, inc_def),
                cmod(StatId::EnergyShield, ModType::Inc, inc_def),
            ];
            if !(is_gloves || is_body && stage != ProgressionStage::Early) {
                item.global_mods
                    .push(cmod(StatId::Life, ModType::Base, (95.0 * scale).round()));
            } else if is_body {
                item.global_mods
                    .push(cmod(StatId::Life, ModType::Base, (110.0 * scale).round()));
            }
        }
        DefenseAxis::LifeEvasion => {
            let flat_ar = if is_body {
                (170.0 * scale).round()
            } else {
                (105.0 * scale).round()
            };
            let flat_ev = if is_body {
                (170.0 * scale).round()
            } else {
                (105.0 * scale).round()
            };
            let inc_def = (95.0 * scale).round();
            item.local_mods = vec![
                cmod(StatId::Armour, ModType::Base, flat_ar),
                cmod(StatId::Evasion, ModType::Base, flat_ev),
                cmod(StatId::Armour, ModType::Inc, inc_def),
                cmod(StatId::Evasion, ModType::Inc, inc_def),
            ];
            if !is_gloves {
                item.global_mods.push(cmod(
                    StatId::Life,
                    ModType::Base,
                    (if is_body { 120.0 } else { 95.0 } * scale).round(),
                ));
            }
        }
    }

    if is_boots {
        let ms = match stage {
            ProgressionStage::Early => 15.0,
            ProgressionStage::Mid => 25.0,
            ProgressionStage::Late => 30.0,
        };
        item.global_mods
            .push(cmod(StatId::MovementSpeed, ModType::Inc, ms));
    }

    if is_body && stage != ProgressionStage::Early {
        let body_spirit = match stage {
            ProgressionStage::Early => 0.0,
            ProgressionStage::Mid => 42.0,
            ProgressionStage::Late => 58.0,
        };
        item.global_mods
            .push(cmod(StatId::Spirit, ModType::Base, body_spirit));
    }

    if is_gloves {
        match niche.offense {
            OffenseAxis::Poison => {
                item.global_mods.push(cmod(
                    StatId::PhysicalMin,
                    ModType::Base,
                    (14.0 * scale).round().max(2.0),
                ));
                item.global_mods.push(cmod(
                    StatId::PhysicalMax,
                    ModType::Base,
                    (26.0 * scale).round().max(4.0),
                ));
            }
            _ => {
                item.global_mods.push(cmod(
                    StatId::PhysicalMin,
                    ModType::Base,
                    (15.0 * scale).round().max(2.0),
                ));
                item.global_mods.push(cmod(
                    StatId::PhysicalMax,
                    ModType::Base,
                    (28.0 * scale).round().max(4.0),
                ));
            }
        }
        let glove_ias = match stage {
            ProgressionStage::Early => 6.0,
            ProgressionStage::Mid => 11.0,
            ProgressionStage::Late => 15.0,
        };
        item.global_mods.push(cmod_flags(
            StatId::Speed,
            ModType::Inc,
            glove_ias,
            ModFlags::Attack,
        ));
        item.suffix_count += 1;
        if skill_tag == "melee" && stage != ProgressionStage::Early {
            let glove_lvl = if stage == ProgressionStage::Late {
                2.0
            } else {
                1.0
            };
            if let Some(lvl_mod) = gem_level_bonus_mod(ir, "melee", glove_lvl) {
                item.global_mods.push(lvl_mod);
                item.suffix_count += 1;
            }
        }
    }

    item
}

fn build_jewellery_item(
    ir: &GameIr,
    base: Option<&BaseItemIr>,
    slot_type: &str,
    skill_tag: &str,
    niche: &NicheKey,
    budget: &StageBudget,
) -> ParsedItem {
    let stage = budget.stage;
    let scale = stage_scale(stage);
    let mut item = match base {
        Some(b) => {
            let mut p = ParsedItem::new(&b.name);
            p.item_type = b.item_type.clone();
            p.required_level = b.req_level;
            p.req_strength = b.req_str;
            p.req_dexterity = b.req_dex;
            p.req_intelligence = b.req_int;
            p
        }
        None => {
            let mut p = ParsedItem::new(format!("Rare {slot_type}"));
            p.item_type = slot_type.to_string();
            p.required_level = 1;
            p
        }
    };
    item.prefix_count = 3;
    item.suffix_count = 0;

    let life_or_es = match niche.defense {
        DefenseAxis::Ci => cmod(StatId::EnergyShield, ModType::Base, (70.0 * scale).round()),
        _ => cmod(StatId::Life, ModType::Base, (95.0 * scale).round()),
    };
    item.global_mods.push(life_or_es);

    if slot_type == "Amulet" {
        if stage != ProgressionStage::Early {
            let ammy_spirit = match stage {
                ProgressionStage::Early => 0.0,
                ProgressionStage::Mid => 35.0,
                ProgressionStage::Late => 48.0,
            };
            item.global_mods
                .push(cmod(StatId::Spirit, ModType::Base, ammy_spirit));
            if niche.defense == DefenseAxis::Ci {
                item.global_mods.push(cmod(
                    StatId::EnergyShield,
                    ModType::Inc,
                    (25.0 * scale).round(),
                ));
            } else {
                item.global_mods
                    .push(cmod(StatId::Life, ModType::Inc, (10.0 * scale).round()));
            }
            let ammy_lvl = match stage {
                ProgressionStage::Early => 0.0,
                ProgressionStage::Mid => 2.0,
                ProgressionStage::Late => 3.0,
            };
            if let Some(lvl_mod) = gem_level_bonus_mod(ir, skill_tag, ammy_lvl) {
                item.global_mods.push(lvl_mod);
                item.suffix_count += 1;
            }
            if niche.offense == OffenseAxis::HitCrit {
                let ammy_crit_multi = match stage {
                    ProgressionStage::Early => 0.0,
                    ProgressionStage::Mid => 24.0,
                    ProgressionStage::Late => 38.0,
                };
                item.global_mods
                    .push(cmod(StatId::CritMultiplier, ModType::Inc, ammy_crit_multi));
                item.suffix_count += 1;
            }
        } else {
            item.global_mods
                .push(cmod(StatId::Mana, ModType::Base, (45.0 * scale).round()));
        }
    } else {
        // Belts cannot roll flat physical damage in PoE 2; use flat Armour.
        let dmg_prefix = if slot_type == "Belt" {
            vec![cmod(
                StatId::Armour,
                ModType::Base,
                (60.0 * scale).round().max(10.0),
            )]
        } else {
            match niche.offense {
            OffenseAxis::Poison => vec![
                cmod(
                    StatId::PhysicalMin,
                    ModType::Base,
                    (14.0 * scale).round().max(2.0),
                ),
                cmod(
                    StatId::PhysicalMax,
                    ModType::Base,
                    (26.0 * scale).round().max(4.0),
                ),
                cmod(
                    StatId::ChaosMin,
                    ModType::Base,
                    (12.0 * scale).round().max(2.0),
                ),
                cmod(
                    StatId::ChaosMax,
                    ModType::Base,
                    (24.0 * scale).round().max(4.0),
                ),
            ],
            _ => vec![
                cmod(
                    StatId::PhysicalMin,
                    ModType::Base,
                    (16.0 * scale).round().max(2.0),
                ),
                cmod(
                    StatId::PhysicalMax,
                    ModType::Base,
                    (30.0 * scale).round().max(4.0),
                ),
            ],
            }
        };
        item.global_mods.extend(dmg_prefix);
        item.global_mods
            .push(cmod(StatId::Mana, ModType::Base, (65.0 * scale).round()));
    }
    item
}

fn skill_compatible_with_weapon(skill: &SkillIr, weapon: Option<&ParsedItem>) -> bool {
    if skill.weapon_types.is_empty() {
        return true;
    }
    match weapon {
        Some(w) => {
            let wt = w.item_type.as_str();
            skill.weapon_types.iter().any(|allowed| {
                allowed.eq_ignore_ascii_case(wt)
                    || (wt.eq_ignore_ascii_case("Quarterstaff")
                        && (allowed.eq_ignore_ascii_case("Staff")
                            || allowed.eq_ignore_ascii_case("Warstaff")))
            })
        }
        None => skill
            .weapon_types
            .iter()
            .any(|allowed| allowed.eq_ignore_ascii_case("None")),
    }
}

fn make_aux_skill_input(
    ir: &GameIr,
    skill_id: &str,
    stage: ProgressionStage,
) -> Option<ActiveSkillInput> {
    let skill = find_active_skill(ir, skill_id)?;
    let lvl = clamp_skill_level_for_char(Some(skill), stage.gem_level(), stage.level());
    let mut input = ActiveSkillInput::new(&skill.id, lvl);
    input.quality = stage_gem_quality(stage);
    Some(input)
}

fn sync_earned_conditions(ir: &GameIr, candidate: &mut CandidateBuild) {
    let has_aux = |id: &str| {
        candidate
            .calc_input
            .auxiliary_skills
            .iter()
            .any(|s| s.skill_id == id)
    };
    let has_resonance = candidate
        .shared_nodes
        .iter()
        .chain(&candidate.weapon_set1_nodes)
        .chain(&candidate.weapon_set2_nodes)
        .copied()
        .chain(candidate.disconnected.iter())
        .any(|nid| {
            ir.passive_graph
                .node(nid)
                .is_some_and(|n| n.name == "Resonance")
        });

    // Sniper's Mark is consumed by the next crit (boss-viable at any real crit
    // chance); Combat Frenzy requires a post-support ailment trigger: the
    // main skill must actually be able to Freeze/Electrocute/Pin after its
    // supports (e.g. Elemental Focus blocks Shattering Concoction entirely).
    let ailment_capability = pob_calc::main_skill_ailment_capability(ir, &candidate.calc_input);
    let frenzy_producer = has_aux("SnipersMarkPlayer")
        || (has_aux("CombatFrenzyPlayer") && ailment_capability.any());
    // Only on-hit Power Charge generation is assumed up vs a pinnacle boss;
    // dodge-/kill-/corpse-based producers are not boss-viable charge uptime.
    let power_producer = candidate.main_skill_id == "PowerSiphonPlayer"
        || has_aux("PowerSiphonPlayer");

    let ec = &mut candidate.calc_input.earned_conditions;
    if has_resonance {
        ec.use_power_charges = frenzy_producer;
        ec.use_frenzy_charges = false;
        ec.use_endurance_charges = power_producer;
    } else {
        ec.use_frenzy_charges = frenzy_producer;
        ec.use_power_charges = power_producer;
        ec.use_endurance_charges = false;
    }
    ec.wind_dancer_stacks = if has_aux("WindDancerPlayer") {
        Some(3)
    } else {
        None
    };

    candidate.auxiliary_skill_names = candidate
        .calc_input
        .auxiliary_skills
        .iter()
        .map(|s| s.skill_id.clone())
        .collect();
    candidate.earned_sources.has_despair = has_aux("DespairPlayer");
    candidate.earned_sources.has_assassins_mark = has_aux("AssassinsMarkPlayer");
    candidate.earned_sources.has_snipers_mark = has_aux("SnipersMarkPlayer");
}

fn optimize_auxiliary_skills(
    ir: &GameIr,
    engine: &CalcEngine,
    budget: &StageBudget,
    candidate: &mut CandidateBuild,
    scratch: &mut ScratchEval,
) -> u64 {
    let stage = budget.stage;
    let weapon = candidate.calc_input.items.weapon1.clone();
    let eligible = |id: &str| -> Option<ActiveSkillInput> {
        let skill = find_active_skill(ir, id)?;
        if !skill_compatible_with_weapon(skill, weapon.as_ref()) {
            return None;
        }
        make_aux_skill_input(ir, id, stage)
    };

    // Start fresh from legally eligible auxiliary skills so every choice is
    // strictly earned and within current Spirit / Mark / Curse caps.
    candidate.calc_input.auxiliary_skills.clear();
    sync_earned_conditions(ir, candidate);
    let mut evals = 0_u64;

    let base_calc = engine.evaluate(ir, &candidate.calc_input, scratch);
    evals += 1;
    let mut best_score = fast_scalar_score_from_calc(&base_calc, budget);

    // 1. Choose best 0-Spirit Mark (at most 1).
    if let Some(mark) = eligible("SnipersMarkPlayer") {
        let mut trial = candidate.clone();
        trial.calc_input.auxiliary_skills.push(mark);
        sync_earned_conditions(ir, &mut trial);
        let calc = engine.evaluate(ir, &trial.calc_input, scratch);
        evals += 1;
        let score = fast_scalar_score_from_calc(&calc, budget);
        if calc.spirit_unreserved >= 0.0 && calc.legality.is_legal() && score > best_score {
            *candidate = trial;
            best_score = score;
        }
    }

    // 2. Choose best 0-Spirit Curse (at most 1).
    let curse_candidates: &[&str] = match candidate.niche.offense {
        OffenseAxis::Poison => &[
            "DespairPlayer",
            "VulnerabilityPlayer",
            "ElementalWeaknessPlayer",
        ],
        _ => &[
            "ElementalWeaknessPlayer",
            "VulnerabilityPlayer",
            "DespairPlayer",
        ],
    };
    let mut best_curse: Option<(f64, CandidateBuild)> = None;
    for &cid in curse_candidates {
        let Some(curse) = eligible(cid) else {
            continue;
        };
        let mut trial = candidate.clone();
        trial.calc_input.auxiliary_skills.push(curse);
        sync_earned_conditions(ir, &mut trial);
        let calc = engine.evaluate(ir, &trial.calc_input, scratch);
        evals += 1;
        let score = fast_scalar_score_from_calc(&calc, budget);
        if calc.spirit_unreserved >= 0.0
            && calc.legality.is_legal()
            && score > best_score
            && best_curse.as_ref().is_none_or(|(bs, _)| score > *bs)
        {
            best_curse = Some((score, trial));
        }
    }
    if let Some((score, next_cand)) = best_curse {
        *candidate = next_cand;
        best_score = score;
    }

    // 3. Greedily add Spirit-reserving buffs/heralds/charge generators within `spirit_unreserved >= 0.0`.
    let spirit_bundles: &[&[&str]] = match candidate.niche.offense {
        OffenseAxis::Poison => &[
            &["WindDancerPlayer"],
            &["CombatFrenzyPlayer", "ChargeRegulationPlayer"],
            &["ChargeRegulationPlayer"],
            &["HeraldOfPlaguePlayer"],
            &["GhostDancePlayer"],
            &["LingeringIllusionPlayer"],
            &["CombatFrenzyPlayer"],
        ],
        _ => &[
            &["CombatFrenzyPlayer", "ChargeRegulationPlayer"],
            &["ChargeRegulationPlayer"],
            &["LingeringIllusionPlayer"],
            &["WindDancerPlayer"],
            &["HeraldOfThunderPlayer"],
            &["HeraldOfIcePlayer"],
            &["HeraldOfAshPlayer"],
            &["GhostDancePlayer"],
            &["CombatFrenzyPlayer"],
        ],
    };

    for _ in 0..6 {
        let cur_calc = engine.evaluate(ir, &candidate.calc_input, scratch);
        evals += 1;
        if cur_calc.spirit_unreserved < 25.0 {
            break;
        }
        let mut best_step: Option<(f64, CandidateBuild)> = None;
        for &bundle in spirit_bundles {
            let to_add: Vec<ActiveSkillInput> = bundle
                .iter()
                .filter(|&&id| {
                    !candidate
                        .calc_input
                        .auxiliary_skills
                        .iter()
                        .any(|s| s.skill_id == id)
                })
                .filter_map(|&id| eligible(id))
                .collect();
            if to_add.len() != bundle.len() || to_add.is_empty() {
                continue;
            }
            let mut trial = candidate.clone();
            trial.calc_input.auxiliary_skills.extend(to_add);
            sync_earned_conditions(ir, &mut trial);
            let calc = engine.evaluate(ir, &trial.calc_input, scratch);
            evals += 1;
            if calc.spirit_unreserved < 0.0 || !calc.legality.is_legal() {
                continue;
            }
            let score = fast_scalar_score_from_calc(&calc, budget);
            let accept_tie = candidate.niche.offense == OffenseAxis::Poison
                && bundle == ["HeraldOfPlaguePlayer"]
                && score >= best_score - 1e-6;
            if (score > best_score || accept_tie)
                && best_step.as_ref().is_none_or(|(bs, _)| score > *bs)
            {
                best_step = Some((score, trial));
            }
        }
        let Some((score, next_cand)) = best_step else {
            break;
        };
        *candidate = next_cand;
        best_score = score;
    }

    // Safety guard: never leave negative unreserved Spirit if gear/ascendancy changed.
    loop {
        let check = engine.evaluate(ir, &candidate.calc_input, scratch);
        evals += 1;
        if check.spirit_unreserved >= 0.0 || candidate.calc_input.auxiliary_skills.is_empty() {
            break;
        }
        candidate.calc_input.auxiliary_skills.pop();
        sync_earned_conditions(ir, candidate);
    }

    evals
}

fn slot_for_unique_type(item_type: &str) -> Option<ItemSlot> {
    match item_type {
        "Helmet" => Some(ItemSlot::Helmet),
        "Body Armour" => Some(ItemSlot::BodyArmour),
        "Gloves" => Some(ItemSlot::Gloves),
        "Boots" => Some(ItemSlot::Boots),
        "Amulet" => Some(ItemSlot::Amulet),
        "Ring" => Some(ItemSlot::Ring2),
        "Belt" => Some(ItemSlot::Belt),
        "Bow" | "Crossbow" | "Staff" | "Wand" | "Sceptre" | "Spear" | "Talisman"
        | "Quarterstaff" | "Dagger" | "Claw" | "Sword" | "Axe" | "Mace"
        | "One Hand Mace" | "Two Hand Mace" | "Two Hand Sword" | "Two Hand Axe"
        | "Flail" | "Warstaff" => Some(ItemSlot::Weapon1),
        "Shield" | "Buckler" | "Focus" | "Quiver" => Some(ItemSlot::Weapon2),
        _ => None,
    }
}

fn equip_ir_unique(
    candidate: &mut CandidateBuild,
    ir: &GameIr,
    unique: &pob_ir::schema::UniqueItemIr,
    slot: ItemSlot,
    max_uniques: usize,
) -> bool {
    let currently_equipped = candidate
        .calc_input
        .items
        .iter()
        .filter(|(_, item)| item.is_unique)
        .count();
    let replacing_unique = candidate
        .calc_input
        .items
        .get(slot)
        .is_some_and(|item| item.is_unique);
    if !replacing_unique && currently_equipped >= max_uniques {
        return false;
    }

    let start = unique.mod_offset as usize;
    let end = start.saturating_add(unique.mod_len as usize);
    let mods = ir.mods.get(start..end).unwrap_or(&[]);
    let mut local_mods = Vec::new();
    let mut global_mods = Vec::new();
    for m in mods {
        let stat_name = ir.stat_name(m.stat);
        let local = match slot {
            ItemSlot::Weapon1 => pob_calc::weapon::is_local_weapon_stat(stat_name),
            ItemSlot::Weapon2 => {
                if unique.item_type.eq_ignore_ascii_case("Quiver") {
                    false
                } else {
                    pob_calc::weapon::is_local_armour_stat(stat_name)
                }
            }
            ItemSlot::Helmet
            | ItemSlot::BodyArmour
            | ItemSlot::Gloves
            | ItemSlot::Boots => pob_calc::weapon::is_local_armour_stat(stat_name),
            _ => false,
        };
        if local {
            local_mods.push(*m);
        } else {
            global_mods.push(*m);
        }
    }

    let mut item = ParsedItem::new(&unique.base_name);
    item.item_type = unique.item_type.clone();
    item.is_unique = true;
    item.unique_name = unique.name.clone();
    item.required_level = ir
        .bases
        .iter()
        .find(|b| b.name.eq_ignore_ascii_case(&unique.base_name))
        .map_or(1, |b| b.req_level);
    item.local_mods = local_mods;
    item.global_mods = global_mods;

    *slot_mut(&mut candidate.calc_input.items, slot) = Some(item);
    if !candidate
        .unique_names
        .iter()
        .any(|u| u.eq_ignore_ascii_case(&unique.name))
    {
        candidate.unique_names.push(unique.name.clone());
    }
    true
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

fn cmod(stat: StatId, mod_type: ModType, value: f32) -> CompiledMod {
    cmod_flags(stat, mod_type, value, ModFlags::empty())
}

fn cmod_flags(stat: StatId, mod_type: ModType, value: f32, flags: ModFlags) -> CompiledMod {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SuffixPoolTax;
    use std::path::Path;

    fn concoction_candidate(with_elemental_focus: bool) -> CandidateBuild {
        let mut calc_input = CalcBuildInput::new(95, 2);
        calc_input.ascendancy_id = 2;
        let mut main = ActiveSkillInput::new("ShatteringConcoctionPlayer", 20);
        if with_elemental_focus {
            main.supports
                .push(SupportGemInput::new("SupportElementalFocusPlayer", 1));
        }
        calc_input.main_skill = main;
        calc_input.auxiliary_skills = vec![ActiveSkillInput::new("CombatFrenzyPlayer", 20)];
        CandidateBuild {
            id: "test-concoction".to_string(),
            stage: ProgressionStage::Late,
            niche: NicheKey {
                main_skill: "ShatteringConcoctionPlayer".to_string(),
                class_id: 2,
                ascendancy_id: 2,
                offense: OffenseAxis::HitCrit,
                defense: DefenseAxis::EvasionEs,
            },
            class_id: 2,
            ascendancy_id: 2,
            level: 95,
            main_skill_id: "ShatteringConcoctionPlayer".to_string(),
            main_skill_name: "Shattering Concoction".to_string(),
            support_names: Vec::new(),
            shared_nodes: Vec::new(),
            weapon_set1_nodes: Vec::new(),
            weapon_set2_nodes: Vec::new(),
            ascendancy_nodes: Vec::new(),
            auxiliary_skill_names: Vec::new(),
            disconnected: DisconnectedAllocations::default(),
            highway_pool: HighwayAttributePool::default(),
            jewel_radii: Vec::new(),
            affix_picks: Vec::new(),
            unique_names: Vec::new(),
            weapon_base: "Unarmed".to_string(),
            suffix_tax: SuffixPoolTax::default(),
            earned_sources: EarnedSources::default(),
            calc_input,
        }
    }

    #[test]
    fn combat_frenzy_earns_zero_charges_with_elemental_focus() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let ir = pob_ir::loader::deserialize_ir(&root.join("data/ir.rkyv")).expect("IR");
        let engine = CalcEngine::new();
        let mut scratch = ScratchEval::new();

        let mut blocked = concoction_candidate(true);
        sync_earned_conditions(&ir, &mut blocked);
        assert!(
            !blocked.calc_input.earned_conditions.use_frenzy_charges,
            "Combat Frenzy must not be earned when Elemental Focus blocks Freeze"
        );
        let calc = engine.evaluate(&ir, &blocked.calc_input, &mut scratch);
        assert_eq!(calc.frenzy_charges, 0.0);
        assert!(!calc.can_inflict_freeze);

        let mut allowed = concoction_candidate(false);
        sync_earned_conditions(&ir, &mut allowed);
        assert!(
            allowed.calc_input.earned_conditions.use_frenzy_charges,
            "Combat Frenzy should be earned when the Cold Concoction can Freeze"
        );
        let calc = engine.evaluate(&ir, &allowed.calc_input, &mut scratch);
        assert!(calc.frenzy_charges > 0.0);
    }
}
