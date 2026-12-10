//! Multi-core Shadow build optimizer, 2-piece synergy screening, and coupled
//! Early -> Mid -> Late progression solver.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::time::Instant;

use pob_calc::{
    ActiveSkillInput, ArmourBaseStats, CalcBuildInput, CompiledMod, EquipmentSet, ModType,
    ParsedItem, QuestRewards, StatId, WeaponBaseStats,
};
use pob_ir::GameIr;
use pob_sim::{EarnedSources, SimConfig};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use rustc_hash::FxHashSet;

use crate::bcd::{
    BcdOutcome, discover_jewel_radii, resolve_class_for_niche, run_bcd_with_tree,
};
use crate::contract::ContractedTree;
use crate::map_elites::{MapElitesArchive, shadow_niche_grid};
use crate::prune::{
    PrunedSearchSpace, prune_affixes, prune_passives, prune_supports, prune_uniques,
};
use crate::synergy::{SynergyPiece, screen_synergy_pairs};
use crate::types::{
    CandidateBuild, DefenseAxis, EvaluatedCandidate, JewelRadiusMod, NicheKey, OffenseAxis,
    OptimizationResult, OptimizerConfig, ProgressionPlan, ProgressionStage, StageBudget,
};

/// Count passive nodes allocated in `a` that are not allocated in `b`.
#[must_use]
pub fn respec_count(a: &CandidateBuild, b: &CandidateBuild) -> usize {
    let nodes_a: FxHashSet<u32> = a
        .shared_nodes
        .iter()
        .chain(&a.weapon_set1_nodes)
        .chain(&a.weapon_set2_nodes)
        .copied()
        .collect();
    let nodes_b: FxHashSet<u32> = b
        .shared_nodes
        .iter()
        .chain(&b.weapon_set1_nodes)
        .chain(&b.weapon_set2_nodes)
        .copied()
        .collect();

    nodes_a.iter().filter(|nid| !nodes_b.contains(nid)).count()
}

/// Fraction of `a`'s support gems retained in `b` (`0.0..=1.0`).
#[must_use]
pub fn support_overlap(a: &CandidateBuild, b: &CandidateBuild) -> f64 {
    if a.support_names.is_empty() {
        return 1.0;
    }
    let retained = a
        .support_names
        .iter()
        .filter(|sup| b.support_names.iter().any(|other| other == *sup))
        .count();
    (retained as f64) / (a.support_names.len() as f64)
}

/// Run deterministic seeded multi-core optimization across Shadow-scope
/// MAP-Elites niches and all three progression stages (`Early`, `Mid`, `Late`).
#[must_use]
pub fn optimize_shadow_builds(ir: &GameIr, config: &OptimizerConfig) -> OptimizationResult {
    let started = Instant::now();
    let mut niches = shadow_niche_grid(ir);
    if let Some(filter) = &config.main_skill_filter {
        niches.retain(|n| {
            n.main_skill == *filter
                || ir.skills
                    .iter()
                    .any(|s| s.id == n.main_skill && s.name.eq_ignore_ascii_case(filter))
        });
        if niches.is_empty()
            && let Some(skill) = ir.skills.iter().find(|s| {
                !s.is_support
                    && (s.id == *filter || s.name.eq_ignore_ascii_case(filter))
            })
        {
            // Locked skill outside the Shadow grid (e.g. a human reference
            // caster): sweep it across every class/ascendancy pairing.
            for class in &ir.passive_graph.classes {
                for asc in class.ascendancies.iter().take(2) {
                    niches.push(NicheKey {
                        main_skill: skill.id.clone(),
                        class_id: class.class_id,
                        ascendancy_id: u32::from(asc.ascend_id),
                        offense: OffenseAxis::HitCrit,
                        defense: DefenseAxis::EvasionEs,
                    });
                }
            }
        }
    }

    // 1. Pre-search 2-piece superadditive synergy screening.
    let screening_baseline = build_synergy_baseline(ir, niches.first());
    let late_budget = StageBudget::for_stage(ProgressionStage::Late);
    let sim_cfg = SimConfig {
        seed: config.seed,
        shadow_overlay: config.shadow_overlay.clone(),
        ..SimConfig::default()
    };
    let (synergy_pairs, synergy_pieces, mut total_evals) =
        screen_synergy_pairs(ir, &screening_baseline, &late_budget, &sim_cfg, 0.05);

    // 2. Build deterministic task list across (niche, stage).
    let stages: Vec<ProgressionStage> = config.stage_filter.map_or_else(
        || ProgressionStage::all().to_vec(),
        |s| vec![s],
    );
    let mut tasks: Vec<(usize, NicheKey, ProgressionStage)> =
        Vec::with_capacity(niches.len() * stages.len());
    for niche in &niches {
        for &stage in &stages {
            let task_idx = tasks.len();
            tasks.push((task_idx, niche.clone(), stage));
        }
    }

    // 3. Precompute ContractedTrees once per unique (class_start, ascendancy, offense, defense, allow_jewel_radius)
    // and evaluate all (niche, stage) tasks in a bounded rayon thread pool.
    let num_threads = config.threads.clamp(1, 6);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build();

    #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
    struct TreeCacheKey {
        class_id: u32,
        class_start: u32,
        ascendancy_id: u32,
        offense: OffenseAxis,
        defense: DefenseAxis,
        allow_jewel_radius: bool,
    }

    let mut tree_specs: BTreeMap<TreeCacheKey, (NicheKey, Vec<JewelRadiusMod>)> = BTreeMap::new();
    for niche in &niches {
        let (class_id, class_start) = resolve_class_for_niche(ir, niche);
        for allow_jewel_radius in [false, true] {
            let key = TreeCacheKey {
                class_id,
                class_start,
                ascendancy_id: niche.ascendancy_id,
                offense: niche.offense,
                defense: niche.defense,
                allow_jewel_radius,
            };
            tree_specs.entry(key).or_insert_with(|| {
                let dummy_budget = StageBudget::for_stage(if allow_jewel_radius {
                    ProgressionStage::Late
                } else {
                    ProgressionStage::Early
                });
                let radii = discover_jewel_radii(ir, class_start, &dummy_budget);
                (niche.clone(), radii)
            });
        }
    }
    let tree_spec_list: Vec<(TreeCacheKey, NicheKey, Vec<JewelRadiusMod>)> = tree_specs
        .into_iter()
        .map(|(k, (n, r))| (k, n, r))
        .collect();

    let build_tree_item = |(key, sample_niche, radii): &(TreeCacheKey, NicheKey, Vec<JewelRadiusMod>)| {
        let tree = ContractedTree::build(
            ir,
            key.class_start,
            sample_niche,
            config.max_terminals.max(16),
            radii,
        );
        (key.clone(), radii.clone(), tree)
    };

    let built_trees: Vec<(TreeCacheKey, Vec<JewelRadiusMod>, ContractedTree)> = match &pool {
        Ok(thread_pool) => thread_pool.install(|| tree_spec_list.par_iter().map(build_tree_item).collect()),
        Err(_) => tree_spec_list.iter().map(build_tree_item).collect(),
    };
    let tree_cache: BTreeMap<TreeCacheKey, (Vec<JewelRadiusMod>, ContractedTree)> = built_trees
        .into_iter()
        .map(|(k, r, t)| (k, (r, t)))
        .collect();

    type SupportCacheKey = (String, OffenseAxis, DefenseAxis, ProgressionStage);
    type SupportCacheVal = (Vec<String>, usize);
    let mut passive_cache: BTreeMap<(u32, OffenseAxis, DefenseAxis), (Vec<u32>, usize)> =
        BTreeMap::new();
    let mut affix_cache: BTreeMap<(OffenseAxis, DefenseAxis, ProgressionStage), (Vec<usize>, usize)> =
        BTreeMap::new();
    let mut unique_cache: BTreeMap<(OffenseAxis, DefenseAxis), Vec<usize>> = BTreeMap::new();
    let mut support_cache: BTreeMap<SupportCacheKey, SupportCacheVal> = BTreeMap::new();
    for (_, niche, stage) in &tasks {
        let budget = StageBudget::for_stage(*stage);
        passive_cache
            .entry((niche.ascendancy_id, niche.offense, niche.defense))
            .or_insert_with(|| prune_passives(ir, niche));
        affix_cache
            .entry((niche.offense, niche.defense, *stage))
            .or_insert_with(|| prune_affixes(ir, niche, &budget));
        unique_cache
            .entry((niche.offense, niche.defense))
            .or_insert_with(|| prune_uniques(ir, niche));
        support_cache
            .entry((niche.main_skill.clone(), niche.offense, niche.defense, *stage))
            .or_insert_with(|| prune_supports(ir, niche, &budget, config.top_support_candidates));
    }

    let run_task = |(task_idx, niche, stage): &(usize, NicheKey, ProgressionStage)| -> (usize, NicheKey, ProgressionStage, BcdOutcome) {
        let budget = StageBudget::for_stage(*stage);
        let (relevant_nodes, stripped_nodes) =
            &passive_cache[&(niche.ascendancy_id, niche.offense, niche.defense)];
        let (candidate_affix_indices, stripped_affixes) =
            &affix_cache[&(niche.offense, niche.defense, *stage)];
        let candidate_unique_indices = &unique_cache[&(niche.offense, niche.defense)];
        let (candidate_supports, stripped_supports) = &support_cache[&(
            niche.main_skill.clone(),
            niche.offense,
            niche.defense,
            *stage,
        )];
        let pruned = PrunedSearchSpace {
            relevant_nodes: relevant_nodes.clone(),
            candidate_supports: candidate_supports.clone(),
            candidate_affix_indices: candidate_affix_indices.clone(),
            candidate_unique_indices: candidate_unique_indices.clone(),
            stripped_nodes: *stripped_nodes,
            stripped_supports: *stripped_supports,
            stripped_affixes: *stripped_affixes,
        };
        let (class_id, class_start) = resolve_class_for_niche(ir, niche);
        let tree_key = TreeCacheKey {
            class_id,
            class_start,
            ascendancy_id: niche.ascendancy_id,
            offense: niche.offense,
            defense: niche.defense,
            allow_jewel_radius: budget.allow_jewel_radius,
        };
        let (radii, contracted) = &tree_cache[&tree_key];
        let task_seed = config
            .seed
            .wrapping_add((*task_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rng = ChaCha8Rng::seed_from_u64(task_seed);
        let outcome = run_bcd_with_tree(
            ir,
            niche,
            *stage,
            class_id,
            class_start,
            radii,
            contracted,
            &pruned,
            &synergy_pairs,
            &synergy_pieces,
            config,
            &mut rng,
        );
        (*task_idx, niche.clone(), *stage, outcome)
    };

    let mut outcomes: Vec<(usize, NicheKey, ProgressionStage, BcdOutcome)> = match pool {
        Ok(thread_pool) => thread_pool.install(|| tasks.par_iter().map(run_task).collect()),
        Err(_) => tasks.iter().map(run_task).collect(),
    };
    outcomes.sort_by_key(|(idx, _, _, _)| *idx);

    // 4. Populate MAP-Elites archive and per-stage pools in deterministic order.
    let mut archive = MapElitesArchive::new();
    let mut per_niche_stages: BTreeMap<NicheKey, [Option<EvaluatedCandidate>; 3]> = BTreeMap::new();
    let mut early_pool: Vec<EvaluatedCandidate> = Vec::new();
    let mut mid_pool: Vec<EvaluatedCandidate> = Vec::new();
    let mut late_pool: Vec<EvaluatedCandidate> = Vec::new();

    for (_, niche, stage, outcome) in outcomes {
        total_evals += outcome.evaluations_performed;
        for snap in outcome.cycle_snapshots {
            archive.insert(snap);
        }
        let best = outcome.best;
        archive.insert(best.clone());

        let slot = match stage {
            ProgressionStage::Early => {
                early_pool.push(best.clone());
                0
            }
            ProgressionStage::Mid => {
                mid_pool.push(best.clone());
                1
            }
            ProgressionStage::Late => {
                late_pool.push(best.clone());
                2
            }
        };
        per_niche_stages.entry(niche).or_insert([None, None, None])[slot] = Some(best);
    }

    // 5. Solve Early -> Mid -> Late jointly with transition continuity penalties.
    let progression_plan = select_coupled_progression_plan(
        &per_niche_stages,
        &early_pool,
        &mid_pool,
        &late_pool,
        config,
    );

    let pareto_frontier = archive.pareto_frontier();
    let map_elites = archive.into_elite_cells();
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

    OptimizationResult {
        seed: config.seed,
        elapsed_ms,
        evaluations_performed: total_evals,
        pareto_frontier,
        map_elites,
        synergy_pairs,
        progression_plan,
    }
}

fn select_coupled_progression_plan(
    per_niche_stages: &BTreeMap<NicheKey, [Option<EvaluatedCandidate>; 3]>,
    early_pool: &[EvaluatedCandidate],
    mid_pool: &[EvaluatedCandidate],
    late_pool: &[EvaluatedCandidate],
    config: &OptimizerConfig,
) -> ProgressionPlan {
    let mut candidates: Vec<ProgressionPlan> = Vec::new();

    // Same-niche triples first (naturally low respec cost & high support continuity).
    for triple in per_niche_stages.values() {
        if let [Some(e), Some(m), Some(l)] = triple {
            candidates.push(score_triple(e, m, l, config));
        }
    }

    // Also inspect top-K cross-niche combinations (e.g. LifeEvasion Early -> CI Late).
    let top_e = top_k_for_stage(early_pool, 6);
    let top_m = top_k_for_stage(mid_pool, 6);
    let top_l = top_k_for_stage(late_pool, 6);

    for e in &top_e {
        for m in &top_m {
            for l in &top_l {
                candidates.push(score_triple(e, m, l, config));
            }
        }
    }

    // Stage-filtered sweeps (e.g. a locked `--stage late` run) leave some
    // pools empty: fill missing slots with the best available candidate so
    // the plan still surfaces the swept stage's winner.
    if candidates.is_empty() {
        let best_of = |pool: &[EvaluatedCandidate]| top_k_for_stage(pool, 1).into_iter().next();
        if let Some(any) = best_of(early_pool)
            .or_else(|| best_of(mid_pool))
            .or_else(|| best_of(late_pool))
        {
            let e = best_of(early_pool).unwrap_or_else(|| any.clone());
            let m = best_of(mid_pool).unwrap_or_else(|| any.clone());
            let l = best_of(late_pool).unwrap_or_else(|| any.clone());
            candidates.push(score_triple(&e, &m, &l, config));
        }
    }

    candidates
        .into_iter()
        .max_by(|a, b| {
            let a_feas = a.early.eval.feasible && a.mid.eval.feasible && a.late.eval.feasible;
            let b_feas = b.early.eval.feasible && b.mid.eval.feasible && b.late.eval.feasible;
            a_feas
                .cmp(&b_feas)
                .then_with(|| {
                    a.coupled_score
                        .partial_cmp(&b.coupled_score)
                        .unwrap_or(Ordering::Equal)
                })
                .then_with(|| b.late.candidate.id.cmp(&a.late.candidate.id))
        })
        .expect("at least one Early/Mid/Late candidate exists")
}

fn top_k_for_stage(pool: &[EvaluatedCandidate], k: usize) -> Vec<EvaluatedCandidate> {
    let mut sorted = pool.to_vec();
    sorted.sort_by(|a, b| {
        b.eval
            .feasible
            .cmp(&a.eval.feasible)
            .then_with(|| {
                b.eval
                    .scalar_score
                    .partial_cmp(&a.eval.scalar_score)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| a.candidate.id.cmp(&b.candidate.id))
    });
    sorted.truncate(k);
    sorted
}

fn score_triple(
    early: &EvaluatedCandidate,
    mid: &EvaluatedCandidate,
    late: &EvaluatedCandidate,
    config: &OptimizerConfig,
) -> ProgressionPlan {
    let respec_early_to_mid = respec_count(&early.candidate, &mid.candidate);
    let respec_mid_to_late = respec_count(&mid.candidate, &late.candidate);
    let support_overlap_early_to_mid = support_overlap(&early.candidate, &mid.candidate);
    let support_overlap_mid_to_late = support_overlap(&mid.candidate, &late.candidate);

    let respec_penalty = config.respec_gold_penalty_per_node
        * ((respec_early_to_mid + respec_mid_to_late) as f64);
    let disc_penalty = config.support_discontinuity_penalty
        * ((1.0 - support_overlap_early_to_mid) + (1.0 - support_overlap_mid_to_late));

    let coupled_score = early.eval.scalar_score
        + mid.eval.scalar_score
        + late.eval.scalar_score
        - respec_penalty
        - disc_penalty;

    ProgressionPlan {
        early: early.clone(),
        mid: mid.clone(),
        late: late.clone(),
        respec_early_to_mid,
        respec_mid_to_late,
        support_overlap_early_to_mid,
        support_overlap_mid_to_late,
        coupled_score,
    }
}

fn build_synergy_baseline(ir: &GameIr, first_niche: Option<&NicheKey>) -> CandidateBuild {
    let default_class = ir
        .passive_graph
        .classes
        .iter()
        .find(|c| matches!(c.name.as_str(), "Monk" | "Ranger" | "Huntress" | "Shadow"))
        .or_else(|| ir.passive_graph.classes.first());
    let default_class_id = default_class.map_or(0, |c| c.class_id);
    let niche = first_niche.cloned().unwrap_or_else(|| NicheKey {
        main_skill: "TempestFlurryPlayer".to_string(),
        class_id: default_class_id,
        ascendancy_id: 0,
        offense: OffenseAxis::HitCrit,
        defense: DefenseAxis::EvasionEs,
    });
    let (class_id, _) = resolve_class_for_niche(ir, &niche);

    let mut weapon = ParsedItem::new("Baseline Quarterstaff");
    weapon.item_type = "Quarterstaff".to_string();
    weapon.base_weapon = Some(WeaponBaseStats {
        phys_min: 70.0,
        phys_max: 140.0,
        crit: 7.0,
        aps: 1.4,
        range: 13.0,
    });

    let mut body = ParsedItem::new("Baseline Coat");
    body.item_type = "Body Armour".to_string();
    body.base_armour = Some(ArmourBaseStats {
        evasion: 350.0,
        energy_shield: 120.0,
        ..ArmourBaseStats::default()
    });
    body.global_mods = vec![
        cmod(StatId::FireResist, ModType::Base, 90.0),
        cmod(StatId::ColdResist, ModType::Base, 90.0),
        cmod(StatId::LightningResist, ModType::Base, 90.0),
        cmod(StatId::ChaosResist, ModType::Base, 20.0),
        cmod(StatId::Life, ModType::Base, 550.0),
    ];

    let ascendancy_nodes = crate::contract::select_best_ascendancy_nodes(
        ir,
        class_id,
        niche.ascendancy_id,
        &niche,
        8,
    );

    let mut input = CalcBuildInput::new(95, class_id);
    input.ascendancy_id = niche.ascendancy_id;
    input.ascendancy_nodes = ascendancy_nodes.clone();
    input.quest_rewards = QuestRewards::campaign();
    input.main_skill = ActiveSkillInput::new(&niche.main_skill, 20);
    input.main_skill.quality = 20;
    input.items = EquipmentSet {
        weapon1: Some(weapon),
        body_armour: Some(body),
        ..EquipmentSet::default()
    };

    CandidateBuild {
        id: "synergy-baseline".to_string(),
        stage: ProgressionStage::Late,
        niche: niche.clone(),
        class_id,
        ascendancy_id: niche.ascendancy_id,
        level: 95,
        main_skill_id: niche.main_skill.clone(),
        main_skill_name: niche.main_skill,
        support_names: Vec::new(),
        shared_nodes: Vec::new(),
        weapon_set1_nodes: Vec::new(),
        weapon_set2_nodes: Vec::new(),
        ascendancy_nodes,
        auxiliary_skill_names: Vec::new(),
        disconnected: Default::default(),
        highway_pool: Default::default(),
        jewel_radii: Vec::new(),
        affix_picks: Vec::new(),
        unique_names: Vec::new(),
        weapon_base: "Baseline Quarterstaff".to_string(),
        suffix_tax: Default::default(),
        earned_sources: EarnedSources::default(),
        calc_input: input,
    }
}

fn cmod(stat: StatId, mod_type: ModType, value: f32) -> CompiledMod {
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

// Re-export SynergyPiece internally for tests if needed.
#[allow(dead_code)]
fn _uses_synergy_piece(_p: &SynergyPiece) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SuffixPoolTax;

    fn dummy_cand(nodes: Vec<u32>, supports: Vec<&str>) -> CandidateBuild {
        CandidateBuild {
            id: "d".to_string(),
            stage: ProgressionStage::Early,
            niche: NicheKey {
                main_skill: "S".to_string(),
                class_id: 10,
                ascendancy_id: 1,
                offense: OffenseAxis::HitCrit,
                defense: DefenseAxis::EvasionEs,
            },
            class_id: 10,
            ascendancy_id: 1,
            level: 28,
            main_skill_id: "S".to_string(),
            main_skill_name: "S".to_string(),
            support_names: supports.into_iter().map(str::to_string).collect(),
            shared_nodes: nodes,
            weapon_set1_nodes: Vec::new(),
            weapon_set2_nodes: Vec::new(),
            ascendancy_nodes: Vec::new(),
            auxiliary_skill_names: Vec::new(),
            disconnected: Default::default(),
            highway_pool: Default::default(),
            jewel_radii: Vec::new(),
            affix_picks: Vec::new(),
            unique_names: Vec::new(),
            weapon_base: String::new(),
            suffix_tax: SuffixPoolTax::default(),
            earned_sources: EarnedSources::default(),
            calc_input: CalcBuildInput::default(),
        }
    }

    #[test]
    fn respec_count_and_support_overlap_match_transition_rules() {
        let early = dummy_cand(vec![1, 2, 3, 4], vec!["A", "B", "C"]);
        let mid = dummy_cand(vec![1, 2, 4, 5, 6], vec!["A", "B", "D", "E"]);
        assert_eq!(respec_count(&early, &mid), 1); // node 3 dropped
        assert!((support_overlap(&early, &mid) - (2.0 / 3.0)).abs() < 1e-9);
    }
}
