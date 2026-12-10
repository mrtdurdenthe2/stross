//! MAP-Elites quality-diversity archive and Pareto frontier extraction.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use pob_ir::GameIr;

use crate::types::{
    DefenseAxis, EliteCell, EvaluatedCandidate, NicheKey, OffenseAxis, ProgressionStage,
};

const MAX_PARETO_POOL: usize = 128;

/// Quality-diversity MAP-Elites archive keyed by ([`NicheKey`], stage).
///
/// Scalars are stage-relative (each stage scores against its own reference
/// DPS/EHP), so stages must not compete for the same cell: an Early winner
/// would otherwise always evict the Late winner of its niche.
#[derive(Debug, Clone, Default)]
pub struct MapElitesArchive {
    cells: BTreeMap<(NicheKey, ProgressionStage), EvaluatedCandidate>,
    pareto_pool: Vec<EvaluatedCandidate>,
}

impl MapElitesArchive {
    /// Construct an empty MAP-Elites archive.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of occupied niche cells.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cells.len()
    }

    /// Whether the archive has no occupied cells.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// Read-only view of all occupied cells in deterministic key order.
    #[must_use]
    pub fn cells(&self) -> &BTreeMap<(NicheKey, ProgressionStage), EvaluatedCandidate> {
        &self.cells
    }

    /// Iterate over `((NicheKey, ProgressionStage), EvaluatedCandidate)` pairs in deterministic order.
    pub fn iter(
        &self,
    ) -> impl Iterator<Item = (&(NicheKey, ProgressionStage), &EvaluatedCandidate)> {
        self.cells.iter()
    }

    /// Look up the winning candidate for a specific niche and stage.
    #[must_use]
    pub fn best_for_niche_stage(
        &self,
        niche: &NicheKey,
        stage: ProgressionStage,
    ) -> Option<&EvaluatedCandidate> {
        self.cells.get(&(niche.clone(), stage))
    }

    /// Export all occupied cells as sorted [`EliteCell`] records.
    #[must_use]
    pub fn into_elite_cells(&self) -> Vec<EliteCell> {
        self.cells
            .iter()
            .map(|((niche, _stage), winner)| EliteCell {
                niche: niche.clone(),
                winner: winner.clone(),
            })
            .collect()
    }

    /// Insert an evaluated candidate into its niche cell.
    ///
    /// Keeps the highest-`scalar_score` feasible build per niche, or the
    /// least-infeasible candidate (lowest `feasibility_penalty`, tie-broken by
    /// highest `scalar_score`) when no feasible build has been found yet.
    /// Returns `true` if the candidate became the new cell winner.
    pub fn insert(&mut self, eval_cand: EvaluatedCandidate) -> bool {
        if eval_cand.eval.feasible {
            self.record_pareto_candidate(&eval_cand);
        }

        let key = (eval_cand.candidate.niche.clone(), eval_cand.candidate.stage);
        match self.cells.get_mut(&key) {
            None => {
                self.cells.insert(key, eval_cand);
                true
            }
            Some(existing) => {
                if candidate_beats(&eval_cand, existing) {
                    *existing = eval_cand;
                    true
                } else {
                    false
                }
            }
        }
    }

    fn record_pareto_candidate(&mut self, candidate: &EvaluatedCandidate) {
        let obj = sanitize_objectives(candidate.eval.pareto_objectives);
        if self.pareto_pool.iter().any(|existing| {
            let ex_obj = sanitize_objectives(existing.eval.pareto_objectives);
            dominates(ex_obj, obj)
                || (ex_obj == obj && existing.candidate.id == candidate.candidate.id)
        }) {
            return;
        }
        self.pareto_pool.retain(|existing| {
            let ex_obj = sanitize_objectives(existing.eval.pareto_objectives);
            !dominates(obj, ex_obj)
        });
        self.pareto_pool.push(candidate.clone());
        if self.pareto_pool.len() > MAX_PARETO_POOL {
            self.pareto_pool.sort_by(compare_pareto_desc);
            self.pareto_pool.truncate(MAX_PARETO_POOL);
        }
    }

    /// Extract the non-dominated Pareto frontier over `[effective_dps, smooth_ehp, clear_score]`,
    /// sorted by `effective_dps` descending.
    #[must_use]
    pub fn pareto_frontier(&self) -> Vec<EvaluatedCandidate> {
        let pool: Vec<EvaluatedCandidate> = if !self.pareto_pool.is_empty() {
            self.pareto_pool.clone()
        } else {
            let feasible: Vec<EvaluatedCandidate> = self
                .cells
                .values()
                .filter(|entry| entry.eval.feasible)
                .cloned()
                .collect();
            if feasible.is_empty() {
                self.cells.values().cloned().collect()
            } else {
                feasible
            }
        };

        let mut front = Vec::with_capacity(pool.len());
        for (idx, cand) in pool.iter().enumerate() {
            let obj = sanitize_objectives(cand.eval.pareto_objectives);
            let is_dominated = pool.iter().enumerate().any(|(other_idx, other)| {
                if idx == other_idx {
                    return false;
                }
                let other_obj = sanitize_objectives(other.eval.pareto_objectives);
                dominates(other_obj, obj)
            });
            if !is_dominated {
                front.push(cand.clone());
            }
        }

        front.sort_by(compare_pareto_desc);
        front.dedup_by(|a, b| {
            sanitize_objectives(a.eval.pareto_objectives)
                == sanitize_objectives(b.eval.pareto_objectives)
                && a.candidate.niche == b.candidate.niche
        });
        front
    }
}

/// Returns `true` when `challenger` strictly beats `incumbent` under the MAP-Elites rule.
#[must_use]
pub fn candidate_beats(challenger: &EvaluatedCandidate, incumbent: &EvaluatedCandidate) -> bool {
    match (challenger.eval.feasible, incumbent.eval.feasible) {
        (true, false) => true,
        (false, true) => false,
        (true, true) => {
            let cs = sanitize_num(challenger.eval.scalar_score);
            let is = sanitize_num(incumbent.eval.scalar_score);
            match cs.partial_cmp(&is).unwrap_or(Ordering::Equal) {
                Ordering::Greater => true,
                Ordering::Less => false,
                Ordering::Equal => {
                    let cdps = sanitize_num(challenger.eval.pareto_objectives[0]);
                    let idps = sanitize_num(incumbent.eval.pareto_objectives[0]);
                    match cdps.partial_cmp(&idps).unwrap_or(Ordering::Equal) {
                        Ordering::Greater => true,
                        Ordering::Less => false,
                        Ordering::Equal => challenger.candidate.id < incumbent.candidate.id,
                    }
                }
            }
        }
        (false, false) => {
            let cp = sanitize_pos(challenger.eval.feasibility_penalty);
            let ip = sanitize_pos(incumbent.eval.feasibility_penalty);
            match cp.partial_cmp(&ip).unwrap_or(Ordering::Equal) {
                Ordering::Less => true,
                Ordering::Greater => false,
                Ordering::Equal => {
                    let cs = sanitize_num(challenger.eval.scalar_score);
                    let is = sanitize_num(incumbent.eval.scalar_score);
                    match cs.partial_cmp(&is).unwrap_or(Ordering::Equal) {
                        Ordering::Greater => true,
                        Ordering::Less => false,
                        Ordering::Equal => challenger.candidate.id < incumbent.candidate.id,
                    }
                }
            }
        }
    }
}

/// Returns `true` if objective vector `a` Pareto-dominates `b`.
#[must_use]
pub fn dominates(a: [f64; 3], b: [f64; 3]) -> bool {
    let mut strictly_better = false;
    for i in 0..3 {
        if a[i] < b[i] {
            return false;
        }
        if a[i] > b[i] {
            strictly_better = true;
        }
    }
    strictly_better
}

fn sanitize_num(v: f64) -> f64 {
    if v.is_finite() { v } else { f64::NEG_INFINITY }
}

fn sanitize_pos(v: f64) -> f64 {
    if v.is_finite() { v } else { f64::INFINITY }
}

fn sanitize_objectives(obj: [f64; 3]) -> [f64; 3] {
    [
        if obj[0].is_finite() { obj[0] } else { 0.0 },
        if obj[1].is_finite() { obj[1] } else { 0.0 },
        if obj[2].is_finite() { obj[2] } else { 0.0 },
    ]
}

fn compare_pareto_desc(a: &EvaluatedCandidate, b: &EvaluatedCandidate) -> Ordering {
    let ao = sanitize_objectives(a.eval.pareto_objectives);
    let bo = sanitize_objectives(b.eval.pareto_objectives);
    bo[0]
        .partial_cmp(&ao[0])
        .unwrap_or(Ordering::Equal)
        .then_with(|| bo[1].partial_cmp(&ao[1]).unwrap_or(Ordering::Equal))
        .then_with(|| bo[2].partial_cmp(&ao[2]).unwrap_or(Ordering::Equal))
        .then_with(|| a.candidate.id.cmp(&b.candidate.id))
}

/// Build the Shadow-scope MAP-Elites niche grid from the compiled IR.
///
/// Covers every tree class across Hit/Crit, Poison, and Trap offence axes and
/// Evasion/ES, Life/Evasion, and CI defence axes for canonical skills
/// (attacks and spells). Each skill gets two representative class/ascendancy
/// pairs, chosen by skill archetype.
#[must_use]
pub fn shadow_niche_grid(ir: &GameIr) -> Vec<NicheKey> {
    let skill_specs: &[(&[&str], OffenseAxis)] = &[
        (
            &["TempestFlurryPlayer", "Tempest Flurry"],
            OffenseAxis::HitCrit,
        ),
        (
            &["WhirlingSlashPlayer", "Whirling Slash"],
            OffenseAxis::HitCrit,
        ),
        (
            &["LightningArrowPlayer", "Lightning Arrow"],
            OffenseAxis::HitCrit,
        ),
        (
            &["SnipePlayer", "FallingThunderPlayer", "IceStrikePlayer"],
            OffenseAxis::HitCrit,
        ),
        // Concoctions are thrown projectiles (Attack/Projectile), not traps:
        // they fight at 4.5m and must not collect melee/trap ramp bonuses.
        (&["ShatteringConcoctionPlayer"], OffenseAxis::HitCrit),
        (
            &[
                "PoisonBurstArrowPlayer",
                "PoisonburstArrowPlayer",
                "GasArrowPlayer",
            ],
            OffenseAxis::Poison,
        ),
        (
            &[
                "ToxicGrowthPlayer",
                "IceStrikePlayer",
                "TempestFlurryPlayer",
            ],
            OffenseAxis::Trap,
        ),
        // Spell archetype: wand/focus or staff affinity, mana sustain and
        // spell supports.
        (
            &["OrbOfStormsPlayer", "Orb of Storms"],
            OffenseAxis::HitCrit,
        ),
    ];

    let mut resolved_skills: Vec<(String, OffenseAxis)> = Vec::new();
    for &(candidates, offense) in skill_specs {
        if let Some(found) = candidates.iter().find_map(|name| {
            ir.skills
                .iter()
                .find(|s| {
                    !s.is_support && !s.id.starts_with("MPW") && (s.id == *name || s.name == *name)
                })
                .map(|s| s.id.clone())
        }) && !resolved_skills
            .iter()
            .any(|(id, off)| id == &found && *off == offense)
        {
            resolved_skills.push((found, offense));
        }
    }

    // Fallback if IR is synthetic/minimal in unit tests
    if resolved_skills.is_empty() {
        for skill in ir.skills.iter().filter(|s| !s.is_support).take(3) {
            resolved_skills.push((skill.id.clone(), OffenseAxis::HitCrit));
        }
    }

    let mut shadow_classes: Vec<(u32, u32, &str)> = Vec::new();
    for class in &ir.passive_graph.classes {
        if class.ascendancies.is_empty() {
            shadow_classes.push((class.class_id, 0, class.name.as_str()));
        } else {
            for asc in class.ascendancies.iter().take(2) {
                shadow_classes.push((
                    class.class_id,
                    u32::from(asc.ascend_id),
                    class.name.as_str(),
                ));
            }
        }
    }
    if shadow_classes.is_empty() {
        if let Some(first) = ir.passive_graph.classes.first() {
            let asc_id = first
                .ascendancies
                .first()
                .map_or(0, |a| u32::from(a.ascend_id));
            shadow_classes.push((first.class_id, asc_id, first.name.as_str()));
        } else {
            shadow_classes.push((0, 0, ""));
        }
    }
    shadow_classes.sort_unstable();
    shadow_classes.dedup();

    let pick_class_asc_pair = |skill_id: &str| -> Vec<(u32, u32)> {
        let lower = skill_id.to_ascii_lowercase();
        let preferred_names: &[&str] = if lower.contains("arrow")
            || lower.contains("snipe")
            || lower.contains("toxic")
            || lower.contains("concoction")
        {
            &["Ranger", "Huntress", "Shadow", "Monk"]
        } else if lower.contains("whirling") || lower.contains("spear") {
            &["Huntress", "Ranger", "Shadow", "Monk"]
        } else if lower.contains("orb")
            || lower.contains("spark")
            || lower.contains("nova")
            || lower.contains("storm")
        {
            &["Witch", "Sorceress", "Monk", "Shadow"]
        } else {
            &["Monk", "Shadow", "Ranger", "Huntress"]
        };

        let mut pool: Vec<(u32, u32)> = Vec::new();
        for &pref in preferred_names {
            for &(cid, aid, cname) in &shadow_classes {
                if cname == pref && !pool.contains(&(cid, aid)) {
                    pool.push((cid, aid));
                }
            }
            if pool.len() >= 2 {
                break;
            }
        }
        if pool.is_empty() {
            for &(cid, aid, _) in &shadow_classes {
                if !pool.contains(&(cid, aid)) {
                    pool.push((cid, aid));
                }
                if pool.len() >= 2 {
                    break;
                }
            }
        }
        pool.truncate(2);
        pool
    };

    // Map each skill/offense to representative (class_id, ascendancy_id) pairs & all 3 defense axes
    let defenses = [
        DefenseAxis::EvasionEs,
        DefenseAxis::LifeEvasion,
        DefenseAxis::Ci,
    ];

    let mut grid = Vec::new();
    for (main_skill, offense) in &resolved_skills {
        let class_asc_list = pick_class_asc_pair(main_skill);
        for (class_id, ascendancy_id) in class_asc_list {
            for &defense in &defenses {
                grid.push(NicheKey {
                    main_skill: main_skill.clone(),
                    class_id,
                    ascendancy_id,
                    offense: *offense,
                    defense,
                });
            }
        }
    }

    grid
}

#[cfg(test)]
mod tests {
    use pob_calc::CalcOutput;
    use pob_ir::{DisconnectedAllocations, HighwayAttributePool};
    use pob_sim::{ClearProxyReport, EarnedSources, SimReport};

    use super::MapElitesArchive;
    use crate::types::{
        CandidateBuild, DefenseAxis, EvalSummary, EvaluatedCandidate, NicheKey, OffenseAxis,
        ProgressionStage, SuffixPoolTax,
    };

    #[allow(clippy::too_many_arguments)]
    fn make_cand(
        id: &str,
        skill: &str,
        offense: OffenseAxis,
        defense: DefenseAxis,
        feasible: bool,
        penalty: f64,
        scalar: f64,
        pareto: [f64; 3],
    ) -> EvaluatedCandidate {
        let niche = NicheKey {
            main_skill: skill.to_string(),
            class_id: 10,
            ascendancy_id: 1,
            offense,
            defense,
        };
        EvaluatedCandidate {
            candidate: CandidateBuild {
                id: id.to_string(),
                stage: ProgressionStage::Late,
                niche: niche.clone(),
                class_id: 10,
                ascendancy_id: 1,
                level: 95,
                main_skill_id: skill.to_string(),
                main_skill_name: skill.to_string(),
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
                weapon_base: String::new(),
                suffix_tax: SuffixPoolTax::default(),
                earned_sources: EarnedSources::default(),
                calc_input: Default::default(),
            },
            eval: EvalSummary {
                calc: CalcOutput::default(),
                sim: SimReport::default(),
                clear: ClearProxyReport::default(),
                smooth_ehp: pareto[1],
                continuous_min_max_hit: 5000.0,
                recovery_per_sec: 400.0,
                feasible,
                feasibility_violations: Vec::new(),
                feasibility_penalty: penalty,
                scalar_score: scalar,
                pareto_objectives: pareto,
            },
        }
    }

    #[test]
    fn feasible_replaces_infeasible_and_pareto_is_sorted() {
        let mut archive = MapElitesArchive::new();
        let inf = make_cand(
            "inf",
            "TempestFlurryPlayer",
            OffenseAxis::HitCrit,
            DefenseAxis::EvasionEs,
            false,
            10.0,
            999.0,
            [50_000.0, 10_000.0, 100.0],
        );
        assert!(archive.insert(inf));

        let feas_a = make_cand(
            "a",
            "TempestFlurryPlayer",
            OffenseAxis::HitCrit,
            DefenseAxis::EvasionEs,
            true,
            0.0,
            12.0,
            [20_000.0, 40_000.0, 120.0],
        );
        assert!(archive.insert(feas_a));
        assert_eq!(
            archive
                .best_for_niche_stage(
                    &NicheKey {
                        main_skill: "TempestFlurryPlayer".to_string(),
                        class_id: 10,
                        ascendancy_id: 1,
                        offense: OffenseAxis::HitCrit,
                        defense: DefenseAxis::EvasionEs,
                    },
                    ProgressionStage::Late,
                )
                .expect("niche winner")
                .candidate
                .id,
            "a"
        );

        let feas_b = make_cand(
            "b",
            "LightningArrowPlayer",
            OffenseAxis::HitCrit,
            DefenseAxis::LifeEvasion,
            true,
            0.0,
            15.0,
            [35_000.0, 25_000.0, 250.0],
        );
        assert!(archive.insert(feas_b));

        // Dominated build should not appear on Pareto frontier
        let dom = make_cand(
            "dom",
            "SnipePlayer",
            OffenseAxis::HitCrit,
            DefenseAxis::Ci,
            true,
            0.0,
            5.0,
            [10_000.0, 10_000.0, 50.0],
        );
        assert!(archive.insert(dom));

        let front = archive.pareto_frontier();
        assert_eq!(front.len(), 2);
        assert_eq!(front[0].candidate.id, "b");
        assert_eq!(front[1].candidate.id, "a");
    }
}
