//! Shared types for `pob-opt`: search-space reduction, MAP-Elites archive,
//! Block Coordinate Descent, Graph-SA, and coupled Early/Mid/Late solving.

use pob_calc::{CalcBuildInput, CalcOutput};
use pob_ir::{DisconnectedAllocations, HighwayAttributePool};

use crate::affix_pool::AffixPick;
use pob_sim::{ClearProxyReport, EarnedSources, ShadowOverlayConfig, SimReport};
use serde::{Deserialize, Serialize};

/// Character progression stage solved jointly by the multi-stage optimizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ProgressionStage {
    /// Act 1–4 / Lv 28 SSF floor.
    Early,
    /// T1–T15 Waystones / Lv 80 mid-game budget.
    Mid,
    /// Pinnacle BiS / Lv 95 endgame budget.
    Late,
}

impl ProgressionStage {
    #[must_use]
    pub const fn level(self) -> u32 {
        match self {
            Self::Early => 28,
            Self::Mid => 80,
            Self::Late => 95,
        }
    }

    /// Regular (non-ascendancy) passive point cap, derived from the stage's
    /// character level: `(level - 1) + 24` (118 at Lv 95). Ascendancy points
    /// are budgeted separately by the optimizer and must not consume this cap.
    #[must_use]
    pub const fn max_passive_points(self) -> usize {
        (self.level() as usize - 1) + 24
    }

    #[must_use]
    pub const fn max_weapon_set_points(self) -> usize {
        match self {
            Self::Early => 8,
            Self::Mid => 20,
            Self::Late => 24,
        }
    }

    #[must_use]
    pub const fn gem_level(self) -> u16 {
        match self {
            Self::Early => 8,
            Self::Mid => 17,
            Self::Late => 20,
        }
    }

    #[must_use]
    pub const fn max_support_count(self) -> usize {
        match self {
            Self::Early => 3,
            Self::Mid => 4,
            Self::Late => 5,
        }
    }

    #[must_use]
    pub const fn all() -> [Self; 3] {
        [Self::Early, Self::Mid, Self::Late]
    }
}

/// Stage-specific item budget and hard feasibility floors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageBudget {
    pub stage: ProgressionStage,
    pub max_affix_ilvl: u32,
    pub max_uniques: usize,
    pub min_ele_res: f64,
    pub min_chaos_res: f64,
    pub min_phys_max_hit: f64,
    pub min_ele_max_hit: f64,
    pub min_recovery_per_s: f64,
    pub min_mana_sustain_s: f64,
    pub catalyst_quality_cap: u16,
    pub allow_anoint: bool,
    pub allow_jewel_radius: bool,
}

impl StageBudget {
    #[must_use]
    pub fn for_stage(stage: ProgressionStage) -> Self {
        match stage {
            ProgressionStage::Early => Self {
                stage,
                max_affix_ilvl: 35,
                max_uniques: 1,
                min_ele_res: 45.0,
                min_chaos_res: -10.0,
                min_phys_max_hit: 700.0,
                min_ele_max_hit: 900.0,
                min_recovery_per_s: 20.0,
                min_mana_sustain_s: 30.0,
                catalyst_quality_cap: 0,
                allow_anoint: false,
                allow_jewel_radius: false,
            },
            ProgressionStage::Mid => Self {
                stage,
                max_affix_ilvl: 78,
                max_uniques: 2,
                min_ele_res: 75.0,
                min_chaos_res: 20.0,
                min_phys_max_hit: 3_000.0,
                min_ele_max_hit: 6_500.0,
                min_recovery_per_s: 120.0,
                min_mana_sustain_s: 30.0,
                catalyst_quality_cap: 20,
                allow_anoint: true,
                allow_jewel_radius: true,
            },
            ProgressionStage::Late => Self {
                stage,
                max_affix_ilvl: 100,
                max_uniques: 4,
                min_ele_res: 75.0,
                min_chaos_res: 50.0,
                min_phys_max_hit: 6_000.0,
                min_ele_max_hit: 14_000.0,
                min_recovery_per_s: 300.0,
                min_mana_sustain_s: 30.0,
                catalyst_quality_cap: 40,
                allow_anoint: true,
                allow_jewel_radius: true,
            },
        }
    }
}

/// Primary offensive axis for MAP-Elites niche partitioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum OffenseAxis {
    HitCrit,
    Poison,
    Trap,
}

/// Primary defensive axis for MAP-Elites niche partitioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum DefenseAxis {
    EvasionEs,
    LifeEvasion,
    Ci,
}

/// MAP-Elites archive cell key.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct NicheKey {
    pub main_skill: String,
    pub class_id: u32,
    pub ascendancy_id: u32,
    pub offense: OffenseAxis,
    pub defense: DefenseAxis,
}

/// A discrete jewel socket radius modifier (radius-modifier jewels).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JewelRadiusMod {
    pub socket_node_id: u32,
    pub radius: f32,
    pub label: String,
    pub small_node_bonus_pct: f64,
    pub notable_bonus_pct: f64,
}

/// A compact defensive suffix-pool accounting summary.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SuffixPoolTax {
    /// Per-element defensive suffix counts from the calc-side deficits
    /// (tree resists included), so materialization never starves the
    /// element the tree does not cover.
    #[serde(default)]
    pub fire_res_suffixes_needed: u8,
    #[serde(default)]
    pub cold_res_suffixes_needed: u8,
    #[serde(default)]
    pub lightning_res_suffixes_needed: u8,
    pub ele_res_suffixes_needed: u8,
    pub chaos_res_suffixes_needed: u8,
    pub attribute_suffixes_needed: u8,
    pub total_defensive_suffix_slots: u8,
    pub remaining_offensive_suffix_slots: u8,
    pub highway_str_assigned: u16,
    pub highway_dex_assigned: u16,
    pub highway_int_assigned: u16,
}

/// A candidate build genotype manipulated by Graph-SA, BCD, and MAP-Elites.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateBuild {
    pub id: String,
    pub stage: ProgressionStage,
    pub niche: NicheKey,
    pub class_id: u32,
    pub ascendancy_id: u32,
    pub level: u32,
    pub main_skill_id: String,
    pub main_skill_name: String,
    pub support_names: Vec<String>,
    pub shared_nodes: Vec<u32>,
    pub weapon_set1_nodes: Vec<u32>,
    pub weapon_set2_nodes: Vec<u32>,
    #[serde(default)]
    pub ascendancy_nodes: Vec<u32>,
    #[serde(default)]
    pub auxiliary_skill_names: Vec<String>,
    pub disconnected: DisconnectedAllocations,
    pub highway_pool: HighwayAttributePool,
    pub jewel_radii: Vec<JewelRadiusMod>,
    /// IR affixes currently picked per equipment slot (prefix-suffix state
    /// for the gear BCD swap trials).
    #[serde(default)]
    pub affix_picks: Vec<AffixPick>,
    pub unique_names: Vec<String>,
    pub weapon_base: String,
    pub suffix_tax: SuffixPoolTax,
    pub earned_sources: EarnedSources,
    #[serde(skip)]
    pub calc_input: CalcBuildInput,
}

/// Objective evaluation bundle for a candidate build (smooth survivability + sim + clear).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalSummary {
    pub calc: CalcOutput,
    pub sim: SimReport,
    pub clear: ClearProxyReport,
    /// Continuous analytical survivability (no PoB2 integer-hit-step cliffs).
    pub smooth_ehp: f64,
    pub continuous_min_max_hit: f64,
    pub recovery_per_sec: f64,
    pub feasible: bool,
    pub feasibility_violations: Vec<String>,
    pub feasibility_penalty: f64,
    pub scalar_score: f64,
    /// `[effective_dps, smooth_ehp, clear_score]` for Pareto dominance checks.
    pub pareto_objectives: [f64; 3],
}

/// Candidate paired with its evaluation metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluatedCandidate {
    pub candidate: CandidateBuild,
    pub eval: EvalSummary,
}

/// Superadditive 2-piece unique/keystone synergy discovered by the pre-search screener.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynergyPair {
    pub piece_a: String,
    pub piece_b: String,
    pub score_a: f64,
    pub score_b: f64,
    pub score_combined: f64,
    pub superadditivity_ratio: f64,
}

/// Single occupied MAP-Elites cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EliteCell {
    pub niche: NicheKey,
    pub winner: EvaluatedCandidate,
}

/// Coupled Early -> Mid -> Late progression roadmap with transition costs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgressionPlan {
    pub early: EvaluatedCandidate,
    pub mid: EvaluatedCandidate,
    pub late: EvaluatedCandidate,
    pub respec_early_to_mid: usize,
    pub respec_mid_to_late: usize,
    pub support_overlap_early_to_mid: f64,
    pub support_overlap_mid_to_late: f64,
    pub coupled_score: f64,
}

/// Configuration for the multi-stage optimizer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizerConfig {
    pub seed: u64,
    pub bcd_cycles: usize,
    pub sa_iterations_per_cycle: usize,
    pub max_terminals: usize,
    pub top_support_candidates: usize,
    pub respec_gold_penalty_per_node: f64,
    pub support_discontinuity_penalty: f64,
    pub shadow_overlay: ShadowOverlayConfig,
    pub threads: usize,
    /// Restrict the sweep to niches whose main skill id/name matches.
    pub main_skill_filter: Option<String>,
    /// Restrict the sweep to a single progression stage.
    pub stage_filter: Option<ProgressionStage>,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            bcd_cycles: 3,
            sa_iterations_per_cycle: 180,
            max_terminals: 80,
            top_support_candidates: 24,
            respec_gold_penalty_per_node: 0.004,
            support_discontinuity_penalty: 0.03,
            shadow_overlay: ShadowOverlayConfig::default(),
            threads: 4,
            main_skill_filter: None,
            stage_filter: None,
        }
    }
}

/// Anti-pruning pool-coverage report: how much of the legal IR search space
/// (bases, top three affix tiers, stage-legal uniques, classified auxiliary
/// skills) actually remained reachable during the sweep. Ratios below 0.85
/// indicate silent pool filtering and must be investigated, not shipped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct PoolCoverageReport {
    pub bases_legal: usize,
    pub bases_in_pool: usize,
    pub bases_ratio: f64,
    pub affixes_legal: usize,
    pub affixes_renderable: usize,
    pub affixes_in_pool: usize,
    pub affixes_ratio: f64,
    pub uniques_legal: usize,
    pub uniques_in_pool: usize,
    pub uniques_ratio: f64,
    pub aux_legal: usize,
    pub aux_in_pool: usize,
    pub aux_ratio: f64,
    /// Fraction of legal affixes that are exporter-renderable.
    pub affix_renderable_ratio: f64,
    /// Per-reason drop counts (never silent).
    pub drop_reasons: std::collections::BTreeMap<String, usize>,
}

/// Complete output emitted by `pob-opt` and `pob-cli optimize`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationResult {
    pub seed: u64,
    pub elapsed_ms: u64,
    pub evaluations_performed: u64,
    pub pareto_frontier: Vec<EvaluatedCandidate>,
    pub map_elites: Vec<EliteCell>,
    pub synergy_pairs: Vec<SynergyPair>,
    pub progression_plan: ProgressionPlan,
    #[serde(default)]
    pub pool_coverage: PoolCoverageReport,
}
