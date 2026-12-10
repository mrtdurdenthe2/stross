#![deny(clippy::all)]

//! Phase 4 multi-stage build optimizer for `poe2-forge`.
//!
//! Combines dominance pruning, contracted tree Graph-SA with zero-allocation
//! `evaluate_tree_delta` scoring, defensive suffix-pool tax accounting,
//! pre-search 2-piece superadditive synergy screening, Block Coordinate Descent,
//! MAP-Elites quality-diversity archiving, and coupled Early -> Mid -> Late
//! progression solving.

pub mod affix_pool;
pub mod bcd;
pub mod contract;
pub mod map_elites;
pub mod objective;
pub mod prune;
pub mod solver;
pub mod suffix_pool;
pub mod synergy;
pub mod types;

pub use bcd::{
    BcdOutcome, discover_jewel_radii, resolve_class_for_niche, run_bcd, run_bcd_with_tree,
};
pub use contract::ContractedTree;
pub use map_elites::{MapElitesArchive, shadow_niche_grid};
pub use objective::{evaluate_candidate, fast_scalar_score_from_calc, score_from_calc_and_sim};
pub use prune::{PrunedSearchSpace, prune_search_space};
pub use solver::{optimize_shadow_builds, respec_count, support_overlap};
pub use suffix_pool::{compute_suffix_tax, materialize_legal_suffixes, solve_highway_attributes};
pub use synergy::{
    EarnedSynergyPatch, SynergyPiece, SynergyPieceKind, apply_synergy_piece, atomic_pair_mutation,
    collect_shadow_synergy_pieces, screen_synergy_pairs,
};
pub use types::{
    CandidateBuild, DefenseAxis, EliteCell, EvalSummary, EvaluatedCandidate, JewelRadiusMod,
    NicheKey, OffenseAxis, OptimizationResult, OptimizerConfig, ProgressionPlan, ProgressionStage,
    StageBudget, SuffixPoolTax, SynergyPair,
};

/// Return the crate name.
#[must_use]
pub fn crate_name() -> &'static str {
    "pob-opt"
}
