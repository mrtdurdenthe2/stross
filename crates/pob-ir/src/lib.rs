#![deny(clippy::all)]

//! Zero-copy compiled IR for poe2-forge.
//!
//! The [`schema::GameIr`] is serialized with rkyv and can be accessed with
//! [`loader::load_ir`] without deserializing. Names are either interned in the
//! archive or stored directly in the top-level structs.

pub mod compiler;
pub mod flags;
pub mod graph;
pub mod loader;
pub mod mod_types;
pub mod schema;
pub mod stat_ids;

pub use compiler::{CompileOptions, CompileReport, render_stat_ids, run};
pub use flags::{KeywordFlags, ModFlags, match_keyword_flags, match_mod_flags};
pub use graph::{
    AscendancyInfo, ClassInfo, GraphError, PassiveGraph, PassiveNode, PassiveNodeType,
};
pub use loader::{LOAD_TIME_BUDGET, LoadError, LoadedIr, deserialize_ir, load_ir, save_ir};
pub use mod_types::{CompiledMod, ModType, Tag};
pub use schema::{GameIr, RawIrDump};
pub use stat_ids::StatId;

/// Return the crate name. Kept for Phase 0 compatibility.
#[must_use]
pub fn crate_name() -> &'static str {
    "pob-ir"
}
