#![deny(clippy::all)]

//! Headless Path of Building 2 oracle and build/XML utilities for poe2-forge.

pub mod fuzz;
pub mod import;
pub mod share_code;
pub mod worker;
pub mod xml_builder;

pub use fuzz::{DriftMetric, DriftReport, relative_error};
pub use import::{ImportReport, spec_to_calc_input};
pub use share_code::{decode_share_code, encode_share_code};
pub use worker::{OracleError, OracleOutput, OraclePool, OracleWorker};
pub use xml_builder::{
    BuildSpec, ConfigInput, ItemSpec, JewelSocketSpec, ReferenceBuild, SkillGemSpec,
    SkillGroupSpec, class_and_ascendancy_ids, generate_pob2_xml, parse_pob2_xml, reference_builds,
};
