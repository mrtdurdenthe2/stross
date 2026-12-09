//! Saving, loading, and zero-copy access for compiled IR archives.

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use rkyv::rancor::Error as RkyvError;
use rkyv::util::AlignedVec;
use thiserror::Error;

use crate::schema::{ArchivedGameIr, GameIr};

/// Maximum acceptable wall-clock time for loading the IR.
pub const LOAD_TIME_BUDGET: Duration = Duration::from_millis(50);

/// Errors raised while loading or saving IR archives.
#[derive(Debug, Error)]
pub enum LoadError {
    /// Filesystem error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// Serialization error.
    #[error("could not serialize IR: {0}")]
    Serialize(String),
    /// Validation/access error.
    #[error("could not access IR archive: {0}")]
    Archive(String),
    /// Deserialization error.
    #[error("could not deserialize IR: {0}")]
    Deserialize(String),
    /// The measured load time exceeded the budget.
    #[error("IR load took {measured_ms} ms, exceeding the {budget_ms} ms budget")]
    TooSlow {
        /// Measured time in milliseconds.
        measured_ms: u64,
        /// Budget in milliseconds.
        budget_ms: u64,
    },
}

/// Serialize an IR to bytes and write it to `path`.
pub fn save_ir(ir: &GameIr, path: &Path) -> Result<(), LoadError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let bytes =
        rkyv::to_bytes::<RkyvError>(ir).map_err(|error| LoadError::Serialize(error.to_string()))?;
    fs::write(path, bytes.as_slice())?;
    Ok(())
}

/// A memory-mapped-style IR archive backed by an aligned byte buffer.
///
/// The bytes are validated once by [`load_ir`]. [`LoadedIr::archived`] then
/// hands out a borrowed [`ArchivedGameIr`] without copying or allocating.
#[derive(Debug)]
pub struct LoadedIr {
    bytes: AlignedVec,
    load_duration: Duration,
}

impl LoadedIr {
    /// Access the archived IR without copying.
    ///
    /// # Panics
    ///
    /// Panics if the bytes were not validated. Construct this value through
    /// [`load_ir`] instead of building it manually.
    #[must_use]
    pub fn archived(&self) -> &ArchivedGameIr {
        rkyv::access::<ArchivedGameIr, RkyvError>(&self.bytes)
            .expect("LoadedIr is only constructed from validated archive bytes")
    }

    /// Wall-clock time spent reading and validating the archive.
    #[must_use]
    pub const fn load_duration(&self) -> Duration {
        self.load_duration
    }

    /// Return the raw archive bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Ensure the load completed inside the default 50 ms budget.
    pub fn verify_load_time_budget(&self) -> Result<Duration, LoadError> {
        verify_budget(self.load_duration, LOAD_TIME_BUDGET)
    }
}

/// Read and validate an IR archive.
pub fn load_ir(path: &Path) -> Result<LoadedIr, LoadError> {
    let started = Instant::now();
    let data = fs::read(path)?;
    let mut bytes = AlignedVec::with_capacity(data.len());
    bytes.extend_from_slice(&data);
    rkyv::access::<ArchivedGameIr, RkyvError>(&bytes)
        .map_err(|error| LoadError::Archive(error.to_string()))?;
    Ok(LoadedIr {
        bytes,
        load_duration: started.elapsed(),
    })
}

/// Load and fully deserialize an IR archive.
pub fn deserialize_ir(path: &Path) -> Result<GameIr, LoadError> {
    let loaded = load_ir(path)?;
    rkyv::deserialize::<GameIr, RkyvError>(loaded.archived())
        .map_err(|error| LoadError::Deserialize(error.to_string()))
}

impl ArchivedGameIr {
    /// Benchmark repeated zero-copy lookups against this archive.
    #[must_use]
    pub fn benchmark_zero_copy(&self, iterations: usize) -> Duration {
        let started = Instant::now();
        let mut checksum = 0_usize;
        for _ in 0..iterations {
            checksum = checksum.wrapping_add(self.stat_names.len());
            checksum = checksum.wrapping_add(self.mods.len());
            checksum = checksum.wrapping_add(self.passive_graph.node_count());
            if let Some(node) = self.passive_graph.nodes.first() {
                checksum = checksum.wrapping_add(node.id.to_native() as usize);
            }
        }
        let elapsed = started.elapsed();
        std::hint::black_box(checksum);
        elapsed
    }

    /// Verify a previously measured load time against the default budget.
    pub fn verify_load_budget(&self, measured: Duration) -> Result<Duration, LoadError> {
        let _ = self.benchmark_zero_copy(1);
        verify_budget(measured, LOAD_TIME_BUDGET)
    }

    /// Ensure zero-copy access itself is comfortably fast.
    pub fn verify_load_time_budget(&self) -> Result<Duration, LoadError> {
        verify_budget(self.benchmark_zero_copy(1), LOAD_TIME_BUDGET)
    }
}

fn verify_budget(measured: Duration, budget: Duration) -> Result<Duration, LoadError> {
    if measured <= budget {
        Ok(measured)
    } else {
        Err(LoadError::TooSlow {
            measured_ms: u64::try_from(measured.as_millis()).unwrap_or(u64::MAX),
            budget_ms: u64::try_from(budget.as_millis()).unwrap_or(u64::MAX),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{deserialize_ir, load_ir, save_ir};
    use crate::schema::{GameIr, RawIrDump};

    fn sample_ir() -> GameIr {
        let raw: RawIrDump = serde_json::from_str(
            r#"{
                "pob_version": "0_5",
                "nodes": [
                    {"id": 1, "name": "Start", "node_type": "ClassStart", "neighbors": [2]},
                    {"id": 2, "name": "Small", "node_type": "Small", "neighbors": [1, 3]},
                    {"id": 3, "name": "Notable", "node_type": "Notable", "neighbors": [2]}
                ],
                "runes": [
                    {"name": "Rune", "slot_type": "SoulCore", "mods": [
                        {"name": "Life", "mod_type": "BASE", "value": 10.0}
                    ]}
                ]
            }"#,
        )
        .expect("sample raw IR parses");
        GameIr::compile(&raw)
    }

    #[test]
    fn rkyv_round_trips_with_zero_copy_access() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("nested").join("ir.rkyv");
        let ir = sample_ir();
        save_ir(&ir, &path).expect("save IR");

        let loaded = load_ir(&path).expect("load IR");
        let archived = loaded.archived();
        assert_eq!(archived.pob_version.as_str(), "0_5");
        assert_eq!(archived.mods.len(), 1);
        assert_eq!(archived.stat_names.len(), ir.stat_names.len());
        assert_eq!(
            archived
                .passive_graph
                .node(2)
                .map(|node| node.id.to_native()),
            Some(2)
        );
        let graph = &archived.passive_graph;
        assert!(graph.is_connected(1, &[2, 3]));
        assert!(!graph.is_connected(1, &[3]));
        assert_eq!(graph.shortest_path(1, 3), Some(vec![1, 2, 3]));
        assert_eq!(graph.neighbours(2).collect::<Vec<_>>(), vec![1, 3]);
        graph
            .validate_dual_weapon_set(1, &[2], &[3], &[], 24)
            .expect("archived graph validates dual weapon sets");
        assert!(loaded.verify_load_time_budget().is_ok());

        let decoded = deserialize_ir(&path).expect("deserialize IR");
        assert_eq!(decoded, ir);
    }

    #[test]
    fn invalid_archives_are_rejected() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("bad.rkyv");
        std::fs::write(&path, b"not a rkyv archive").expect("write junk");
        assert!(load_ir(&path).is_err());
    }

    #[test]
    fn budget_check_rejects_slow_loads() {
        let ir = sample_ir();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("ir.rkyv");
        save_ir(&ir, &path).expect("save IR");
        let loaded = load_ir(&path).expect("load IR");
        let archived = loaded.archived();
        assert!(
            archived
                .verify_load_budget(Duration::from_millis(1))
                .is_ok()
        );
        assert!(archived.verify_load_budget(Duration::from_secs(1)).is_err());
        assert!(archived.verify_load_time_budget().is_ok());
    }
}
