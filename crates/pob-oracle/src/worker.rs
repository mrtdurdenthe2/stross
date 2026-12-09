//! Persistent Headless PoB2 oracle workers and a small parallel pool.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};

use crate::share_code::decode_share_code;

const IPC_PREFIX: &str = "POE2_FORGE_IPC:";
const LUA_PATH: &str = "../runtime/lua/?.lua;../runtime/lua/?/init.lua;?.lua;?/init.lua;;";
const STDERR_TAIL_LINES: usize = 40;

/// Machine-readable metrics extracted from PoB2's `calcsTab.mainOutput`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OracleOutput {
    pub life: f64,
    pub mana: f64,
    pub energy_shield: f64,
    pub spirit: f64,
    pub spirit_unreserved: f64,
    pub str: f64,
    pub dex: f64,
    pub int: f64,
    pub armour: f64,
    pub evasion: f64,
    pub block_chance: f64,
    pub deflect_chance: f64,
    pub deflection_rating: f64,
    pub fire_res: f64,
    pub cold_res: f64,
    pub lightning_res: f64,
    pub chaos_res: f64,
    pub total_ehp: f64,
    pub phys_max_hit: f64,
    pub fire_max_hit: f64,
    pub cold_max_hit: f64,
    pub lightning_max_hit: f64,
    pub chaos_max_hit: f64,
    pub hit_chance: f64,
    pub crit_chance: f64,
    pub crit_multiplier: f64,
    pub speed: f64,
    pub average_damage: f64,
    pub total_dps: f64,
    pub combined_dps: f64,
    pub full_dps: f64,
    pub poison_dps: f64,
    pub bleed_dps: f64,
    pub impale_dps: f64,
    pub ignite_dps: f64,
    pub mana_cost: f64,
    pub mana_regen: f64,
    pub level: u32,
    pub class_name: String,
    pub ascendancy_name: String,
    pub main_skill_name: String,
}

/// Errors surfaced by the oracle process or protocol.
#[derive(Debug, thiserror::Error)]
pub enum OracleError {
    #[error("oracle io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("oracle protocol error: {0}")]
    Protocol(String),
    #[error("oracle worker error: {0}")]
    Worker(String),
    #[error("oracle unavailable: {0}")]
    Unavailable(String),
}

#[derive(Debug, Deserialize)]
struct RawResponse {
    id: u64,
    ok: bool,
    #[serde(default)]
    metrics: Option<OracleOutput>,
    #[serde(default)]
    error: Option<String>,
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn worker_script_path() -> Result<PathBuf> {
    let candidates = [
        Path::new(env!("CARGO_MANIFEST_DIR")).join("lua/oracle_worker.lua"),
        workspace_root().join("crates/pob-oracle/lua/oracle_worker.lua"),
        PathBuf::from("crates/pob-oracle/lua/oracle_worker.lua"),
        PathBuf::from("lua/oracle_worker.lua"),
    ];
    candidates
        .into_iter()
        .find(|candidate| candidate.is_file())
        .ok_or_else(|| {
            OracleError::Unavailable(
                "could not locate crates/pob-oracle/lua/oracle_worker.lua".to_string(),
            )
            .into()
        })
}

fn normalize_pob_source(pob_dir: Option<&Path>) -> Result<PathBuf> {
    let candidate = match pob_dir {
        Some(path) => path.to_path_buf(),
        None => workspace_root().join("vendor/PathOfBuilding-PoE2"),
    };

    let src = if candidate.join("HeadlessWrapper.lua").is_file() {
        candidate
    } else if candidate.join("src").join("HeadlessWrapper.lua").is_file() {
        candidate.join("src")
    } else {
        return Err(OracleError::Unavailable(format!(
            "PathOfBuilding-PoE2 source not found at {}. Run `pob-cli sync` first.",
            candidate.display()
        ))
        .into());
    };

    Ok(src)
}

fn stderr_tail(tail: &Arc<Mutex<VecDeque<String>>>) -> String {
    match tail.lock() {
        Ok(lines) => lines.iter().cloned().collect::<Vec<_>>().join("\n"),
        Err(_) => String::new(),
    }
}

/// A persistent Headless PoB2 worker driven over newline-delimited JSON.
pub struct OracleWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    stderr_thread: Option<JoinHandle<()>>,
    next_id: u64,
}

impl OracleWorker {
    /// Spawn a new worker against the given PoB2 checkout.
    ///
    /// `pob_dir` may point at the repository root or directly at its `src`
    /// directory. When omitted, `vendor/PathOfBuilding-PoE2` in the workspace is
    /// used.
    pub fn spawn(pob_dir: Option<&Path>) -> Result<Self> {
        let source_dir = normalize_pob_source(pob_dir)?;
        let script = worker_script_path()?;
        let luajit = std::env::var("POB_LUAJIT").unwrap_or_else(|_| "luajit".to_string());

        let mut child = Command::new(&luajit)
            .arg(&script)
            .current_dir(&source_dir)
            .env("LUA_PATH", LUA_PATH)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("failed to spawn `{luajit}` for {}", script.display()))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("failed to capture oracle stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("failed to capture oracle stdout"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| anyhow!("failed to capture oracle stderr"))?;

        let tail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL_LINES)));
        let tail_for_thread = Arc::clone(&tail);
        let stderr_thread = std::thread::Builder::new()
            .name("pob-oracle-stderr".to_string())
            .spawn(move || {
                for line in BufReader::new(stderr)
                    .lines()
                    .map_while(std::result::Result::ok)
                {
                    if let Ok(mut lines) = tail_for_thread.lock() {
                        if lines.len() == STDERR_TAIL_LINES {
                            lines.pop_front();
                        }
                        lines.push_back(line);
                    }
                }
            })
            .context("failed to start oracle stderr reader")?;

        let mut worker = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            stderr_tail: tail,
            stderr_thread: Some(stderr_thread),
            next_id: 1,
        };

        // Confirm the worker completed its PoB2 boot before handing it back.
        worker
            .ping()
            .context("Headless PoB2 worker did not become ready")?;
        Ok(worker)
    }

    fn protocol_error(&self, message: impl Into<String>) -> anyhow::Error {
        let tail = stderr_tail(&self.stderr_tail);
        if tail.is_empty() {
            OracleError::Protocol(message.into()).into()
        } else {
            OracleError::Protocol(format!("{}\nworker stderr:\n{tail}", message.into())).into()
        }
    }

    fn send(&mut self, payload: serde_json::Value) -> Result<()> {
        let line = serde_json::to_string(&payload).context("failed to serialize oracle request")?;
        writeln!(self.stdin, "{line}").context("failed to write to oracle stdin")?;
        self.stdin.flush().context("failed to flush oracle stdin")?;
        Ok(())
    }

    fn read_response(&mut self, expected_id: u64) -> Result<RawResponse> {
        loop {
            let mut line = String::new();
            let bytes = self
                .stdout
                .read_line(&mut line)
                .context("failed to read from oracle stdout")?;
            if bytes == 0 {
                return Err(self.protocol_error("oracle worker exited unexpectedly"));
            }
            let line = line.trim_end();
            if line.is_empty() {
                continue;
            }
            let Some(payload) = line.strip_prefix(IPC_PREFIX) else {
                // Defensive: stdout should be protocol-only, but never let an
                // unexpected line desynchronize the request/response stream.
                continue;
            };
            let response: RawResponse = serde_json::from_str(payload)
                .with_context(|| format!("invalid oracle response: {payload}"))?;
            if response.id != expected_id {
                return Err(self.protocol_error(format!(
                    "response id {} did not match request id {expected_id}",
                    response.id
                )));
            }
            return Ok(response);
        }
    }

    fn request(&mut self, command: &str, extra: serde_json::Value) -> Result<OracleOutput> {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let mut payload = serde_json::json!({ "id": id, "cmd": command });
        if let (Some(payload), Some(extra)) = (payload.as_object_mut(), extra.as_object()) {
            for (key, value) in extra {
                payload.insert(key.clone(), value.clone());
            }
        }
        self.send(payload)?;
        let response = self.read_response(id)?;
        if response.ok {
            response
                .metrics
                .ok_or_else(|| self.protocol_error("successful response missing metrics"))
        } else {
            Err(OracleError::Worker(
                response
                    .error
                    .unwrap_or_else(|| "worker returned an unspecified error".to_string()),
            )
            .into())
        }
    }

    /// Ping the worker; returns `Ok(())` when it responds successfully.
    pub fn ping(&mut self) -> Result<()> {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        self.send(serde_json::json!({ "id": id, "cmd": "ping" }))?;
        let response = self.read_response(id)?;
        if response.ok {
            Ok(())
        } else {
            Err(
                OracleError::Worker(response.error.unwrap_or_else(|| "ping failed".to_string()))
                    .into(),
            )
        }
    }

    /// Evaluate a PoB2 XML document.
    pub fn eval_xml(&mut self, xml: &str) -> Result<OracleOutput> {
        self.request("eval_xml", serde_json::json!({ "xml": xml }))
    }

    /// Decode a share code and evaluate the contained build.
    pub fn eval_share_code(&mut self, code: &str) -> Result<OracleOutput> {
        let xml = decode_share_code(code)?;
        self.eval_xml(&xml)
    }

    /// Ask the worker to exit, then reap it.
    pub fn shutdown(&mut self) -> Result<()> {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let payload = serde_json::json!({ "id": id, "cmd": "quit" });
        let _ = self.send(payload);
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
        Ok(())
    }
}

impl Drop for OracleWorker {
    fn drop(&mut self) {
        let id = self.next_id;
        let payload = serde_json::json!({ "id": id, "cmd": "quit" });
        let _ = self.send(payload);
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
    }
}

/// A fixed-size pool of persistent oracle workers.
pub struct OraclePool {
    workers: Vec<Mutex<OracleWorker>>,
    next: AtomicUsize,
}

impl OraclePool {
    /// Spawn `workers` workers. A pool always contains at least one worker.
    pub fn new(pob_dir: Option<&Path>, workers: usize) -> Result<Self> {
        let count = workers.max(1);
        let mut pool = Vec::with_capacity(count);
        for _ in 0..count {
            pool.push(Mutex::new(OracleWorker::spawn(pob_dir)?));
        }
        Ok(Self {
            workers: pool,
            next: AtomicUsize::new(0),
        })
    }

    /// Number of workers in the pool.
    pub fn len(&self) -> usize {
        self.workers.len()
    }

    /// Whether the pool has no workers. Always false by construction.
    pub fn is_empty(&self) -> bool {
        self.workers.is_empty()
    }

    fn worker_for(&self, index: usize) -> &Mutex<OracleWorker> {
        &self.workers[index % self.workers.len()]
    }

    fn with_worker<T>(
        &self,
        index: usize,
        action: impl FnOnce(&mut OracleWorker) -> Result<T>,
    ) -> Result<T> {
        let mut worker = self
            .worker_for(index)
            .lock()
            .map_err(|_| anyhow!("oracle worker mutex poisoned"))?;
        action(&mut worker)
    }

    /// Evaluate XML on the next worker in round-robin order.
    pub fn eval_xml(&self, xml: &str) -> Result<OracleOutput> {
        let index = self.next.fetch_add(1, Ordering::Relaxed);
        self.with_worker(index, |worker| worker.eval_xml(xml))
    }

    /// Evaluate a share code on the next worker in round-robin order.
    pub fn eval_share_code(&self, code: &str) -> Result<OracleOutput> {
        let index = self.next.fetch_add(1, Ordering::Relaxed);
        self.with_worker(index, |worker| worker.eval_share_code(code))
    }

    /// Evaluate share codes in parallel. Results are returned in input order.
    pub fn eval_batch_share_codes(&self, codes: &[String]) -> Vec<Result<OracleOutput>> {
        use rayon::prelude::*;

        codes
            .par_iter()
            .enumerate()
            .map(|(index, code)| self.with_worker(index, |worker| worker.eval_share_code(code)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{OraclePool, normalize_pob_source};
    use std::path::Path;

    #[test]
    fn normalizes_repository_root_to_src() {
        let Some(root) = option_env!("CARGO_MANIFEST_DIR") else {
            return;
        };
        let vendor = Path::new(root)
            .parent()
            .and_then(Path::parent)
            .map(|root| root.join("vendor/PathOfBuilding-PoE2"));
        if let Some(vendor) =
            vendor.filter(|vendor| vendor.join("src/HeadlessWrapper.lua").is_file())
        {
            let source = normalize_pob_source(Some(&vendor)).expect("normalize");
            assert!(source.ends_with("src"));
        }
    }

    #[test]
    fn pool_always_has_a_worker_count() {
        // Constructing a pool requires a real PoB checkout; only assert the
        // clamp rule through the public API shape when it is available.
        let Some(root) = option_env!("CARGO_MANIFEST_DIR") else {
            return;
        };
        let vendor = Path::new(root)
            .parent()
            .and_then(Path::parent)
            .map(|root| root.join("vendor/PathOfBuilding-PoE2"));
        if let Some(vendor) =
            vendor.filter(|vendor| vendor.join("src/HeadlessWrapper.lua").is_file())
            && let Ok(pool) = OraclePool::new(Some(&vendor), 0)
        {
            assert_eq!(pool.len(), 1);
            assert!(!pool.is_empty());
        }
    }
}
