# poe2-forge (`stross`)

High-throughput native Rust 2024 build engine, Pinnacle Boss simulator, multi-stage optimizer, and adversarial verification suite for **Path of Exile 2** (`PathOfBuilding-PoE2`).

## Architecture

```text
vendor/PathOfBuilding-PoE2 (Lua)
        │
        ▼  tools/ir-compiler (extract_ir.lua -> rkyv)
   data/ir.rkyv (zero-copy GameIr)
        │
        ├──▶ pob-ir      Zero-copy schema, PassiveGraph, dense StatId & ModFlags
        ├──▶ pob-calc    Allocation-free DenseSnapshot/ScratchEval, legality & EHP/DPS
        ├──▶ pob-sim     Discrete-event Pinnacle Boss sim, cadence graph, Poison, Shadow overlay
        ├──▶ pob-opt     Dominance pruning, contracted Graph-SA, synergy screening, BCD, MAP-Elites
        ├──▶ pob-oracle  Headless PoB2 LuaJIT worker pool, XML/share-code codec, differential fuzzing
        └──▶ pob-cli     Unified CLI: sync, compile-ir, oracle-test, verify, optimize, audit, export-pob
```

### Hard Architectural Boundaries

- **IR-driven game constants**: Patch tables, base items, skills, and passive trees compile from `PathOfBuilding-PoE2` into `data/ir.rkyv`; simulation and optimizer code never hardcodes patch drift constants outside compiled IR/config overlays.
- **Zero-drift PoB2 parity**: Native `pob-calc` evaluates exported builds within `< 0.01%` relative drift against live Headless PoB2 (`OraclePool`) across 37 DPS, EHP, max-hit, crit, accuracy, spirit, attribute, resource, and mitigation metrics.
- **Allocation-free inner loop**: `CalcEngine::evaluate_tree_delta` mutates pre-allocated `ScratchEval` buffers for passive tree Graph-SA without heap allocation.
- **Strict PoE 2 legality & earned conditions**: Enforces `<= 3` prefixes and `<= 3` suffixes on rare equipment, `<= 6` charm slots, attribute requirements, weapon-set passive caps (`<= 24`), and clean `<Config>` blocks (only `enemyLevel` and `enemyIsBoss`, zero unearned buffs/debuffs).
- **Modular Day-0 Shadow overlay**: 1.0.0 Shadow mechanics (Shroud, Shade, Darkness, Ambush, Immobilise, Dark Fortune) live behind `ShadowOverlayConfig` (`enabled = false` by default), isolating `0_5` blind historical runs from future-patch priors.

## Workspace Crates

| Crate | Purpose |
| --- | --- |
| [`tools/ir-compiler`](tools/ir-compiler/Cargo.toml) | Extracts `PathOfBuilding-PoE2` Lua data via `extract_ir.lua` and compiles `data/ir.rkyv` + `StatId` table |
| [`crates/pob-ir`](crates/pob-ir/Cargo.toml) | Zero-copy `rkyv` IR schema (`GameIr`), `PassiveGraph`, attribute highway pools, and bitflags |
| [`crates/pob-calc`](crates/pob-calc/Cargo.toml) | Deterministic modifier DB, PoE 2 defence/crit math, weapon calculation, and `LegalityReport` |
| [`crates/pob-sim`](crates/pob-sim/Cargo.toml) | Event-driven Pinnacle Boss simulator, `Producer -> Consumer` cadence scoring, Poison tracker, Waystone clear proxy, and `ShadowOverlay` |
| [`crates/pob-opt`](crates/pob-opt/Cargo.toml) | Multi-stage Early/Mid/Late build optimizer (pruning, contracted Graph-SA, suffix tax, synergy screening, BCD, MAP-Elites) |
| [`crates/pob-oracle`](crates/pob-oracle/Cargo.toml) | Headless LuaJIT `OraclePool`, PoB2 XML builder/parser, deflate+base64 share-code codec, and parity fuzzer |
| [`crates/pob-cli`](crates/pob-cli/Cargo.toml) | End-to-end CLI (`sync`, `compile-ir`, `oracle-test`, `verify`, `optimize`, `audit`, `export-pob`) |

## CLI Reference

Build and run commands from the repository root (`/home/kai/Programming/stross` or your clone):

```bash
# 1. Sync vendored PathOfBuilding-PoE2
cargo run --release -p pob-cli -j 6 -- sync

# 2. Compile zero-copy IR from vendor/PathOfBuilding-PoE2
cargo run --release -p pob-cli -j 6 -- compile-ir

# 3. Smoke-test Headless PoB2 reference share codes
cargo run --release -p pob-cli -j 6 -- oracle-test --workers 4

# 4. Differential parity fuzzer (native pob-calc vs live Headless PoB2)
cargo run --release -p pob-cli -j 6 -- verify --count 1000 --workers 4 --max-drift 0.0001

# 5. Run the multi-stage optimizer (add --shadow-overlay for Day-0 Shadow mechanics)
cargo run --release -p pob-cli -j 6 -- optimize --threads 4 --seed 42 --out out/opt.json

# 6. Run Gate 5 Audit Suite (Zero-Drift Export, Blind 0_5 Sanity, Adversarial Perturbations)
cargo run --release -p pob-cli -j 6 -- audit --top-k 10 --workers 4 --threads 4

# 7. Export an optimized build to a PoB2 share code
cargo run --release -p pob-cli -j 6 -- export-pob --stage late --rank 1 --threads 4
```

Pass `--raw` to `export-pob` to emit only the share code string without JSON metadata.
Pass `--tree-image out/tree.svg` to also write an SVG picture of the selected build's allocated passive tree (nodes coloured by kind, edges between allocated nodes, and a title block with DPS/EHP).

## Verification & Audit Gates

Run lints and tests across the workspace:

```bash
cargo clippy --workspace --all-targets -j 6
cargo test --workspace -j 6
```

`pob-cli audit` enforces three automated verification suites on the top-10 winners across the Pareto frontier and MAP-Elites archive:

1. **Zero-Drift Export (`zero_drift_export`)**: Exports each build to XML and a PoB2 share code, checks decode round-trip, verifies strict item/charm/config legality, and evaluates the share code in live Headless PoB2 (`OraclePool`) against native `pob-calc` (`< 0.01%` relative drift).
2. **Blind Historical Sanity (`blind_historical_sanity`)**: Runs unconstrained optimization on `0_5` (`shadow_overlay = false`), confirms multi-skill feasible winners surface, and verifies they outrank adversarial cadence-exploit, OOM mana-starvation, 1-HP glass-cannon, and uncapped-resist/negative-spirit traps.
3. **Adversarial Perturbations (`adversarial_perturbations`)**: Re-scores the top-10 builds with the Shadow overlay enabled across `strict_single_hit`, `half_shade_darkness_uptime`, `disabled_immobilise`, `kiting_downtime` (3 boss downtime windows totaling 25% of the fight), and `combined_worst_case`, reporting base vs. robust rankings and retention curves.
