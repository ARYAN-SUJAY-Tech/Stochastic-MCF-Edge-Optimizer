# Stochastic-MCF Edge Optimizer

Multi-paradigm mathematical optimization framework for **edge server placement and capacity expansion** on the SNDlib **Janos-US** backbone network, using LP, MILP, probabilistic LP rounding, and non-linear (convex and non-convex) solvers.

Team: Aatraya Mukherjee, Aryan Sujay, Binish Sood.

---

## 1. The problem in plain words

We have a telecom backbone: cities (nodes) connected by fibre links (edges), and traffic demands between cities.

We want to place **K edge servers** in K cities so that traffic reaches a server with **as little propagation delay as possible**. Links start with (almost) no bandwidth, so we also have to **buy capacity** in 64 Gbps modules. Everything (servers plus modules) must fit inside a **CapEx budget B**.

**Janos-US:** 26 nodes, 84 directed links (42 physical links, both directions), 650 demands.

**Decisions**

| Symbol | Meaning | Type |
|---|---|---|
| `y_i` | is there a server in city *i*? | binary (0/1) |
| `z_e` | number of 64 Gbps modules bought on link *e* | integer |
| `w_{d,p}` | fraction of demand *d* sent over path *p* | continuous in [0,1] |

**Objective:** minimise total demand-weighted latency, the sum over demands and paths of `demand_d * delay_p * w_{d,p}`.

**Constraints:** exactly K servers; every demand fully routed; a path may only be used if a server sits at its end; link flow is at most the installed capacity; server cost plus module cost is at most B.

---

## 2. The five tracks (who owns what)

All tracks solve the same underlying problem, with progressively harder mathematics.

| File | Track | Owner | Idea |
|---|---|---|---|
| `tracks/track1_easy_lp.py` | Easy LP | Aryan | Relax `y` and `z` to continuous and solve a multi-commodity-flow LP. Gives a **lower bound** and a fractional server vector `y_hat`. |
| `tracks/track2_hard_milp.py` | Hard Track 1 | Binish | Exact MILP (true binary `y`, integer `z`) with Yen's k-shortest paths. Gives the **global optimum** and the **Price of Realism**. |
| `tracks/track3_probabilistic.py` | Hard Track 2 | Aryan | Use `y_hat` from Track 1 as a probability distribution, sample server sets, solve a fast sub-LP for each, and keep the best. A **near-optimal heuristic**, much faster than the MILP. |
| `tracks/track4_5_custom_extensions.py` | Custom Ext. I | Aatraya | Replace constant delay with **M/M/1 queuing delay** (convex). Solved by SOCP or piecewise linearisation. |
| (same file) | Custom Ext. II | Aatraya | Capacity cost with **economies of scale** (`alpha * z^gamma`, concave, so non-convex). Solved with SOS2 or IPOPT multi-start. |

`compare_results.ipynb` loads every track's result file, prints comparison tables and plots.

> Status: Tracks 1, 2, 3 and the shared `edgeopt/` package are implemented and cross-checked (LP = MILP = heuristic on Janos-US). Tracks 4 and 5 are a standalone script with its own parser and command-line flags (see section 9). The notebook is still to do.

### How the bounds fit together

```
Z*_LP (Track 1)  <=  Z*_MILP (Track 2)  <=  Z_heuristic (Track 3)
   lower bound          true optimum          best sampled solution
```

- **Heuristic optimality gap** = (Z_heuristic - Z*_MILP) / Z*_MILP * 100%
- **Price of Realism** = (Z*_MILP - Z*_LP) / Z*_LP
- If the MILP has not been run, Track 3 reports its gap to the LP lower bound instead.

---

## 3. Repository layout

```
edge-server-optimization/
├── README.md
├── config.json              # all tunable parameters in one place
├── requirements.txt
├── data/                    # put janos-us.json (or any dataset) here
├── results/                 # each track writes <track>.json here (git-ignored)
├── edgeopt/                 # shared package used by every track
│   ├── config.py            # Config object (reads config.json + CLI overrides)
│   ├── network.py           # JSON loader, Haversine distance, Network object
│   ├── paths.py             # Yen's k-shortest paths with caching
│   ├── routing.py           # fixed-placement routing sub-LP
│   └── metrics.py           # save/load results, gap %
├── tests/                   # python -m pytest -q
├── tracks/
│   ├── track1_easy_lp.py
│   ├── track2_hard_milp.py
│   ├── track3_probabilistic.py
│   └── track4_5_custom_extensions.py   # Aatraya: Custom I (convex) and II (non-convex), standalone script
└── compare_results.ipynb
```

Both `edgeopt/` and `tracks/` need an (empty) `__init__.py`.

---

## 4. Setup

Requires Python 3.9+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Solver: LPs are solved with **HiGHS** through SciPy, with sparse matrices. No separate solver install is needed. Track 4 and Track 5 additionally need their own solvers (CVXPY/MOSEK, IPOPT); add them to `requirements.txt` when you use them.

---

## 5. Running

Always run from the repository root, using `python -m` so the imports work.

```bash
# Track 1: Easy LP relaxation (writes results/track1_easy_lp.json)
python -m tracks.track1_easy_lp --data data/janos-us.json

# Track 3: probabilistic rounding (runs Track 1's LP internally as Phase I)
python -m tracks.track3_probabilistic --data data/janos-us.json --trials 200 --seed 42
```

Useful flags, available on both tracks unless noted:

| Flag | Meaning |
|---|---|
| `--config` | path to a config file (default `config.json`) |
| `--data` | dataset JSON |
| `--K` | number of servers |
| `--budget` | CapEx budget B |
| `--trials` | Monte Carlo trials (Track 3 only) |
| `--seed` | RNG seed, for reproducible runs (Track 3 only) |
| `--method systematic\|weighted` | sampling method (Track 3 only) |
| `--k_paths` | paths per (origin, server) pair (Track 3 only) |

Command-line flags override `config.json`.

---

## 6. Configuration (`config.json`)

| Key | Default | Meaning |
|---|---|---|
| `data_path` | `data/janos-us.txt` | dataset (`.txt` = SNDlib native, preferred; `.json` also works) |
| `K` | 5 | number of edge servers |
| `budget` | 150000 | CapEx budget B (ignored when `budget_factor` is set) |
| `budget_factor` | null | if set, **B = factor x the minimum feasible CapEx** (computed by the code). Needs at least ~1.01 because modules are whole numbers |
| `server_cost` | 1000 | cost per server (not in SNDlib data, so this is a model parameter the team must agree on) |
| `module_capacity` | 64.0 | fallback only: used when the data gives no module capacity (the native file does) |
| `module_cost` | 1000 | fallback only: used when the data gives no module cost (the native file does, per link) |
| `base_capacity` | 0.0 | pre-installed capacity per link (0 in the native Janos file) |
| `delay_us_per_km` | 5.0 | fibre propagation delay |
| `delay_from` | `haversine` | `haversine` computes link length from node coordinates (as in the report); `length` uses the link's own `dist`/`length` field |
| `demand_scale` | 0.001 | multiplies every demand volume. Use it to fix units (e.g. `0.001` if the file is in Mbps but capacity is in Gbps) |
| `links_directed` | `auto` | `auto` detects whether both directions are listed; or `yes` / `no` |
| `integer_modules` | `true` | Phase II solves capacity modules as whole numbers (small MILP with servers fixed). `false` = fast LP, then round modules up |
| `milp_time_limit` | 20 | seconds allowed per Phase II sub-problem when `integer_modules` is true |
| `k_paths` | 3 | Yen's k |
| `n_trials` | 200 | Monte Carlo trials |
| `seed` | 42 | RNG seed |
| `sampling` | `systematic` | `systematic` or `weighted` |
| `results_dir` | `results` | where result JSONs go |
| `field_map` | `{}` | rename JSON keys, e.g. `{"lat": "latitude"}` |

---

## 7. Using a different dataset

The code is not tied to Janos-US.

**Preferred: SNDlib native files (`.txt`)**, downloaded from sndlib.put.poznan.pl. They carry the real per-link module capacity and cost, pre-installed capacity, node coordinates and demands, so nothing has to be guessed. Janos-US lists 84 directed links (both directions), 26 nodes and 650 demands (total 80,000, routing unit 1, module capacity 64, module cost 117 to 879 per link). Link delay is computed with Haversine distance from the node coordinates, as in the report. Only the first module of a link is used.

**Also supported: JSON.** `janos-us.json` and `germany50.json` load without changes. They use the networkx node-link format:

```json
{"directed": false,
 "graph": {"name": "janos_us", "demands": {"0": {"1": 240.0, "2": 544.0}}},
 "nodes": [{"id": 0, "name": "Seattle", "pos": [-122.3, 47.45]}],
 "edges": [{"source": 0, "target": 2, "dist": 1093.37}]}
```

Here `pos` is `[longitude, latitude]`, `demands` is `{origin: {destination: volume}}`, and `"directed": false` makes the loader mirror each edge (janos-us: 42 edges become 84 directed links). These files carry no capacity or module cost, so `module_cost` and `base_capacity` come from `config.json`.

A flat layout is also accepted. Drop in any JSON of this shape:

```json
{
  "name": "my-network",
  "nodes":   [{"id": "Atlanta", "lat": 33.7, "lon": -84.4, "server_cost": 1000}],
  "links":   [{"source": "Atlanta", "target": "Chicago", "capacity": 0, "module_cost": 500}],
  "demands": [{"source": "Atlanta", "target": "Chicago", "volume": 12.5}]
}
```

- `server_cost`, `capacity`, `module_cost` and `length` (km) are optional; missing values fall back to `config.json`.
- Without `length`, link delay is computed from node `lat`/`lon` (Haversine distance times `delay_us_per_km`).
- Common alternative key names (`latitude`, `from`/`to`, `edges`, `volume`/`demand`, ...) are recognised automatically. For anything else, use `field_map` in `config.json`.
- Nodes or links may also be dicts keyed by id.
- Unknown node ids in links or demands raise a clear error.

If the loader cannot read a new file, fix `edgeopt/network.py` only. No track code should need to change.

---

## 8. How Tracks 1 and 3 work

### Track 1: Easy LP relaxation

Treats the problem as a **multi-commodity flow** and relaxes `y_i` to [0,1] and `z_e` to continuous values.

Each demand origin `s` sends one unit of flow. At every node, flow either passes through or is *absorbed* by a server:

```
outflow - inflow + a[s,i] = 1 if i is the origin s, else 0,      0 <= a[s,i] <= y_i
```

Then: `sum_i y_i = K`, link flow is at most `base + 64 * z_e`, and CapEx is at most B.

Why not the formulation in the original PDF? Its flow-conservation right-hand sides (`1 - y_i` at the source, `-y_i` elsewhere) sum to `1 - K`, but net flow must sum to 0, so it is infeasible for K > 1. The absorption variables `a[s,i]` fix that.

Outputs: `Z*_LP` (lower bound), the fractional vector `y_hat` (input to Track 3), fractional modules, CapEx breakdown, and mean latency.

### Track 3: Probabilistic LP rounding

**Phase I:** solve Track 1's LP to get `y_hat`, which sums to K.

**Phase II:** repeat for N trials:
1. **Sample** K distinct cities using `y_hat` as probabilities.
2. **Solve a small sub-problem** with those servers fixed (path fractions plus capacity modules). By default modules are whole numbers, so this is a small MILP, much smaller than the full MILP of Track 2. With `integer_modules: false` it is a pure LP: modules are rounded **up** afterwards, and if that breaks the CapEx budget the budget is shrunk by the overshoot and the LP re-solved.
3. Check the CapEx budget on the whole-module values.
4. Keep the best feasible solution.

Sampling methods:
- `systematic` (default): picks exactly K distinct cities and keeps `P(i selected) = y_hat_i`, so cities with `y_hat = 1` are always chosen.
- `weighted`: plain sequential sampling without replacement, as in the report.

Speed-ups:
- Sampled placements are cached, so repeated draws cost nothing.
- Trial 0 is the top-K cities by `y_hat`, a free greedy baseline.
- Paths are computed lazily, only to cities that actually get sampled.
- Demands are aggregated by origin. This is exact and shrinks the model a lot (650 demands become at most 26 origins).

### Modelling assumptions

- A demand is served by **one of the chosen servers**. Its target node in the dataset is ignored, so only the **origin** matters.
- Delay is propagation only (`km * 5 us/km`, in ms). Queuing delay belongs to Track 4.
- Capacity is purchasable on every link, so the budget is the only thing that limits capacity. Modules cost nothing in the objective, but a tiny CapEx tie-breaker is added so the LP does not buy modules it does not need. It is excluded from the reported Z.
- Link capacity is **per direction**.

---

## 9. Result file contract (for all tracks)

Every track must write `results/<track_name>.json` via `edgeopt.metrics.save_result`. The notebook relies on these keys:

| Key | Required | Meaning |
|---|---|---|
| `track` | yes | short track name |
| `dataset` | yes | dataset name |
| `objective` | yes | final objective value Z |
| `solve_time_s` or `total_time_s` | yes | wall-clock time |
| `capex` | yes | total CapEx as a single number |
| `server_names` | if applicable | list of chosen city names (Tracks 2 and 3; Track 1 has the fractional `y_hat` instead) |
| `modules_total` | optional | total capacity modules |
| `lower_bound` | optional | Track 1 and Track 3 |
| `config` | optional | the config used, for reproducibility |

File names expected by the code and notebook:

```
results/track1_easy_lp.json
results/track2_hard_milp.json         <- Binish: Track 3 reads "objective" from this file to report the true gap
results/track3_probabilistic.json
results/track4_custom_convex.json
results/track5_custom_nonconvex.json
```

### For teammates writing tracks

- Load data and parameters with `Config.load()` and `load_network()`. Do not parse the JSON yourself.
- Reuse `PathCache` for Yen's paths.
- **Binish:** `edgeopt.routing.solve_fixed_placement(net, servers, cache, cfg)` solves the routing for a fixed server set. You can use it to cross-check your MILP's placement.
- **Aatraya:** `track4_5_custom_extensions.py` has its own parser and CLI (`--demand-scale`, `--B`, `--K`). Keep the values identical to `config.json`, and consider writing `results/track4_custom_convex.json` and `results/track5_custom_nonconvex.json` in the contract format so the notebook can load them. Your earlier idea of using this loader is optional. Add new parameters (`gamma`, `alpha`, safety threshold) to `edgeopt/config.py` and `config.json`, not as hard-coded constants.
- If you need a change in `edgeopt/`, tell the team first. Every track imports it.

---

## 10. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `ModuleNotFoundError: edgeopt` / `tracks` | Run from the repo root with `python -m tracks.<name>`, and check both folders have `__init__.py`. |
| `LP relaxation failed ... infeasible` | The budget cannot pay for the capacity the traffic needs. Raise `budget`, lower `module_cost`, or check units. |
| `No feasible placement found` | Raise `--trials` or `--budget`, or check `module_cost`. |
| `No 'nodes' section found` | Your JSON key names differ. Add them to `field_map` or extend the aliases in `edgeopt/network.py`. |
| `Link references unknown node` | Node ids in links or demands do not match the node list (check spelling and case). |
| Janos-US shows 42 links, not 84 | Set `links_directed` to `no` so each link is mirrored (normally automatic from the file's `directed` flag). |
| `infeasible` / budget too small | The error message prints the minimum CapEx. Raise the budget, or use `budget_factor` (e.g. 1.10), which sets B from that minimum automatically. |
| Results differ between runs | Fix `--seed`. Track 1 is deterministic; only Track 3 sampling is random. |

---

## 11. Notes for the report

- Use the SNDlib native file for final numbers. Regenerate every number in the PDFs (objective values, timings, CapEx, `y_hat` table) from an actual run. Do not reuse the example figures.
- State the Easy-track conservation fix (section 8) and how Track 3 handles modules (whole-number sub-MILP by default, or LP then round up).
- If the budget is large enough not to bind, the LP picks whole servers and Track 3 trivially matches it (one unique placement). Compare the tracks at budgets where the budget binds.
- Report the heuristic gap against the MILP when `track2_hard_milp.json` exists, and against the LP bound otherwise.
- Track 3 saves a `convergence` list (best objective so far after each trial) that the notebook can plot.

---

## 12. Parameters to agree on as a team, and what we found

Shipped defaults: `data/janos-us.txt`, K = 5, B = 150,000, server cost 1,000, `demand_scale` = 0.001 (demands treated as Mbps, capacity as Gbps), k_paths = 3. These match Aatraya's runs and the budget in the PDFs, so Tracks 1 to 5 solve the same instance. **The 0.001 unit conversion is an assumption**: the SNDlib file only says routing unit 1 and module capacity 64, with no unit names. Confirm it with the problem statement.

Module capacity (64) and per-link module cost (117 to 879) come from the native file. Everything else (K, server cost, k_paths, `demand_scale`, budget) must be identical across tracks. Use `--demand_scale` and `--budget` / `--budget_factor` on the CLI to experiment; edit `config.json` to change the team default.

Findings on Janos-US (native file), K = 5. They hold for both unit conventions (`demand_scale` 1 and 0.001), only the scale of Z and CapEx changes:

- LP bound, exact MILP (Track 2) and probabilistic rounding (Track 3) all give the same placement: SanFrancisco, Dallas, Chicago, NewYork, Atlanta. With `demand_scale` 0.001: Z = 139.9656 ms*Gbps, CapEx 13,635 (21 modules), Price of Realism 0%, heuristic gap 0%. With `demand_scale` 1: Z = 139,965.5653, CapEx 349,519 (898 modules).
- The LP picks whole servers, so Track 3 draws one unique placement in 200 trials. This holds for K = 1, 2, 3, 5 and 8: the cheapest network and the lowest-latency network coincide, so the budget never forces a trade-off and the relaxation is tight.
- So on this data and model the heuristic gap is 0% because the LP is already integral, not by luck. State this in the report. To make Track 3 do real work, the model needs something that makes the relaxation fractional, for example different server costs per city, limits on the modules per link, or other datasets.

---

## 13. Testing and comparing

```bash
python -m pytest -q                      # 6 sanity tests for loader, sampling, bounds chain, reproducibility
python -m tracks.track1_easy_lp
python -m tracks.track2_hard_milp
python -m tracks.track3_probabilistic
jupyter notebook compare_results.ipynb   # table, PASS/FAIL consistency checks, plots
```

What should agree across tracks (same K, budget, demand_scale):

- Z*_LP <= Z*_MILP <= Z_heuristic (Track 1, Track 2, Track 3). On Janos-US all three are equal.
- Tracks 2 and 3 choose the same servers, and Track 3 CapEx is at least the MILP's optimum CapEx for the same placement.
- Custom Extensions I and II optimise a different objective (queuing delay, concave capacity cost), so only their latency, server choice and budget compliance are comparable. A relative latency difference of about 1e-6 is expected from the Earth radius used in the Haversine formula.
- Track 3 is reproducible with a fixed `--seed`.
