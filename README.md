# Stochastic-MCF Edge Optimizer

Multi-paradigm mathematical optimization framework for **edge server placement and capacity expansion** on the SNDlib **Janos-US** backbone network, using LP, MILP, probabilistic LP rounding, and non-linear (convex and non-convex) solvers.

Team: Aatraya Mukherjee, Aryan Sujay, Binish Sood.

**Headline result (K = 5, B = 150,000):** the LP, the exact MILP, the heuristic and a brute-force search all pick **San Francisco, Dallas, Chicago, New York, Atlanta**, with a demand-weighted delay of **139.97 ms·Gbps** (1.75 ms per Gbps of traffic). The price of realism in latency is 0%, but whole modules raise the cheapest CapEx from **5,341 (LP) to 13,635 (MILP), +155%**, and below B = 13,635 the MILP's delay climbs to 178.5 at B = 12,400 (**+27.5%**) while the LP still reports 139.97. See section 11.

---

## 1. The problem in plain words

We have a telecom backbone: cities (nodes) connected by fibre links (edges), and traffic demands between cities.

We want to place **K = 5 edge servers** in 5 of 26 cities so that traffic reaches a server with **as little propagation delay as possible**. Links start with no bandwidth, so we also have to **buy capacity** in whole 64 Gbps modules with link-specific prices. Everything (servers plus modules) must fit inside a **CapEx budget B**.

### Dataset: Janos-US (SNDlib native format, `data/janos-us.txt`)

| Item | Value |
|---|---|
| Nodes | 26 cities, with longitude and latitude |
| Links | 42 physical fibre links, modelled as 84 directed arcs |
| Demands | 650 origin-destination pairs; total volume 80,000 (file units) |
| Module capacity | 64 on every link |
| Module cost | 117 to 879 per link (mean 468), set by link length |
| Pre-installed capacity | 0 on every link |
| Largest origins | Washington DC, Dallas, Chicago, New York, San Francisco |

Three quantities are not in the file and are model parameters: **server cost** (1,000 per server), **fibre delay** (5 µs per km, on Haversine distance from the coordinates) and the unit conversion **`demand_scale` = 0.001**, which treats demands as Mbps and capacity as Gbps. That conversion is an assumption (the file names no units); it gives 80 Gbps of total traffic. Link delays range from 0.75 to 5.72 ms.

### Why optimisation is needed

There are 65,780 ways to pick 5 of 26 cities, and each placement changes how traffic routes and therefore which links need capacity. Enumerating all 65,780 placements with shortest-path routing: the best scores 139.97 ms·Gbps, the average 278.8, the worst 821.8, and simply taking the five highest-demand cities scores 167.9 (20% worse than the optimum). Capacity adds a second layer, because CapEx is shared between servers and modules, so placement, routing and purchasing must be decided together.

### Notation

| Symbol | Meaning | Janos-US value |
|---|---|---|
| `V`, `E` | cities and directed links | 26, 84 |
| `S` | origins with traffic (demand summed over destinations) | 26 |
| `v_s` | traffic entering at origin `s` (Gbps) | total 80 |
| `tau_e` | propagation delay of link `e` (ms) | 0.75 to 5.72 |
| `K` | number of edge servers | 5 |
| `c_i`, `c_e` | cost of a server at `i`, cost of one module on link `e` | 1,000; 117 to 879 |
| `C`, `C0_e` | module capacity, pre-installed capacity (Gbps) | 64; 0 |
| `B` | CapEx budget | 150,000 (default) |

**Decisions:** `y_i` (server in city *i*, binary in the MILP, [0,1] in the LP), `z_e` (modules on link *e*, integer in the MILP, continuous in the LP), and routing variables (`x_{s,e}` link shares in the LP, `w_{s,p}` path shares in the MILP).

**Objective:** minimise total demand-weighted propagation delay, `sum_s sum_p v_s * tau_p * w_{s,p}`.

**Constraints:** exactly K servers; every origin's traffic fully routed; traffic may only end where a server is; link load is at most the capacity bought; server cost plus module cost is at most B.

---

## 2. The five tracks (who owns what)

All tracks solve the same underlying problem, with progressively harder mathematics.

| File | Track | Owner | Idea |
|---|---|---|---|
| `tracks/track1_easy_lp.py` | Track 1: Easy LP | Aryan | Relax `y` and `z` to continuous and solve a multi-commodity-flow LP. Gives a **lower bound** and a fractional server vector `y_hat`. |
| `tracks/track2_hard_milp.py` | Track 2: Hard MILP | Binish | Exact MILP (binary `y`, integer `z`) over Yen's 3 shortest paths per origin-server pair, solved to a 1e-6 relative gap with HiGHS. Gives the **global optimum** and the **price of realism**. |
| `tracks/track3_probabilistic.py` | Track 3: Probabilistic LP rounding | Aryan | Use `y_hat` from Track 1 as probabilities, sample up to 200 server sets, solve a small fixed-placement sub-MILP (routing plus integer modules) for each, and keep the best. A **fast heuristic**. |
| `tracks/track4_5_custom_extensions.py` | Custom Extension I (Track 4) | Aatraya | Add an **M/M/1 queuing delay** term (convex). Solved as an SOCP (CVXPY, Clarabel) with rounding and exact refinement, and as a tangent-cut MILP (HiGHS). |
| (same file) | Custom Extension II (Track 5) | Aatraya | Capacity cost with **economies of scale** (`alpha_e * z_e^gamma`, concave, so non-convex). Solved as an SOS2 piecewise-linear MILP (HiGHS) and with IPOPT multi-start (CasADi). |

`compare_results.ipynb` loads every track's result file, prints a summary table and consistency checks (OK / MISMATCH), and plots runtime, CapEx and Track 3 convergence.

### How the bounds fit together

```
Z*_LP (Track 1)  <=  Z*_MILP (Track 2)  <=  Z_heuristic (Track 3)
   lower bound          true optimum          best sampled solution
```

The LP relaxes `y` and `z` and allows any route, so it can only do better than the MILP. Track 3 returns a feasible MILP solution, so it can only do worse.

- **Price of realism** = (Z*_MILP - Z*_LP) / Z*_LP
- **Heuristic gap** = (Z_heuristic - Z*_MILP) / Z*_MILP
- If the MILP has not been run, Track 3 reports its gap to the LP lower bound instead.

---

## 3. Repository layout

```
Stochastic-MCF-Edge-Optimizer/
├── README.md
├── config.json              # all tunable parameters for Tracks 1-3
├── requirements.txt
├── compare_results.ipynb    # summary table, checks, plots
├── data/
│   ├── janos-us.txt         # SNDlib native file (used for all reported numbers)
│   ├── janos-us.json        # node-link JSON version
│   └── germany50.json       # used by the Track 4/5 Germany50 run
├── results/                 # Tracks 1-3 write <track>.json here (git-ignored)
├── edgeopt/                 # shared package used by Tracks 1-3
│   ├── config.py            # Config object (reads config.json + CLI overrides)
│   ├── network.py           # native/JSON loader, Haversine distance, Network object
│   ├── paths.py             # Yen's k-shortest paths with caching
│   ├── routing.py           # fixed-placement routing sub-problem (sub-MILP or LP)
│   └── metrics.py           # save/load results, gap %
├── tests/
│   └── test_tracks.py       # python -m pytest -q
└── tracks/
    ├── track1_easy_lp.py
    ├── track2_hard_milp.py
    ├── track3_probabilistic.py
    ├── track4_5_custom_extensions.py   # Custom I (convex) and II (non-convex), standalone script
    ├── results_janos.json              # saved Track 4/5 results on Janos-US
    └── results_germany.json            # saved Track 4/5 results on Germany50
```

---

## 4. Setup

Requires Python 3.9+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Solvers:
- **Tracks 1 to 3:** all LPs and MILPs use **HiGHS** through SciPy, with sparse matrices. No separate solver install is needed.
- **Tracks 4 and 5:** **CVXPY** (Clarabel, its default conic solver) for the SOCP, HiGHS for the tangent-cut and SOS2 MILPs, and **CasADi/IPOPT** for the non-linear program. `cvxpy` and `casadi` are already in `requirements.txt`. A commercial solver such as MOSEK can optionally be passed with `--solver`.

---

## 5. Running

Always run from the repository root, using `python -m` for Tracks 1 to 3 so the imports work.

```bash
python -m pytest -q                                            # 6 tests
python -m tracks.track1_easy_lp                                # writes results/track1_easy_lp.json
python -m tracks.track2_hard_milp                              # writes results/track2_hard_milp.json
python -m tracks.track3_probabilistic --trials 200 --seed 42   # writes results/track3_probabilistic.json
python tracks/track4_5_custom_extensions.py data/janos-us.txt --out tracks/results_janos.json
jupyter notebook compare_results.ipynb
```

Tight-budget example (section 11.2): set `"budget": 12800` and `"milp_time_limit": 300` in `config.json`, then rerun Track 2 (and Track 3 to compare).

### Flags for Tracks 1 and 3

Command-line flags override `config.json`.

| Flag | Meaning |
|---|---|
| `--config` | path to a config file (default `config.json`) |
| `--data` | dataset file (`.txt` native or `.json`) |
| `--K` | number of servers |
| `--budget` | CapEx budget B |
| `--budget_factor` | B = factor x minimum feasible CapEx (overrides `--budget`) |
| `--demand_scale` | multiply demand volumes (unit conversion) |
| `--trials` | Monte Carlo trials (Track 3 only) |
| `--seed` | RNG seed, for reproducible runs (Track 3 only) |
| `--method systematic\|weighted` | sampling method (Track 3 only) |
| `--k_paths` | paths per (origin, server) pair (Track 3 only) |

**Track 2** takes no flags: it reads everything (including `budget`, `k_paths` and `milp_time_limit`) from `config.json`. After solving, it re-solves its own placement with `edgeopt.routing.solve_fixed_placement` and asserts the objectives agree within 1e-3.

### Flags for Tracks 4 and 5 (`track4_5_custom_extensions.py`)

This script has its own parser and CLI and does not read `config.json`. Its defaults match the shared config (K = 5, B = 150,000, server cost 1,000, `demand_scale` 0.001, k = 3 paths).

| Flag | Default | Meaning |
|---|---|---|
| `file` (positional) | | dataset (`.txt` native or node-link `.json`) |
| `--methods` | all | any of `c1-socp`, `c1-pwl`, `c2-sos2`, `c2-ipopt` |
| `--K`, `--B`, `--c-server` | 5, 150000, 1000 | servers, budget, server cost |
| `--demand-scale` | 0.001 | file demand units to Gbps (assumed Mbps) |
| `--k-paths` | 3 | Yen's k |
| `--alpha` | 10 | weight of the M/M/1 term (Custom I) |
| `--util-cap` | 0.95 | max link utilisation `f_e <= util_cap * C_e` (Custom I) |
| `--gamma` | 0.8 | economies-of-scale exponent (Custom II) |
| `--n-break` | 8 | SOS2 breakpoints (Custom II) |
| `--starts`, `--seed` | 8, 0 | IPOPT multi-start count and seed (Custom II) |
| `--time-limit` | 300 | MILP time limit (s) |
| `--solver`, `--mip` | | CVXPY solver for `c1-socp`; `--mip` solves it as one MISOCP (needs SCIP, GUROBI or MOSEK) |
| `--module-gbps`, `--module-cost-per-km` | 1.0, 0.78 | assumed module size/cost, JSON inputs only |
| `--out` | | write results to this JSON file |

Germany50 run (assumed module sizes):

```bash
python tracks/track4_5_custom_extensions.py data/germany50.json --methods c1-socp c2-sos2 c2-ipopt --out tracks/results_germany.json
```

---

## 6. Configuration (`config.json`)

Used by Tracks 1 to 3.

| Key | Default | Meaning |
|---|---|---|
| `data_path` | `data/janos-us.txt` | dataset (`.txt` = SNDlib native, preferred; `.json` also works) |
| `K` | 5 | number of edge servers |
| `budget` | 150000 | CapEx budget B (ignored when `budget_factor` is set) |
| `budget_factor` | null | if set, **B = factor x the minimum feasible CapEx** (computed by the code). Needs at least ~1.01 because modules are whole numbers |
| `server_cost` | 1000 | cost per server (not in SNDlib data, so a model parameter) |
| `module_capacity` | 64.0 | fallback only: used when the data gives no module capacity (the native file does) |
| `module_cost` | 1000 | fallback only: used when the data gives no module cost (the native file does, per link) |
| `base_capacity` | 0.0 | pre-installed capacity per link (0 in the native Janos file) |
| `delay_us_per_km` | 5.0 | fibre propagation delay |
| `delay_from` | `haversine` | `haversine` computes link length from node coordinates; `length` uses the link's own `dist`/`length` field |
| `demand_scale` | 0.001 | multiplies every demand volume. `0.001` treats the file as Mbps against Gbps capacity (an assumption) |
| `links_directed` | `auto` | `auto` detects whether both directions are listed; or `yes` / `no` |
| `integer_modules` | `true` | Track 3 Phase II solves capacity modules as whole numbers (small MILP with servers fixed). `false` = fast LP, then round modules up |
| `milp_time_limit` | 20 | seconds allowed for the Track 2 MILP and for each Track 3 sub-MILP. Tight budgets need more (up to 206 s; use 300) |
| `k_paths` | 3 | Yen's k |
| `n_trials` | 200 | Monte Carlo trials (Track 3) |
| `seed` | 42 | RNG seed (Track 3) |
| `sampling` | `systematic` | `systematic` or `weighted` |
| `results_dir` | `results` | where result JSONs go |
| `field_map` | `{}` | rename JSON keys, e.g. `{"lat": "latitude"}` |

---

## 7. Using a different dataset

The code is not tied to Janos-US.

**Preferred: SNDlib native files (`.txt`)**, downloaded from http://sndlib.put.poznan.pl. They carry the real per-link module capacity and cost, pre-installed capacity, node coordinates and demands, so nothing has to be guessed. Link delay is computed with Haversine distance from the node coordinates. Only the first module type of a link is used.

**Also supported: JSON.** `janos-us.json` and `germany50.json` load without changes. They use the networkx node-link format:

```json
{"directed": false,
 "graph": {"name": "janos_us", "demands": {"0": {"1": 240.0, "2": 544.0}}},
 "nodes": [{"id": 0, "name": "Seattle", "pos": [-122.3, 47.45]}],
 "edges": [{"source": 0, "target": 2, "dist": 1093.37}]}
```

Here `pos` is `[longitude, latitude]`, `demands` is `{origin: {destination: volume}}`, and `"directed": false` makes the loader mirror each edge (janos-us: 42 edges become 84 directed links). These files carry no capacity or module cost, so `module_cost` and `base_capacity` come from `config.json` (Tracks 1 to 3) or `--module-gbps` / `--module-cost-per-km` (Tracks 4 and 5).

A flat layout is also accepted by `edgeopt`. Drop in any JSON of this shape:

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

## 8. How the tracks work

### Track 1: Easy LP relaxation

Treats the problem as a **multi-commodity flow** and relaxes `y_i` to [0,1] and `z_e` to continuous values. Variables: `x[s,e]` is the share of origin `s`'s traffic on link `e`; `a[s,i]` is the share absorbed by a server at `i`.

```
min   sum_s sum_e v_s * tau_e * x[s,e]
s.t.  outflow - inflow + a[s,i] = 1 if i is the origin s, else 0     for all s, i
      0 <= a[s,i] <= y_i,   sum_i y_i = K,   0 <= y_i <= 1
      sum_s v_s * x[s,e] <= C0_e + 64 * z_e                           for all e
      sum_i c_i * y_i + sum_e c_e * z_e <= B,   x >= 0, z >= 0
```

Why not the formulation in the original course PDF? Its flow-conservation right-hand sides (`1 - y_i` at the source, `-y_i` elsewhere) sum to `1 - K`, but net flow over all nodes must be 0, so it is infeasible for K > 1. The absorption variables `a[s,i]` fix that.

Outputs: `Z*_LP` (lower bound), the fractional vector `y_hat` (input to Track 3), fractional modules, CapEx breakdown, and mean latency. Solves in about 0.02 s.

### Track 2: Exact MILP

For every origin `s` and every city `t`, `P_s` holds up to 3 shortest loopless paths from `s` to `t` (Yen's algorithm); a path `p` ends at city `t(p)` and has total delay `tau_p`.

```
min   sum_s sum_{p in P_s} v_s * tau_p * w[s,p]
s.t.  sum_{p in P_s} w[s,p] = 1                                       for all s
      w[s,p] <= y_{t(p)}                                              for all s, p
      sum_i y_i = K,   y_i in {0,1}
      sum_s sum_{p in P_s: e in p} v_s * w[s,p] <= C0_e + 64 * z_e,   z_e integer >= 0
      sum_i c_i * y_i + sum_e c_e * z_e <= B,   0 <= w <= 1
```

Three things make this harder than the LP: binary placement (non-convex, combinatorial), integer modules priced per link (every link that carries any traffic costs at least one whole module), and routing restricted to 3 paths per origin-server pair. Solved with HiGHS to a 1e-6 relative gap within `milp_time_limit`.

### Track 3: Probabilistic LP rounding

**Phase I:** solve Track 1's LP to get `y_hat`, which sums to K.

**Phase II:** repeat for N trials (default 200):
1. **Sample** K distinct cities with `P(city i chosen) = y_hat_i`.
2. **Solve a small sub-problem** with those servers fixed (path fractions plus capacity modules). By default modules are whole numbers, so this is a small MILP, much smaller than the full MILP of Track 2. With `integer_modules: false` it is a pure LP: modules are rounded **up** afterwards, and if that breaks the CapEx budget the budget is shrunk by the overshoot and the LP re-solved.
3. Check the CapEx budget on the whole-module values.
4. Keep the best feasible solution.

Sampling methods:
- `systematic` (default): picks exactly K distinct cities and keeps `P(i selected) = y_hat_i`, so cities with `y_hat = 1` are always chosen.
- `weighted`: plain sequential sampling without replacement.

Speed-ups:
- Sampled placements are cached, so repeated draws cost nothing.
- Trial 0 is the top-K cities by `y_hat`, a free greedy baseline.
- Paths are computed lazily, only to cities that actually get sampled.
- Demands are aggregated by origin. This is exact and shrinks the model a lot (650 demands become at most 26 origins).

### Custom Extension I (Track 4): M/M/1 queuing delay (convex)

Propagation delay ignores congestion, so an M/M/1 term is added, with link flow `f_e` and capacity `C_e = C0_e + 64 * z_e`:

```
min  sum_{s,p} v_s * tau_p * w[s,p] + alpha * sum_e f_e / (C_e - f_e)
s.t. f_e <= 0.95 * C_e,   CapEx <= B,   alpha = 10
```

`f / (C - f)` is convex on [0, C) (second derivative `2C / (C - f)^3 > 0`). Two solvers:
- `c1-socp`: with placement relaxed it is a second-order cone program (CVXPY); round to the top-K cities, fix integer modules, then re-optimise routing on the exact term.
- `c1-pwl`: replace the term by tangent cuts and solve a MILP in HiGHS.

### Custom Extension II (Track 5): economies of scale in capacity (non-convex)

The linear module price is replaced by a concave power law in bandwidth `z_e` (Gbps), scaled so that one 64 Gbps block costs its original price:

```
CapEx = sum_i c_i * y_i + sum_e alpha_e * z_e^gamma,   alpha_e = c_e / 64^gamma,   gamma = 0.8
```

`z^gamma` is concave for 0 < gamma < 1, so the budget constraint is non-convex. Two solvers:
- `c2-sos2`: piecewise-linear MILP with SOS2 segments (8 breakpoints, HiGHS).
- `c2-ipopt`: the non-linear program with IPOPT (CasADi) from 8 random starts, then rounding to the top-K cities and polishing.

The extensions change the delay or cost model, so their objectives are not directly comparable with Tracks 1 to 3. Only latency, server choice and budget compliance can be compared.

### Modelling assumptions

- A demand is served by **any one of the chosen servers**. Its destination in the dataset is ignored, so only the **origin** matters (traffic goes to its nearest server).
- Delay is propagation only in Tracks 1 to 3 (`km * 5 us/km`, in ms). Queuing delay is Track 4.
- Capacity is purchasable on every link, so the budget is the only thing that limits capacity. Modules cost nothing in the objective, but a tiny CapEx tie-breaker is added so the solvers do not buy modules they do not need. It is excluded from the reported Z.
- Link capacity is **per direction**.

---

## 9. Result file contract

Tracks 1 to 3 write `results/<track_name>.json` via `edgeopt.metrics.save_result`. The notebook relies on these keys:

| Key | Required | Meaning |
|---|---|---|
| `track` | yes | short track name |
| `dataset` | yes | dataset name |
| `objective` | yes | final objective value Z |
| `solve_time_s` or `total_time_s` | yes | wall-clock time |
| `capex` | yes | total CapEx as a single number |
| `server_names` | if applicable | list of chosen city names (Tracks 2 and 3; Track 1 has the fractional `y_hat` instead) |
| `modules_total` | optional | total capacity modules (Track 2 writes `total_modules`) |
| `lower_bound` | optional | Track 1 and Track 3 |
| `config` | optional | the config used, for reproducibility |

Files:

```
results/track1_easy_lp.json
results/track2_hard_milp.json         <- Track 3 reads "objective" from this file to report the true gap
results/track3_probabilistic.json
tracks/results_janos.json             <- Tracks 4 and 5 (written with --out), {"args": ..., "results": {method: ...}}
```

Track 2 also stores `price_of_realism_pct` when `track1_easy_lp.json` exists for the same instance; Track 3 stores `gap_to_lb_pct`, `gap_to_milp_pct` (when the MILP result exists), `unique_placements` and a `convergence` list (best objective so far after each trial).

### Notes for developers

- Load data and parameters with `Config.load()` and `load_network()`. Do not parse the files yourself.
- Reuse `PathCache` for Yen's paths.
- `edgeopt.routing.solve_fixed_placement(net, servers, cache, cfg)` solves routing plus modules for a fixed server set (used by Track 3 and by Track 2's self-check).
- If you need a change in `edgeopt/`, tell the team first. Every track from 1 to 3 imports it.

---

## 10. Verification

Results were checked four ways:

- **Unit tests.** All 6 tests in `tests/test_tracks.py` pass: data loader against the expected counts (26 nodes, 84 arcs, 26 origins, 80 Gbps), sampling marginals, weighted sampling, the chain LP <= MILP <= heuristic with the fixed-placement verifier, Track 3 reproducibility with a seed, and a helpful error for an infeasible budget.
- **Independent solver.** Track 2 re-solves its own placement with the separate fixed-placement routine and asserts the objectives agree within 1e-3.
- **Brute force.** Enumerating all 65,780 five-city placements with shortest-path routing gives San Francisco, Dallas, Chicago, New York, Atlanta at 139.9656, matching the LP and MILP to every printed digit. The same check agrees for K = 1, 2 and 3.
- **Bounds.** In every run Z*_LP <= Z*_MILP <= Z_heuristic.

Track 4 and 5 numbers below come from the saved result files `tracks/results_janos.json` and `tracks/results_germany.json`.

---

## 11. Results

At the default budget the easy and hard problems agree on latency; the price of realism shows up in CapEx, and in latency only once the budget is tight.

### 11.1 Default instance (K = 5, B = 150,000)

| | Easy LP (Track 1) | Hard MILP (Track 2) | Heuristic (Track 3) |
|---|---|---|---|
| Objective Z (ms·Gbps) | 139.9656 | 139.9656 | 139.9656 |
| Mean delay per Gbps (ms) | 1.750 | 1.750 | 1.750 |
| Servers | SF, Dallas, Chicago, NY, Atlanta (y = 1) | same | same |
| Modules bought | 0.89 (fractional) | 21 | 21 |
| CapEx | 5,341 | 13,635 | 13,635 |
| Solve time | 0.02 s | 0.16 s | 0.14 s (200 trials) |

- **Price of realism in latency is 0% and the heuristic gap is 0%.** This is structural, not luck: the LP already picks whole servers (every `y` is 0 or 1), so rounding changes nothing, and Track 3 draws only one distinct placement in 200 trials. The same holds for K = 1, 2, 3, 4, 5, 6, 8 and 10, because the cheapest placement and the lowest-delay placement coincide and the budget never forces a trade-off.
- **Price of realism in CapEx is +155%.** The LP spends 341 on capacity (0.89 modules in total), because each link carries well under 64 Gbps. The MILP must buy one whole module on each of 21 links, for 8,635. Total CapEx rises from 5,341 to 13,635; an operator who budgeted from the LP would be short by more than half.

### 11.2 When the budget binds

Below 13,635 the LP stays at 139.97 and is no longer attainable. The exact MILP is feasible down to B = 12,400 in our runs, and its delay rises as the budget shrinks:

| Budget B | LP bound | MILP optimum | Price of realism | Heuristic | Heuristic gap |
|---|---|---|---|---|---|
| 13,650 | 139.97 | 139.97 | 0.0% | 139.97 | 0.0% |
| 13,500 | 139.97 | 143.45 | +2.5% | 143.45 | 0.0% |
| 13,300 | 139.97 | 144.31 | +3.1% | 144.31 | 0.0% |
| 13,100 | 139.97 | 149.27 | +6.6% | 150.26 | 0.7% |
| 12,900 | 139.97 | 150.86 | +7.8% | 156.17 | 3.5% |
| 12,800 | 139.97 | 155.21 | +10.9% | 160.52 | 3.4% |
| 12,600 | 139.97 | 168.52 | +20.4% | none found | n/a |
| 12,400 | 139.97 | 178.52 | +27.5% | none found | n/a |

- The curve is a staircase because modules are whole numbers: delay improves in jumps as the budget crosses the price of one more link upgrade.
- The optimal placement moves. At the top it is San Francisco, Dallas, Chicago, New York, Atlanta. Between 12,800 and 13,100 Los Angeles replaces San Francisco. At 12,600 the set is Los Angeles, Dallas, Chicago, Miami, Washington DC, and at 12,400 it is Seattle, Los Angeles, Dallas, Indianapolis, New York.
- The heuristic samples around the LP's placement, which is good but not affordable when money is tight, so it either pays 3% to 3.5% more delay or finds no feasible solution (below 12,800). Its gap is zero once B >= 13,150.
- Below B = 12,400 the solver found no solution within 200 s, which does not prove infeasibility.

### 11.3 Extensions on Janos-US (K = 5)

| Model | Servers | Delay Z | Capacity and CapEx | Note |
|---|---|---|---|---|
| I, SOCP + refine | same as LP | 139.965 | 32 modules, CapEx 16,716 | exact M/M/1 objective 146.38; max link use 4.6% |
| I, tangent-cut MILP | same as LP | 139.965 | 26 modules, CapEx 15,058 | exact M/M/1 objective 147.15; max link use 5.9% |
| II, SOS2 MILP | same as LP | 139.965 | 56.95 Gbps bought, CapEx 5,637 | concave cost, gamma = 0.8 |
| II, IPOPT, 8 starts | same as LP | 139.965 | 56.95 Gbps bought, CapEx 5,637 | all 8 starts reach the same delay |

- Queuing delay adds about 6.4 to 7.2 ms·Gbps (4.6% to 5.1%) to the objective at alpha = 10, but changes neither placement nor the delay term, because links run at under 6% utilisation.
- The concave model's CapEx is lower than the MILP's mainly because it prices continuous bandwidth rather than whole modules, so the two CapEx figures are not like for like. IPOPT and SOS2 agree on delay to six digits.
- On the 50-city Germany50 network (assumed module sizes) the models disagree on placement: the SOCP picks Stuttgart where the concave models pick Munich.
- Latencies from the custom script differ from Tracks 1 to 3 by about 1e-6 (relative), because the two codebases use slightly different Earth radii in the Haversine distance (6371.0 km and 6371.0088 km).

### 11.4 Trade-offs

- **Latency against cost.** Once the budget covers the cheapest delay-optimal build (13,635), more money buys nothing. Below it, going from 13,635 to 12,400 saves 1,235 of CapEx and costs 38.6 ms·Gbps of delay, about 3 per 100.
- **Easy against hard.** The LP is 8 times faster and gives a sound delay bound, but it understates the budget needed by 155% and cannot say which placements are affordable. The MILP answers both, and takes seconds to minutes when the budget binds (up to 206 s at B = 12,700, against 0.2 s at the default).
- **Exact against heuristic.** The heuristic is optimal when the relaxation is integral, and then costs almost nothing beyond the LP, but it inherits the LP's placement and fails when the budget forces a different one.

---

## 12. Limitations

- Demand units are assumed: `demand_scale` = 0.001 treats the file as Mbps against Gbps capacity. Absolute Z and CapEx scale with it, and the budget range where the budget binds depends on it; only 0.001 was run.
- Server cost (1,000), fibre delay (5 µs per km), alpha = 10, gamma = 0.8 and the 0.95 utilisation cap are our choices, not data.
- Delay is propagation only in Tracks 1 to 3, and a demand's destination is ignored: traffic goes to its nearest server.
- Routing is currently done with 3 paths per origin-server pair in the MILP. The LP routes over all paths, so a few more candidate paths could only lower the MILP's delay.
- Tight-budget MILPs needed up to 206 s; with the default 20 s limit several were unproven. Below B = 12,400 no solution was found in 200 s, which is not a proof of infeasibility.
- One main instance. Germany50 appears only through the Track 4 and 5 result files, with assumed module sizes.
- Link becoming a bottleneck is not currently dealt with in the MILP.

---

## 13. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `ModuleNotFoundError: edgeopt` / `tracks` | Run from the repo root with `python -m tracks.<name>`, and check both folders have `__init__.py`. |
| `LP relaxation failed ... infeasible` | The budget cannot pay for the capacity the traffic needs. Raise `budget`, lower `module_cost`, or check units. |
| `No feasible placement found` | Raise `--trials` or `--budget`, or check `module_cost`. At tight budgets, use the Track 2 MILP instead (section 11.2). |
| `MILP failed to find a feasible solution` | The budget is too tight, or `milp_time_limit` is too short. Raise it to 300 for budgets below 13,635. |
| `No 'nodes' section found` | Your JSON key names differ. Add them to `field_map` or extend the aliases in `edgeopt/network.py`. |
| `Link references unknown node` | Node ids in links or demands do not match the node list (check spelling and case). |
| Janos-US shows 42 links, not 84 | Set `links_directed` to `no` so each link is mirrored (normally automatic from the file's `directed` flag). |
| `infeasible` / budget too small | The error message prints the minimum CapEx. Raise the budget, or use `budget_factor` (e.g. 1.10), which sets B from that minimum automatically. |
| `ImportError: cvxpy` / `casadi` | Tracks 4 and 5 need them: `pip install -r requirements.txt`. |
| Results differ between runs | Fix `--seed`. Tracks 1 and 2 are deterministic; only Track 3 sampling (and IPOPT starts, via `--seed`) is random. |

---

## References

1. S. Orlowski, R. Wessäly, M. Pióro, A. Tomaszewski. SNDlib 1.0: Survivable Network Design Library. *Networks* 55(3), 2010.
2. Q. Huangfu, J. A. J. Hall. Parallelizing the dual revised simplex method (HiGHS). *Mathematical Programming Computation* 10, 2018.
3. J. Y. Yen. Finding the k shortest loopless paths in a network. *Management Science* 17(11), 1971.
