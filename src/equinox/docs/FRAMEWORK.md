# Equinox Framework Guide (agent quick-reference)

Read this first. It tells you what the codebase is, where things live, and how they work.
Older, detailed docs are in [`legacy/`](legacy/) (see "Deeper docs" at the bottom). They may be stale; the code wins.

## 1. What this is

Equinox learns **how airlines/ATC choose routes** and then **samples realistic 4D routes** for new flights.
It is a **soft dynamic programming (soft value iteration)** framework for **Maximum-Entropy Inverse Learning** on a directed airway graph:

- Route distribution is Boltzmann: `p(route) ∝ exp(-C(route)/γ)`, `C = Σ edge costs`. `γ` (config `gamma`) is the temperature.
- Routes are never enumerated. Soft Bellman recursions compute cost-to-come `V_f` and cost-to-go `V_b` on a **feasible state-transition graph**. Together they give **edge marginals** (expected usage).
- Training gradient = expected edge usage (model) − empirical edge usage (real flights).
- The state is time/altitude-aware: `(waypoint, wall-clock bin, elapsed/remaining-climb bin, flight phase)`. Wind (ERA5) and aircraft performance (climb/cruise/descent) define which transitions are feasible and what they cost.
- Cost model = linear feature cost with a learned **preference matrix** per edge, made identifiable by a **gauge fix** (remove potential-shaping / cycle-space ambiguity).

Pipeline: **prep graph/routes → TRES (feasible transitions) → batch SGD training → checkpoint → inference/sampling → post-train analysis/evals**.

## 2. Repo layout

```
src/equinox/
  config.py            RunConfiguration (dataclass) + initialize_all_components(): central wiring
                       (graph, wind, performance model, cost model). Config from YAML (see /default.yaml).
  equinox.py           package-level entry helpers
  cost/                cost models (see §4)
  dp/                  dynamic programming
    backward_dp_*.py, forward_dp_vec*.py   vectorised hard/soft DP (older)
    pretoc/            early soft Bellman variants
    trespass/          **current core**: TRES + SVI (see §3)
      tres_forward.py / tres_backward.py   feasible-state reachability
      thinning.py                          prune to states on feasible start→goal paths ("closures")
      forward_svi_log.py / backward_svi_log.py / backward_svi_log_cost.py   log-domain soft value iteration
      transition_utils.py, sparse_io_utils.py, continuity.py
      amorwin/         variants with a windowed formulation + gradient (backward_gradient.py)
  route/               value_iteration(_torch).py, state propagation (forward/backward_state), fms.py, get_wind.py
  wind/                wind models (wind_model.py, batch_*, wind_free.py = no-wind baseline)
  vnav/                aircraft vertical performance (vnav_performance.py, vnav_profiles_rev1.py)
  feateng/             edge features: distance.py, airspace_charges.py, laplace.py
  preferences/         disentanglement.py: feature matrix, cycle-space projection, gauge fixing (PreferenceProjector)
  training/            training stack (see §5)
  sampling/            inference: pipeline.py (public API), sample_route.py, shortest_path.py, trespass/ samplers
  posttrain/           checkpoint loading/plots/notebooks (checkpoint_helpers.py, preference_remap.py, notebooks)
  evals/               Fréchet-distance eval, wind-optimal baseline, route utils
  conductor/predict.py high-level prediction wrapper
  helpers/             haversine, datetime, plotters
  docs/                this guide + legacy/
tests/                 pytest: sampling pipeline, thinning, disentanglement features, wind NaN, wind-optimal baseline
scripts/               one-off diagnostics (gauge invariance litmus, graph export, case cleanup)
ronbun_experiments/    paper experiment runners/configs
notebooks/, guide/     exploration notebooks; older guides (how_to.md, architecture_description.md)
data/                  graphs, ERA5, per-case dirs (data/cases/<ORIG_DEST>/...) – not source code
default.yaml           example run config
README.md / AGENT.md   long system doc ("Conductor") / agent notes (Python interpreter path)
```

Files ending `.notpy` / `*_backup.*` are disabled/old code; ignore them.

## 3. Core algorithm (where & how)

1. **TRES forward** (`dp/trespass/tres_forward.py`): from takeoff, walk the DAG in topological generations, propagate altitude/ETA/phase with wind + performance (`get_next_state_fw`); record reachable climb states and CLIMB→CLIMB/CRUISE transitions.
2. **TRES backward** (`tres_backward.py`): from the goal, walk backward through cruise/descent (`get_next_state_bw`) and use forward climb transitions to allow cruise→climb coupling. State is 4D `(node, wall-clock bin, remaining-climb bin, phase)`.
3. **Thinning** (`thinning.py`): keep only states lying on feasible full routes → "closures" (`CLSR_*.pkl`).
4. **Wind amortisation**: per-transition tailwind computed once (`WIND_*.pt`) so training does not re-query wind.
5. **Soft value iteration** (`forward_svi_log.py`, `backward_svi_log*.py`): log-sum-exp Bellman recursions with temperature `gamma` over closures, using cost model edge costs.
6. **Gradient** (`amorwin/backward_gradient.py` and `training/*pipeline*`): marginals from `V_f + cost + V_b`; compare with empirical counts from snapped real routes.
7. **Sampling** (`sampling/trespass/sampler*.py`): draw routes from the soft policy derived from `V_b` (or argmin policy).

## 4. Cost models (`cost/`)

- **`cost_linear_disentangled.py` (`CostLinearDisentangled`, config `cost_model_version: lin_disent`) – current/default.**
  `edge cost = common_weights · features(edge) + preference_matrix_p[u, v]`; common weights are `bias`, `ac_dist`, `time`; `_apply_cycle_gauge` enforces the gauge (cycle-space projection). L2 reg on preferences via `alpha_pref_reg`.
- `cost_rev1..rev4*.py`, `cost_model_1.py`: earlier piecewise-linear (`plf.py`, `plf_mono.py`) revisions; kept for backward compatibility. Selected by `get_cost_model_class()` in `config.py`.
- `get_route_cost/`, `sampling/get_route_cost.py`: evaluate cost of a given route.

## 5. Training (`training/`)

Per city-pair "case" directory `data/cases/<ORIG>_<DEST>/`:

1. **Prep** (`training/prep/`, `prep_all.py` – hard-coded paths, local script): build base graph (`prep_graph.py`), process routes (`prep_routes.py`), optional sector removal (`remove_edges_for_sectors.py`), Viterbi snapping (`resculpt_viterbi.py`, `tres_snapping.py`).
2. **TRES batch** (`training/tres_batch.py`): per flight writes into `case/tres_runs/batch*/`: `FW_`, `BW_`, `CLSR_` (pkl), `WIND_` (pt); and `tres_runs/all_routes_feasibly_snapped.csv` (supervision).
3. **Batch SGD** (`training/batch_sgd_pipeline.py`; parallel/true-likelihood variant `batch_sgd_pipeline_parallel_tsb_truellh.py`): load per-flight artifacts → thin → forward/backward SVI (multiprocessing) → gradients → average over batch → Adam update; checkpoints to `case/batch_sgd_results/checkpoint_iter_*.pt`, `final_results.pt`.
   Example: `python -m equinox.training.batch_sgd_pipeline --case-dir data/cases/LEMD_EGLL --batch-size 5 --learning-rate 1e-6`
4. `train.py`, `thin_batch*.py`: older/aux training and thinning drivers.

## 6. Inference & post-train

- **Inference API** (`sampling/pipeline.py`): `compute_4d_path_for_dataset(case_dir, checkpoint_path, flight_id, takeoff_timestamp, n_samples, policy="sample", ...)` and `compute_4d_path_for_flight(...)` for a free-form intent. Loads checkpoint (defaults to newest `checkpoint_iter_*.pt`), runs TRES + backward SVI, samples routes, can write 4D waypoint/segment CSVs. Supports scenarios: `GraphScenario` (e.g. remove sectors, auto-repair connectivity) and `PreferenceScenario` (modify preferences). Returns `Compute4DPathResult` with `SampledPath`s.
- **Post-train** (`posttrain/`): `load_cost_model_parameters(ckpt)` → `{"common": ..., "preference_matrix": ...}`; map preferences to graph edges, plot on maps, cost breakdowns; interpretation notebooks (`checkpoint_interpret_*.ipynb`, incl. sector-avoidance).
- **Evals** (`evals/`): Fréchet distance of sampled vs real routes, wind-optimal baseline.

## 7. Key config fields (`default.yaml` / `RunConfiguration`)

`graph_file_path` (GML), `origin_node`/`goal_node`, `delta_t_seconds` (wall-clock bin), `etto_delta_t_seconds` (elapsed bin), `max_flight_duration_hours`, `max_elapsed_time_since_takeoff_hours`, `aircraft_model`, `cruise_altitude_ft`, `cruise_speed_kts`, `wind_data_dir` (ERA5), `disable_config_wind_model`, `cost_model_version`, `gamma`, `alpha_pref_reg`, `device_preference` (cuda/cpu).

## 8. Conventions & gotchas

- Interpreter: see `AGENT.md` (conda env `sdrizzle`); the path there is machine-specific.
- Graph must be a **DAG** for topological-generation batching in TRES.
- Time is discretised; `delta_t_seconds` affects feasibility and memory.
- Config paths in `default.yaml` and `prep_all.py` are hard-coded for specific machines; adjust before running.
- `._*` files are macOS metadata, ignore.
- Branches: `main` is the integrated line; `airspace_avoidance_pipeline` holds the latest sector-avoidance work.

## 9. Deeper docs (`legacy/`)

| File | Content |
|---|---|
| `legacy/MATH.md` | Math: gauge fixing, cycle-space projection, potential-shaping invariance |
| `legacy/TRAINING.md` | Detailed TRES → SVI → gradient training walkthrough, artifact formats |
| `legacy/INFERENCE.md` | Inference API usage examples |
| `legacy/POSTTRAIN.md` | Checkpoint helpers and preference map plotting |
| `legacy/plans/` | Historical design plans/walkthroughs (refactor, gauge fix, TV-grad, eval) |
