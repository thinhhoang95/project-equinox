# Data Curation & Training Data Flow

How raw flight data becomes training input. See [FRAMEWORK.md](FRAMEWORK.md) for the overall codebase map.
Based on `training/prep_all.py`, `training/prep/*`, `training/tres_batch.py` and the `data/cases/LGAV_LFPG` layout.

## 1. Raw inputs

| Input | Location | Notes |
|---|---|---|
| Flight tracks | `matched_filtered_data/*.csv` (sibling repo `project-akrav`) | One row per flight: `real_waypoints`, `pass_times`, `speeds`, `alts`, `full_*` versions, origin, destination, takeoff, landing, `flight_time_s` |
| Waypoint network | `ats_fra_nodes_only.gml` (`project-akrav/data/graphs`) | Nodes with `lat`/`lon` |
| Airspace charges | `data/ufir/fir_charges.csv` | Columns: designator, name, national_rate, global_rate (per FIR) |
| Wind | `data/era5` | ERA5 reanalysis |

## 2. Curation (per city-pair case)

Step functions live in `training/prep_all.py`. The case is set by the hard-coded `source_id` / `destination_id`; steps are run manually. Output goes to `data/cases/<ORIG>_<DEST>/`.

1. **Filter routes**: `prep/prep_routes.py::filter_routes_by_origin_dest` keeps flights matching origin/destination → `all_routes.csv`.
2. **Build route graph**: `prep/prep_graph.py::process_and_save_graph` → `graphs/routes.gml`.
   - adds edges from consecutive waypoints of historical routes (`add_edges_from_historical_data`)
   - removes nodes with excess detour (`filter_graph_by_detour`, `minimum_detour_allowed=0.075`)
   - makes the graph acyclic by bearing/degree (`graph_scripts/cycle_prune.py`, `max_allowed_deviation_angle=60`). TRES requires a DAG.
   - optionally removes edges through sectors (`sectors_to_avoid`, `prep/remove_edges_for_sectors.py`): the hook for avoidance experiments
   - prunes dead ends / nodes that cannot reach the goal (`graph_scripts/prunedeadends.py`); options for collinear removal and connectivity improvement (`improve_connectivity_option`, disable for long routes)
3. **Edge features** (`feateng/`):
   - `graphs/routes_charges.npy`: airspace charge per edge (`airspace_charges.py`)
   - `graphs/routes_distances.npy`: haversine distance matrix (`distance.py`)
4. **Sculpt routes onto the graph**: `prep/resculpt_viterbi.py::viterbi_match`, an HMM map-matcher (Newson & Krumm): KNN candidate nodes, emission by distance error, transition by shortest-path vs chord length, Viterbi → `all_routes_sculpted.csv` (`flight_id, route, takeoff_time, landing_time, cruise_altitude, origin, destination, flight_time_s`).

## 3. Making it trainable (TRES)

A YAML config (`data/cases/<case>/default.yaml`) sets graph/feature paths, time bins, `gamma`, wind, aircraft.

`training/tres_batch.py` (args: `--routes-csv`, `--case-name`, `--batch-size` default 50, `--config`, `--output-dir`, `--num-workers`):
- reads `all_routes_sculpted.csv`, splits flights into batches, parallelises across CPU workers
- per flight: forward TRES → backward TRES → thinning → wind amortisation
- writes `tres_runs/batch*/` files `FW_<id>_<ts>.pkl`, `BW_<id>_<ts>.pkl`, `CLSR_<id>_<ts>.pkl` (thinned closures), `WIND_<id>_<ts>.pt`
- snaps the real route to that flight's feasible graph (`training/tres_snapping.py::snap_route_to_feasible_graph`) and appends to `tres_runs/all_routes_feasibly_snapped.csv` (the supervision set)

## 4. Training consumption

`training/batch_sgd_pipeline.py` (and the `_parallel_tsb_truellh` variant):
1. `load_flight_tres_results` loads `FW/BW/CLSR/WIND` for each flight
2. `compute_empirical_counts_for_flight` turns the snapped route into empirical edge counts
3. thinning → forward/backward soft value iteration → gradient (expected − empirical usage)
4. average over a batch → Adam update; checkpoints in `batch_sgd_results/`

## 5. Case directory layout (example `data/cases/LGAV_LFPG/`)

```
all_routes.csv, all_routes_sculpted.csv, default.yaml
graphs/                routes.gml, routes_charges.npy, routes_distances.npy
tres_runs/             batch*/{FW,BW,CLSR,WIND}_*, all_routes_feasibly_snapped.csv
batch_sgd_results/     checkpoint_iter_*.pt, final_results.pt   (results_* dirs in some cases)
inference_*/, inference_cache/, eval_temp/, graph_exports/       inference & analysis outputs
```

## 6. Gotchas

- `prep_all.py` and `tres_batch.py` defaults hard-code `/Volumes/CrucialX/...`, `project-akrav` paths and LGAV→LFPG; edit per case.
- Snapping can drop flights that do not fit the feasible state graph, so the training set is smaller than `all_routes.csv`.
- Raw data lives outside this repo (`project-akrav`); keep it to rebuild a case.
- The graph must be a DAG; changing graph options requires regenerating charges, distances, sculpted routes and TRES runs.
