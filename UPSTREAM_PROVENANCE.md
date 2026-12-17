# Upstream Provenance — `E0: Natterer-2025` (`PointNetTransfGAT`)

- **Baseline ID**: `E0` (`Natterer-2025`)
- **Paper Reference**: Natterer, E., Ridder, D., & Bogenberger, K. (2025). *Machine learning surrogates for agent-based transport models: Graph neural networks on dual road graphs for policy evaluation*. Transportation Research Part C: Emerging Technologies, 180, 105360. `DOI: 10.1016/j.trc.2025.105360`
- **Official Upstream Repository (`upstream`)**: https://github.com/enatterer/ml_surrogates_for_agent_based_transport_models.git
- **Submodule Fork Repository (`origin`)**: https://github.com/SeisoNeko/ml_surrogates_for_agent_based_transport_models.git
- **Pinned Upstream Commit SHA**: `51ad125acd6f4c18d0193a2191c60f1b8a489d03` (`51ad125a`)
- **Upstream Commit Date & Message**: `2025-10-31 11:17:21 +0100` — `small changes to gitignore and runmodels`
- **Clone & Version-Control Policy**: Retains its own `.git/` directory descended directly from upstream commit `51ad125acd6f4c18d0193a2191c60f1b8a489d03` so all Task-A modifications and adapter files inside `baseline/ml_surrogates_for_agent_based_transport_models/` are version-controlled independently within this baseline repository rather than flattened into the main repository.

## Preserved Official Architecture & Native Loss

From `scripts/gnn/models/point_net_transf_gat.py` and `scripts/training/run_models.py`:

1. **Two coordinate-conditioned PyG `PointNetConv` layers** (`pnc_local = [256]`, `pnc_global = [512]`):
   - `point_net_conv_1` conditioned on road start coordinates `pos1` (`2`-dim): `local_nn = Linear(in_channels + 2, 256) -> ReLU`, `global_nn = Linear(256, 512) -> Linear(512, 512) -> ReLU` (+ `Dropout(0.3)` when enabled);
   - `point_net_conv_2` conditioned on road end coordinates `pos2` (`2`-dim): `local_nn = Linear(512 + 2, 256) -> ReLU`, `global_nn = Linear(256, 512) -> Linear(512, 128) -> ReLU` (+ `Dropout(0.3)` when enabled).
2. **Expanding PyG `TransformerConv x 2` + converging PyG `GATConv x 1`** (`gat_conv_layer_structure = [128, 256, 512]`):
   - Layer 1: `TransformerConv(128, 64, heads=4)` (concatenated `256`-dim) -> `ReLU` (+ `Dropout(0.3)`);
   - Layer 2: `TransformerConv(256, 128, heads=4)` (concatenated `512`-dim) -> `ReLU` (+ `Dropout(0.3)`);
   - Layer 3: `GATConv(512, 64, heads=1)` -> **`64`-dim** road representation.
3. **Official Initialization & Native Training Objective**:
   - `PointNetConv` MLPs initialized with Kaiming Normal (`mode='fan_out', nonlinearity='relu'`), `GATConv` initialized with Xavier Normal, `dropout = 0.3`;
   - Single-branch **Masked MSE** (`--loss_fct mse --use_weighted_loss False`, masked strictly by `post_mask`), `AdamW(lr=1e-3, weight_decay=1e-4)`.

## Task-A Adaptation Boundary (`task_a_adapter.py`)

- Adds `task_a_adapter.py` implementing `Natterer2025TaskAModel` (`AdaptedNattererSurrogate`), feeding per-road pre-opening `wd/we` summary statistics + `[x_static(G_k)(21), dx_base(21), has_pre_history(1), road_has_sensor(1)]` and endpoint positions `(pos1, pos2)` reconstructed from segment midpoint, unit direction, and length into the native PyG `PointNetTransfGAT` backbone (`64`-dim output), followed by `64`-dim target-day conditioning `(dow_emb + horizon_emb + stage_age_emb + shock_emb)` and minimal `Linear(64, 128) -> ReLU -> Linear(128, 192)` diurnal `(96, 2)` readout with full-closure physical zeroing (`(-norm_mean) / norm_std`).
