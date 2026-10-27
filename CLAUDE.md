# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Summary

Hapi: a Swin Transformer V2 model for gridded hydrological forecasting. The current codebase supports metadata-first variable configs, prognostic / forcing / static role splits, role-aware patch embedding, and checkpoint remapping under variable schema evolution.

## Common Commands

### Training
```bash
# Single GPU
python train.py --yaml_config config/conus_5km_24hr_12var_small.yaml

# Multi-GPU (single node, 8 GPUs)
torchrun --nproc_per_node=8 train.py --yaml_config config/conus_5km_24hr_12var_large.yaml

# PBS cluster submission (unified script, pass VARIANT)
qsub -v VARIANT=small scripts/run_lcrc.sh
qsub -v VARIANT=small_multistepfinetune scripts/run_lcrc.sh
qsub -l select=1:ngpus=8 -v VARIANT=large scripts/run_lcrc.sh

# Memory profiling
python train.py --yaml_config config/conus_5km_24hr_12var_small.yaml --mem_prof

# GPU time profiling (per-epoch CUDA event timing)
python train.py --yaml_config config/conus_5km_24hr_12var_small.yaml --gpu_prof
```

### Hyperparameter Sweep
```bash
python train_sweep.py --create_sweep                    # create wandb sweep
python train_sweep.py --sweep_id XXXX --gpu 0            # run single agent
qsub scripts/run_lcrc_sweep.sh                          # one agent per GPU on PBS
SWEEP_ID=abc123 qsub scripts/run_lcrc_sweep.sh          # resume an existing sweep
```

### Inference
```python
from config_utils import load_yaml_config, normalize_variable_config, validate_variable_config
from inference import inference
config = load_yaml_config('config/conus_5km_24hr_12var_small.yaml')
config = validate_variable_config(normalize_variable_config(config))
infer = inference(config, None)  # uses splits.test_range from the config
infer.evaluate()  # writes evaluation_metrics.csv + daily_prognostics.nc to outdir
```

`evaluate()` is the only inference entry point. It writes every prognostic as
`{var}_pred` / `{var}_target` at every rollout lead, in **physical units**,
alongside the persistence and GloFAS discharge baselines. Where the GloFAS
return-level files are missing it skips flood-detection metrics and still
writes continuous metrics and fields. The former `predict()` was removed: it
wrote the same fields in *normalized* space (discharge as `log1p`, max ~11.3
rather than ~82,158 m³/s) with no attribute recording the transform, so any
metric derived from its NetCDF was silently incomparable with the tables.

### Tests

```bash
python -m unittest discover -s tests -t .
```

Plain `unittest`, no GPU and no data: every fixture is built in a tmpdir, so
the suite is runnable anywhere and finishes in about a second.

## Architecture Overview

### Data Flow
```
Input numpy files (per-variable, T x H x W)
  -> dataloader.py: GriddedDataset with per-variable normalization (std/minmax/log1p/na)
  -> train.py: trainer class orchestrates training loop
  -> models/swin_transformer_v2.py or swin_transformer_rope.py: U-Net encoder-decoder
  -> loss.py: per-variable loss with optional learned uncertainty weighting
  -> Output: (B, 1, num_prognostic, H, W)
```

### Model (U-Net Swin Transformer)
- **Encoder**: PatchEmbed -> N stages of BasicLayer with PatchMerging (2x downsample)
- **Decoder**: N-1 stages of BasicLayer_up with PatchUnmerge (2x upsample) + skip connections
- **Two variants**: `swinv2` (absolute position encoding) and `swinrope` (2D rotary position embeddings)
- `num_heads` per stage is auto-computed as `len(in_variables) * 2^stage`
- `depths` config string (e.g., `'2 2 4'`) determines number of stages and blocks per stage

### Variable Layout
Prefer the metadata-first `variables:` schema in configs. During normalization, variables are reordered as `prognostic -> forcing -> static`, and the code derives `in_variables`, `num_prognostic`, `num_forcing`, `num_static`, `out_variables`, and `custom_norm`.

- `prognostic`: predicted by the model and fed back autoregressively
- `forcing`: dynamic inputs only; ground truth is injected each rollout step
- `static`: static context inputs only

Only prognostic targets should define `init_log_var` and `prior_weight`.

Two common schema families exist in this repo:
- older baseline style: `10 prognostic + 2 static`
- FM-style role-aware configs: `4 prognostic + 6 forcing + 2 static`

### Patch Embedding Modes
- Baseline: monolithic `PatchEmbed`
- Challenger: `RoleAwarePatchEmbed` enabled by `parameters.role_aware_patch_embed: true`

Role-aware patch embedding keeps prognostic / forcing / static branches separate until after role-specific patch projection, then fuses them before the backbone. It works for both `swinv2` and `swinrope`.

### Training Loop (train.py)
- Multi-step autoregressive rollout backpropagates through every step, so memory grows with rollout length. The pushforward trick — `detach()` on intermediates, which would make it constant — is present but commented out in `train.py`
- Loss computed on the final rollout step only; zero thresholding applied at intermediate steps before feed-back (matches inference), not at the last step (preserves full gradient signal)
- Console output is **one rule-delimited block per epoch**: `━━ Epoch N / M ━━…`,
  the train batch lines, the `train` / `valid` summaries, `select`, `ckpt`, then
  one table. `epoch_block_width` sizes the rule from the same `_epoch_columns`
  layout the table renders from
- The `metrics.csv` and checkpoint writes sit in one `try` with the table print
  in the `finally`: both land in the same directory and fail together, and the
  epoch's numbers reach the log before the error propagates. The table stays
  downstream of the save so a formatter bug cannot cost a checkpoint
- `train_one_epoch` and `validate_one_epoch` hand their table halves over on
  `self._train_by_k` / `self._val_table`, not through `logs`, which flows into
  wandb, the checkpoint and `metrics.csv` and must stay scalar
- Table left half: per-variable train loss bucketed by rollout length `k`,
  accumulated on GPU over every batch and all-reduced
- Table right half: `per_var`, `prior`, `1/σ²`, `in_loss`, `share`, then physical
  RMSE per lead. `in_loss` is the criterion's own `parts["data"]`; `per_var`
  alone inverts the ranking, since a large precision or prior outranks a raw
  error several times larger. `prior` is dropped for a built-in `nn.*` loss,
  whose criterion branch ignores `prior_weights` (`loss.CUSTOM_LOSSES`)
- Which optional columns exist is decided once, in `trainer._cols`, and handed to
  both `epoch_block_width` and `format_epoch_table`. The column *count* is still
  derived twice — the rule from `config["steps"]`, the table from
  `len(train_by_k)` / `len(val_rmse_phy)` — and they agree on the only path that
  prints, which is after validation ran
- Column widths are derived from the cell format, `len(fmt % 0.0)` in `_col`, and
  the rule is `_row` rendered with `─`. That binds only formats of fixed printed
  width, so an unbounded column must be `%e`: `1/σ²` is `exp(-log σ²)` with
  nothing flooring `log_vars`, and `"%8.1f" % 1e6` is nine characters in an
  eight-wide column, shifting every column to its right. `prior` and `in_loss`
  are bounded well below their widths in practice and stay `%f`
- The footer reconciles `val_loss` against the same `parts`, one addend per term.
  `other` is the part of the loss that is not per-variable (a scalar perceptual
  term), not a discrepancy
- Batch lines show the loss against **its own k-cohort mean from the previous
  epoch**: a bare batch loss is mostly a readout of which `k` was drawn — cohort
  means sit 0.5–0.8 apart (k=1 −7.24, k=2 −6.48, k=3 −5.95) against a ~0.4 spread
  within a cohort. The reference is GPU-accumulated, so no per-batch `.item()`
  sync is added, and it rides in the checkpoint as `k_loss_ref` so a chain
  segment does not open with a bare `(k=N)`. Restore is gated on its length
  matching `steps`, which can only differ on a `hot_start` resume — a `fine_tune`
  warm start loads `modelonly=True` and never reads it
- Validation prints no per-batch line: it is ~1.2 s against training's ~178 s,
  and the failure it could show — one date blowing up — is already
  `val_discharge_rmse_worst`. A hang inside validation is still located by the
  block: the `train` summary lands and the `valid` summary does not
- No per-lead **validation** loss: only the mean over leads is the objective, and
  per-lead information is already there as physical RMSE
- Validation reports per-step physical RMSE; `val_discharge_rmse` pools MSE across steps, and `val_discharge_rmse_step1..N` are logged separately when `steps>1`
- **`val_loss` averages the per-step losses**, matching the training objective in expectation: training takes the loss at the final step of a `k`-step rollout with `k ~ U{1, steps}`, so `E_k[L_k] = mean_k L_k`. It is the default selection metric, and steadier epoch to epoch than `val_discharge_rmse`
- Loss accumulated on GPU via `loss.detach()` (no per-step `loss.item()` sync barrier), single `.item()` at epoch end
- Epoch timer shows wall-clock time (includes data loading); `--gpu_prof` adds CUDA event-based GPU compute time
- Two optimizer param groups: model params (with LR schedule) and uncertainty log-vars (fixed LR). When `fine_tune: true`, uncertainty log-vars are frozen (`requires_grad=False`) so the model is forced to reduce multi-step rollout error rather than re-weighting losses to absorb it
- **`loss_params.grad` is all-reduced by hand (`AVG`) before `optimizer.step()`.**
  DDP's reducer covers only parameters the wrapped **model** owns; the
  log-variances live on the trainer and reach the optimizer as their own param
  group, so their gradient arrives unreduced. Registering them on the model
  would let the existing buckets carry it, but would also move them into
  `model_state` and past the remapping that handles `loss_params` by prognostic
  name. Unreduced they diffuse rather than drift — same init, same objective on
  every rank — but carry W-fold gradient noise, and the `1/σ²` column and the
  checkpoint would then hold rank 0's copy alone next to a `reg` addend that is
  everyone's mean. Gated on `self._reduce_loss_grad`, computed once from config:
  a collective gated on tensor state (`grad is not None`) is a hang
- Learning rates scaled by `sqrt(batch_size * world_size)` (square-root scaling for AdamW)
- **`checkpointing.py`** owns the on-disk layout: naming, symlinks, retention,
  legacy adoption, and the `metrics.csv` journal. Plain module functions taking
  a directory, so it is testable without building a trainer. Loading a
  checkpoint *into* a model stays in `trainer.restore_checkpoint`, which is
  entangled with schema remapping and optimizer state
- One real file per retained epoch, `ckpt_<epoch>.pth.tar`; `checkpoint.pth.tar`
  (latest) and `model_best.pth.tar` (best, pinned against rotation) are symlinks
  onto them, so every consumer still opens the two familiar names. Retention is
  the `save_last` (default 2) newest plus the pinned best; `resume_from` selects
  `latest` / `best` / an explicit epoch. Files are written `.tmp` then renamed so
  **visible implies complete** — a truncated file would otherwise be picked by
  resume and counted toward `save_last`. Legacy runs with two regular files are
  adopted into the scheme on the first save
- `checkpointing.save_checkpoint` returns `{target, best, kept}` — what the
  directory holds after the write and the prune — so the `ckpt` console line
  reports the layout without re-reading the directory and getting a different
  answer
- Selection uses `select_metric` (default `val_loss`, lower is better; it runs
  negative). A checkpoint records which metric its bar refers to, and a restore
  under a different `select_metric` resets the bar to `inf` rather than
  inheriting a number from another scale
- `best_val_metric` in a checkpoint is the **running best**, `val_metric` is what
  that epoch scored. Both files are resumable so both need the bar; storing the
  current score under `best_val_metric` reset the bar on every restart. Legacy
  checkpoints, which lack `val_metric`, recover the bar from the pinned best
- `metrics.csv` in `outdir` is an append-only journal, one row per epoch, `job`
  column separating chain segments. It carries one column per lead
  (`val_discharge_rmse_step1..N`) plus the pooled figure, so a selection rule can
  be recomputed after the fact; each checkpoint stores the same set under
  `val_metrics`. The pooled figure weights leads by squared error, so selecting
  on it is close to selecting on the longest lead alone. Resuming from the best
  checkpoint replays epochs, so take the last row per epoch
- `metrics.csv` columns are positional against the **header on disk**, not the
  row's own key order; `_widen_header` rewrites the file when a run adds a column
- **wandb runs on rank 0 only** — every logged metric is all-reduced, so
  per-rank runs would carry identical series. `train_loss` is all-reduced at the
  end of `train_one_epoch` for the same reason
- Validation metrics are all-reduced inside `validate_one_epoch`, before the
  print and before `wandb.log`; they used to be reduced after both, so console
  and wandb showed rank 0's shard while selection used the average. **MSE
  crosses the wire and the root is taken once** — averaging per-rank RMSEs is
  biased low by Jensen. Equal weighting across ranks is right because
  `DistributedSampler` pads every rank to the same shard size. Naming follows the
  scope: `_local` is this rank's shard, `_full` the whole val set
- That padding **duplicates samples**: 365 val days over 40 ranks become 10 each
  = 400, so 35 days are counted twice. Selection is unaffected — val does not
  shuffle, so the reweighting is identical every epoch — but absolute values do
  not compare across world sizes
- `val_discharge_rmse_worst` is the largest single-batch discharge RMSE in the
  val set, `MAX`-reduced. It catches a lone date blowing up, which the pooled
  figure barely registers. Diagnostic only, never selected on
- `torch_compile` (on by default) compiles in `get_model()`, so `inference` compiles too. Any launcher must export `HAPI_OPTIMIZE_DDP=0` at **any node count** — DDPOptimizer's graph split crashes inductor's partitioner within a single node too, not just across nodes. Requires torch 2.10 — 2.13 fails with `query: last dimension must be contiguous`
- **`broadcast_buffers=False` on the DDP wrap is what lets `steps > 1` compile.** DDP's default re-broadcasts every buffer in place on *every* forward, so a `k`-step rollout bumps a buffer's version counter `k` times while the compiled graph holds it saved, and AOTAutograd rejects the backward with `[192] is at version 4; expected version 3` (`[192]` is `attn.k_bias`). Eager never saves `k_bias` and single-step bumps once, so only compiled multi-step breaks (bisected in job 54068; `static_graph` and `optimize_ddp` move nothing). Safe because nothing here needs syncing — no BatchNorm, every buffer a rank-identical constant — and `get_model` raises if a BatchNorm ever appears

### Data Loading (dataloader.py)
- Two builders, separate concerns: `get_train_val_dataloaders(...)` returns `(train_dl, val_dl)`; `get_test_dataloader(...)` returns a single loader. Train/val/test ranges come from `splits:` in the YAML — see config_utils.parse_splits.
- DataLoaders default to `num_workers=2, prefetch_factor=1, persistent_workers=True`; both are configurable via the builder parameters
- Inference fail-fast: `get_test_dataloader` requires `stats_path` to exist with a matching `variables` list; mismatch raises rather than silently recomputing on the test slice. Pass `stats_path=None` to opt into recompute (debug-only)
- Main bottleneck is per-channel normalization in `_custom_normalize()` — runs in worker processes
- **`format_variable_summary(config, ds, bounds, stats_path)`** renders the
  startup table — role, norm, center, scale, nonzeromin, physical bounds, one
  row per input variable — and `train.py` and `inference.py` both print it. It
  is the only record of which normalization a set of predictions used, so both
  sides must show the same table; `stats_path` names the `.npz` the constants
  came from. Role and name come from `config["variables"]` (canonical order, so
  index `i` is `in_variables[i]`), the transform from `ds.custom_norm`, which is
  what actually normalized the data — empty there means std for every channel,
  not `na`. `short_var_name` / `VAR_NAME_W` live here too, shared with train.py's
  epoch table

### Normalization (dataloader.py)
Per-variable transform specified by `custom_norm` list in config:
- `std`: `(x - mean) / std`
- `minmax`: `(x - min) / (max - min)`
- `log1p`: `log(1 + x)`
- `na`: no transform

Statistics cached to `{inputdir}/normalization_stats.npz`.

Mask and normalization-stat caches are keyed by variable names only. If variables are added, removed, or reordered, caches are recomputed. This is intentionally coarse-grained but correct for the current per-variable cache semantics.

**Current normalization choices.** `normalization_stats.npz` is the source of
truth for moments and extrema; this table records the choice per variable, and
a reason only where it is not obvious.

| # | Variable | Norm | Note |
|---|----------|------|------|
| 0 | river_discharge | log1p | |
| 1 | runoff_water_equivalent | log1p | |
| 2 | snow_depth_water_equivalent | log1p | |
| 3 | soil_wetness_index | na | Dimensionless and bounded [0,1] by construction, and clamped to it at preprocessing |
| 4 | runoff | log1p | |
| 5 | total_precipitation | log1p | |
| 6 | total_evaporation | std | Negative-valued, so log1p is undefined |
| 7 | volumetric_soil_water | minmax | Bounded fraction |
| 8 | solar_radiation | std | |
| 9 | 2m_temperature | std | |
| 10 | dem | std | Preprocessing clamps the -999999 fill to 0; real negatives (to -84 m) are kept |
| 11 | uparea | log1p | |

### Loss (loss.py)
`build_loss()` returns `(criterion, log_vars)`. Criterion signature:
`(output, target) -> (parts, per_var_detached)`.

**The criterion returns its addends; the caller sums them** (`loss.loss_total`).
`parts` maps a term name to its per-variable `(C,)` contribution — `data`
always, `reg` when `uncertainty_loss` — each already carrying every factor the
criterion applied: prior weight, precision, the `wmse` `0.5`, and, on the
branches that end in a mean over variables, that mean's `1/C`. So
`loss_total(parts) == sum(p.sum() for p in parts.values())` is the loss.

The `1/C` is **not** uniform across branches: `wmae` / `wmse` without
`uncertainty_loss` ends in a weighted *sum*, so its `data` is `weights *
per_var` unscaled. Preserved from before the refactor, but it means `in_loss`
and `share` are comparable only across runs sharing a loss form.

Callers add their own entries before summing: `train_one_epoch` inserts
`perceptual` and `bsp`, both scalar terms; `validate_one_epoch` averages the
criterion's parts over leads, then adds `perceptual`. `per_var` stays the raw
unweighted error, for the `per_var` column and the k-bucketed train
accumulator.
- `prior_weights`: static per-variable importance weights
- `uncertainty_loss`: learnable log-variance per variable (Gaussian for MSE, Laplacian for MAE)
- Prior weights scale the entire per-variable term (data + regularizer), preserving the learned variance equilibrium

`build_bsp_loss()` returns an optional Binned Spectral Power loss module (arXiv:2502.00472) that is added to the primary loss at the final rollout step during fine-tuning. Gated on `fine_tune: true` and `bsp_loss_weight > 0`. Config keys (top-level):
- `bsp_loss_weight`: μ, coefficient applied to BSP term (0 disables)
- `bsp_n_bins`: number of linear isotropic-|k| bins (default 32)
- `bsp_lambda_mode`: `ones` or `k2` for high-frequency emphasis (default `ones`)
- `bsp_eps`: numerical stabilizer in the energy ratio (default 1e-3; was 1e-8, raised to floor near-empty target bins where the ratio explodes)
- `bsp_form`: `ratio` (paper Eq.7, default) or `log` (symmetric `(log(Eu+eps)-log(Ev+eps))²`). The ratio form is asymmetric and explodes when Eu >> Ev; the log form is bounded both ways and much friendlier when warm-starting from a multistep finetune
- `bsp_warmup_epochs`: linearly ramp `bsp_loss_weight` from 0 to its target over the first N epochs (default 0 = no warmup). Mitigates the first-batch shock where bsp_raw can be 10⁴× the data term before the model's output spectrum matches the target

The CONUS prognostic mask is applied in physical space before the 2D FFT, and BSP is averaged over channels weighted by `prior_weights` so it composes with the existing per-variable loss. Only the gradient-bearing final step contributes — intermediate detached steps are skipped (no extra forward cost).

### Distributed (distributed.py)
- Auto-detects SLURM, torchrun, or JSM environment variables
- Falls back to single-GPU only when no launcher env vars are present. Under SLURM / torchrun / JSM a failed `init_process_group` raises instead of degrading — silently falling back would give every rank an independent full-dataset run writing the same `outdir`
- `ismain()` guards logging/checkpointing; `islocalmain()` guards per-node file operations
- `barrier()` and `all_reduce_scalar()` short-circuit when `dist.is_initialized()` is false (single-GPU path); otherwise errors from the collective propagate — a c10d timeout will surface, not be swallowed
- `init_process_group` uses a 60-min timeout instead of the NCCL default 10 min, to cover the startup copy from `inputdir` to `mmapdir` (both are per-machine config values). Only local-main copies while every other rank blocks in the following all_reduce, so the timeout must exceed the slowest copy — worst case observed on Polaris is 1814 s
- `init_process_group` passes `device_id` so the process group has a `bound_device_id`. Without it `dist.barrier()` may place every rank on a node onto device 0. Note `barrier(device)` at `input_data.py` passes a `torch.device` where torch requires a *list*, so that argument is silently ignored — the binding is what actually makes it correct

## Config Structure (YAML)

Preferred schema:

```yaml
variables:
  - name: river_discharge_in_the_last_24_hours
    role: prognostic
    norm: log1p
    target: true
    init_log_var: -4.66
    prior_weight: 5.0
  - name: runoff
    role: forcing
    norm: log1p
  - name: dem
    role: static
    norm: std
```

Derived fields: `in_variables`, `num_prognostic`, `num_forcing`, `num_static`, `custom_norm`, `out_variables`, `init_log_vars`, `prior_weights`.

Splits (required, calendar-based, both endpoints inclusive — WeatherBench convention):

```yaml
splits:
  train_range: ['2005-01-01', '2022-12-31']
  val_range:   ['2023-01-01', '2023-12-31']
  test_range:  ['2024-01-01', '2024-12-31']
```

Train/val must be disjoint and ordered (train < val < test on the calendar) — `config_utils.parse_splits` enforces this. Training loads `train_range ∪ val_range`; inference loads only `test_range`.

Operational fields: `loss`, `uncertainty_loss`, `steps` (rollout length), `history_size`, `mmapdir` (local scratch for mmap copies), `hot_start` / `fine_tune`, `amp`, `save_last` (retained checkpoints, default 2), `resume_from` (`latest` / `best` / epoch number), `select_metric` (key from `val_logs` that picks the best checkpoint, default `val_loss`).

Model params nested under `parameters`: `model`, `patch_size`, `embed_dim`, `window_size`, `depths`, `gated_attn`, `use_fused_attn`, `use_checkpoint` (gradient checkpointing), LR schedule fields.

### Checkpoint Remapping
- Baseline patch embed: supports variable add / remove / reorder by name.
- Role-aware patch embed: supports add / remove / reorder / role reclassification across prognostic / forcing / static.
- Output head and learned loss params are remapped by prognostic variable name.
- If a variable becomes prognostic but was not prognostic in the old checkpoint, its output head is initialized from the old prognostic average.
- The above is the **migration** path (`fine_tune` / `hot_start` with
  `pretraindir`, loaded `modelonly`). A **resume** cannot remap — it reuses the
  saved optimizer state and copies `loss_params` by position — so it compares the
  checkpoint's recorded schema against the config and raises on a mismatch.
  Shapes cannot stand in for that check: swapping two same-role variables
  permutes channels while every tensor keeps its size, so `strict=True` loads
  clean with every input channel, output head and log-variance bound to the
  wrong variable. A checkpoint predating schema metadata says so on the console
  and resumes unchecked.

## Hyperparameter Sweep (train_sweep.py)

### Architecture
- `wandb.agent()` spawns each run as a `multiprocessing.Process` (not a thread)
- The `trainer` object (with dataloaders) is created **once** outside `safe_train()` and reused across runs; only the model, optimizer, and LR scheduler are recreated per run inside `tr.train()`
- `mmapdir` is disabled (`config.pop("mmapdir", None)`) to avoid read-write conflicts between parallel agents sharing the same scratch files
- `save_checkpoint` is disabled since sweep runs are short-lived
- Sweep logs go to `job_logs_sweep/<JOBID>/<node>_gpu<N>.log` (per-GPU files to avoid interleaved output)

### OOM Handling
- Known-OOM configs (e.g., `patch_size=2 + embed_dim>=256`) are skipped immediately with `wandb.log({"oom": True, ...})` before training
- Runtime OOM from `torch.cuda.OutOfMemoryError` triggers `os._exit(1)` because CUDA context is corrupted after OOM; `sys.exit(1)` does NOT work here since `wandb.agent()` runs `safe_train` in a `multiprocessing.Process` (and previously it was a thread where `sys.exit()` only killed the thread)
- The wrapper script (`run_lcrc_sweep.sh`) detects non-zero exit codes and restarts the agent with a fresh CUDA context

### Wandb Hyperband Early Termination
- Config: `early_terminate: {type: hyperband, min_iter: 5, eta: 3}` — bands at epochs 5, 15, 45
- When hyperband stops a run, wandb's `RunStatusChecker` (daemon thread inside the child process) sends **SIGINT** to the main thread via `signal.pthread_kill(main_thread, SIGINT)`. Separately, the parent agent process may send **SIGTERM** via `proc.terminate()`
- When SIGINT arrives while PyTorch C++ code is executing (e.g., `torch.log1p`, tensor arithmetic in the dataloader), it gets converted to a **bare `Exception` with no message** instead of `KeyboardInterrupt`. This is a PyTorch C++ signal handling quirk
- `safe_train()` detects this via `type(e) is Exception and str(e) == ""` and handles it as normal early termination, not an error
- Without this detection, the bare Exception was misclassified as an error, `wandb.log({"oom": True})` was called (overwriting real metrics), and the next run would also fail immediately
- There is no cooperative wandb API for training code to check if it should stop; wandb's design assumes the process will be killed externally

### Sweep Config Gotchas
- `batch_size` must come from the YAML config, not be hardcoded in `train_sweep.py` — previously `config["batch_size"] = 12` was overriding the config's `batch_size: 8`, causing widespread OOM for `patch_size=2` models
- The sweep script uses `config/singlestep_5km_24hr_12var_sweep.yaml`, not the default config
- The OOM handler must NOT log `val_discharge_rmse: float("inf")` — this overwrites real metrics that were already logged during partial training. Only log `{"oom": True}`

### Reading Sweep Logs
- Per-GPU logs: `job_logs_sweep/<JOBID>/<node>_gpu<N>.log`
- Older sweeps (before per-GPU logging) have interleaved output in the scheduler's own stdout file, `job_logs_sweep/<JOBID>.<server>.OU`
- To find runs with real results: look for `val_discharge_rmse` values that are not `inf`
- "Run stopped by wandb early termination" = normal hyperband behavior, not an error
- "`agent exited (<code>), restarting...`" = OOM recovery working correctly

## Key Conventions

- Data files: `{variable}_{step_interval_tag}_{file_label}.npy` with shape `(T, H, W)`
- Masks: zero-padded regions outside CONUS are masked from loss. `masks.npz`
  (built by `data/build_dataset_masks.py`) means **"nonzero somewhere"**, not a
  geographic domain — it infers validity from `0` being the out-of-domain fill.
  That is what the `physical_min` sign split above turns on
- Physical bounds (`dataloader.build_bound_params` → `PhysicalBounds.apply`):
  prognostic channels are clipped to **declared** per-variable bounds at every
  rollout feedback step, in training and inference alike. Each side is
  optional; `null` or absent leaves it unenforced.

  ```yaml
  - name: soil_wetness_index
    role: prognostic
    norm: na
    physical_min: 0.0
    physical_max: 1.0
  ```

  **Floor — a snap.** Anything below the midpoint between `physical_min` and
  the first value observed above it goes to `physical_min`, snapping
  sub-resolution positives onto the zero atom the targets carry (34% of
  discharge cells). Which statistic gives "the first value above" turns on the
  sign, since `0` means three things: padding, outside-the-mask, and the floor.

  | case | first value above |
  |---|---|
  | data clear of the floor | `mins` |
  | floor `== 0` | `nzmins` |
  | floor `> 0` | scanned at startup (`0` is then only padding) |
  | floor `< 0` | **rejected** — a real `0` is indistinguishable from padding |

  **Ceiling — a plain clip.** Only values past `physical_max` move; snapping up
  would be wrong where no target reaches it (SWI maxes at 0.98833).

  Bounds are **declared, not inferred** — a sample minimum is not a bound.
  `_check_data_respects_bounds` raises with no tolerance if the data
  contradicts one; clamp float artifacts at preprocessing instead. Constants
  come from `ds.norm_func`, not `(x - center) / scale`, which is wrong for
  `log1p`. Callers re-mask after `apply()`, or a nonzero `lo_fill` overwrites
  the padding. Caveat: at inference the two halves see different data -- the
  check reads the cached train extrema, the scan reads the test slice (and
  prints a `[bounds]` line).
- mlp_ratio: uniform `[4,4,4]` across stages converges faster than `[2,4,4]`; the memory savings from shrinking the first stage MLP are not worth the convergence cost
