# AGENT.md

This file provides repo-specific guidance for Codex and similar coding agents.

## Current Direction

The active foundation-model direction in this repo is:
- metadata-first `variables:` configs
- role-aware variable handling (`prognostic`, `forcing`, `static`)
- delayed-merge patch embedding as the main challenger
- checkpoint remapping under variable schema evolution

Do not introduce new config examples using legacy `in_variables`-only style unless backward compatibility is the explicit point.

## Variable Semantics

- `prognostic`: predicted and fed back during rollout
- `forcing`: dynamic inputs injected from ground truth each step
- `static`: context-only inputs, never predicted

For current 5 km FM-style configs, the intended split is usually:
- 4 GloFAS variables as prognostic
- 6 ERA5 variables as forcing
- 2 static fields as static

Some older baseline configs intentionally keep `10 prognostic + 2 static`. Preserve that when touching those experiments unless the task is specifically to migrate them.

## Checkpoints

- Baseline checkpoint remapping supports variable add / remove / reorder.
- Delayed-merge remapping also supports role reclassification.
- Output head remapping is prognostic-only. A newly prognostic variable gets average initialization if no old prognostic head exists.

## Caches

- `masks.npz` and `normalization_stats.npz` are keyed by variable names only.
- This is intentional for now. Do not broaden cache invalidation to roles / targets / norms unless explicitly requested.
- Partial cache reuse for add/remove variables is optional optimization work, not current priority.

## Configs and Docs

- Keep config comments short and local to the field they explain.
- Update README / CLAUDE / AGENT docs when behavior changes in a user-visible way.
- Keep examples aligned with the actual code path, especially for delayed-merge and metadata-first configs.
