# Plan: extend HPO pruning to the RT-DETR and Swin adapters

Status: **not started** — drafted 2026-08-07, parked at the user's request.

## Findings (verified against the code, not assumed)

Pruning is wired for **YOLO only**. `_hpo_pruning_callback` appears in exactly two places:
`yolo_adapter.py:48` (attribute) and `yolo_adapter.py:266` (invocation inside
`on_fit_epoch_end`). Neither `rtdetr_adapter.py` nor `swin_adapter.py` mentions it.

**The current failure mode is silent.** `hp_optimizer.py:183` does
`runner.adapter._hpo_pruning_callback = _pruning_callback` unconditionally, so a swin or
RT-DETR study configured with `pruner: Hyperband` just sets an attribute nobody reads —
no error, no pruning, no warning.

The two adapters need very different amounts of work:

- **RT-DETR is nearly free.** Ultralytics-backed, and already has a structurally identical
  `_register_epoch_callback` (`rtdetr_adapter.py:251-269`) reading the same
  `trainer.metrics` keys `_METRIC_KEY_MAP` expects.
- **Swin is the real work.** Its loop (`swin_adapter.py:390-478`) computes *train losses
  only* — `train/loss`, `train/lr`, per-component losses. There is no per-epoch validation,
  so there is no per-epoch `map50_95`/`precision`/`recall` value to report to Optuna at all.
  Pruning swin requires adding a validation pass to the training loop.

## 1. Lift the hook into `BaseModelAdapter` (`adapters/base.py`)

Three adapters implementing the same private protocol by convention is what allowed the
silent no-op. Make it part of the ABC:

- `self._hpo_pruning_callback = None` in `BaseModelAdapter.__init__`.
- `report_epoch_to_hpo(self, epoch, metrics)` — calls the callback if set; documented as
  possibly raising `optuna.TrialPruned`.
- `supports_pruning: bool = False` class attribute, flipped to `True` per adapter as each
  is wired.
- `EPOCH_METRIC_KEYS: dict[str, str]` class attribute mapping `MetricsDict` field names →
  that framework's per-epoch metric key, plus a base `epoch_metric_value(metric, metrics)`
  classmethod that does the lookup and derives `f1` from precision/recall.

Then drop the `_hpo_pruning_callback` line from `yolo_adapter.py:48` and swap
`yolo_adapter.py:266` to `adapter.report_epoch_to_hpo(...)`.

## 2. Move the metric mapping out of `hp_optimizer.py`

`_METRIC_KEY_MAP` and `_epoch_metric_value` (`hp_optimizer.py:22-43`) hard-code Ultralytics
key strings (`metrics/mAP50-95(B)`) into the optimizer — that is why it cannot work for a
non-Ultralytics adapter. Delete both and have `_pruning_callback` call
`runner.adapter.epoch_metric_value(self.config.metric, metrics)`.

`YOLOAdapter` and `RTDETRAdapter` share the Ultralytics key set (define it once in a module
both import, or on a small mixin); `SwinAdapter` gets its own.

## 3. RT-DETR: wiring only

Set `supports_pruning = True`, `EPOCH_METRIC_KEYS` = the Ultralytics map, and add the
`report_epoch_to_hpo(epoch, metrics)` call to `_register_epoch_callback`
(`rtdetr_adapter.py:267`), matching YOLO. Behavior comes free — Ultralytics runs validation
every epoch and `trainer.metrics` is already populated.

Worth fixing while in there: RT-DETR's callback does `adapter._tracker.log_wandb_step(...)`
with no `None` guard, unlike swin's `if self._tracker is not None`.

## 4. Swin: add per-epoch validation, then prune on it

This is where the design decision lives.

**Refactor `evaluate()`** (`swin_adapter.py:481-539`): extract the
loader/inference/`_compute_coco_metrics` body into
`_run_validation(dataset, score_threshold, batch) -> MetricsDict`. `evaluate()` becomes a
thin caller; the training loop becomes the second caller. Restore `self._model.train()`
afterward (the loop sets it at the top of each epoch, but being explicit keeps
`_run_validation` safe to call anywhere).

**Call it from the loop** after `lr_scheduler.step()`, merge into `epoch_metrics` under
`val/precision`, `val/recall`, `val/f1`, `val/map50`, `val/map50_95`, then
`report_epoch_to_hpo`. `EPOCH_METRIC_KEYS` maps to those names.

**Gate the cost.** A full val pass every epoch is a real slowdown on a 50-epoch non-HPO
run. New `val_interval` hyperparameter: `0` = never (default for standalone runs), `N` =
every N epochs. When `self._hpo_pruning_callback is not None`, force a minimum of every
epoch — an HPO trial that skips validation reports nothing and can never be pruned.

**Place the pruning check** at the very end of the epoch body, after the `last.pt`/`best.pt`
saves, so a pruned trial still leaves a checkpoint on disk. `TrialPruned` then propagates
cleanly out of `train()` → `runner.train()` → `_objective`; nothing in either path swallows
it, and `save_model_info` is correctly skipped (same as YOLO today).

**Do not prune on train loss.** It is the tempting shortcut since it is already computed,
but the study direction is `maximize` and loss is minimize-oriented — Optuna would prune
exactly the trials that are working. Negating it would technically satisfy the pruners
(they only compare intermediates against each other), but train loss is a weak proxy for
mAP on this dataset and would make pruning decisions worse than not pruning. The validation
pass is the honest version.

**Optional, deferred:** with real val metrics per epoch, swin's best-checkpoint selection
(`swin_adapter.py:471`, currently `avg_loss < best_loss`) could switch to the val metric.
That is a behavior change to non-HPO training runs, so keep it out of this change unless
explicitly wanted.

## 5. Fail loudly on unsupported combinations

In `HPOConfig.validate()` (`config/hpo_config.py:143+`), after `get_adapter(self.model_name)`:
if the resolved adapter has `supports_pruning = False` and `study_args.pruner` is not
`None`/`"none"`, raise with a message naming the adapter. Cheap, and it retires the
silent-no-op class of bug for whatever adapter comes next.

## 6. Configs and docs

- Add `configs/hpo/rtdetr_hpo.yaml` and `configs/hpo/swin_hpo.yaml` (only `yolo26_hpo.yaml`
  exists). Swin's static tier needs `backbone`, `imgsz: 640` (per the CLAUDE.md constraint),
  `val_interval`, and a search space over `lr`/`weight_decay`/`batch`.
- Update `CLAUDE.md`: the "Pruners read per-epoch metrics… pruning is currently wired for
  the YOLO adapter" line, and add `val_interval` to the swin section noting it is forced on
  under HPO.

## 7. Verification

- RT-DETR: `n_trials: 4`, `epochs: 5`, `MedianPruner`, subset dataset — confirm ≥1 `pruned`
  row in `trials.csv` and matching log lines.
- Swin: same shape, plus confirm `val/*` keys land in W&B per epoch and that a standalone
  swin run with `val_interval: 0` shows no added validation time.
- Regression: one YOLO study to confirm the refactor in steps 1–2 did not change existing
  pruning behavior.

## Sequencing

Steps 1–2 are a prerequisite refactor, step 3 is ~15 minutes, step 4 is the bulk of the
effort. RT-DETR can ship on its own after steps 1–3 if an incremental landing is wanted.
