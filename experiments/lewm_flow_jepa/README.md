# LeWorldModel vs Flow-JEPA on Craftax-Classic

This folder is the experiment scaffold. The working protocol is in the parent plan; this note records the initial data and upstream-code audit before any training adaptation.

## Data audit status

The source dataset is `maharishiva/tinywmcraft` on Hugging Face, the same source documented by the project README. `data/train.npz` and `data/eval.npz` have been downloaded and are ignored by Git. Run `python experiments/lewm_flow_jepa/audit_dataset.py` to inspect key names, shapes, dtypes, metadata, episode boundaries, and whether state/goal labels exist. The audit reads NPZ member headers directly and only loads small metadata arrays, so it does not inflate pixel arrays.

Confirmed audit results:

- `train.npz` is 1.13 GB and contains 500,000 transitions organized as `(time=2000, streams=250)`. Actions, rewards, dones, truncations and episode IDs all have shape `(2000, 250)`; RGB frames have shape `(2001, 250, 63, 63, 3)`. Metadata specifies `actions[t]` maps `frames[t]` to `frames[t+1]`. There are 1,739 death `dones` and 209 collector `truncated` boundaries. Use the union to stop windows; the source TinyWMCraft world-model done target intentionally uses only `dones`.
- Train metadata reports 250 streams, source stream IDs, episode IDs and train split. Keep `(source_stream_id, episode_id)` groups intact for an episode-level split. When windowing a transition, never include a boundary action: its next RGB frame is a reset observation.
- The implemented seed-0, 80/20 split yields 2,198 `(stream, episode)` groups: 1,758 train and 440 validation. It yields 373,262 training and 91,910 validation windows of 16 transitions after excluding any window with a death or truncation action. The episode split fingerprint is `6723287e9ab603b086dd19928aec7f22d499012863130efa507660bd8ad8e60d`.
- `eval.npz` is 332 MB and contains 2,048 fixed-size evaluation clips with arrays shaped `(clips=2048, steps=72)` for actions and dones, RGB frames `(2048, 72, 63, 63, 3)`, and `valid_len`, event category and event frame metadata. It has no episode IDs or explicit source-stream IDs, so it cannot establish episode-level disjointness with the training corpus or be used as the new training validation split. Its seven event classes are not per-frame inventory labels.
- Neither archive includes inventory or achievement state per timestep. `episode_ids` are identifiers, not goal labels. This remains a requirement for training the proposed goal heads; reward/done fields cannot establish wood/stone inventory targets.

## Upstream interface audit

The official repositories were inspected at these revisions:

- `lucas-maes/le-wm`: `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac`
- `HuoYanchen/Flow-JEPA`: `6b6a88b45a93ba1bcb2ce65af6c2003e771fe376`

Both define PyTorch JEPA models with `encode(info)`, `predict(...)`, and `rollout(info, action_sequence, history_size=...)`. Their rollout input is batched planned action sequences shaped `(B, S, T, action_dim)` with pixel history in channel-first form. LeWM autoregressively predicts one latent step, feeding each predicted latent back into the next prediction. Flow-JEPA calls its flow integrator once for a joint horizon trajectory; its noise input supports repeated sampled futures. The requested common adapter can therefore wrap existing `encode` and `rollout` behavior while converting integer Craftax actions to one-hot vectors and converting dataset RGB layout/dtype to each model's expected pixel input.

The upstream training loaders expect sequence-window datasets and infer action dimensionality from the dataset. Both checked-in train scripts use random sample-level train/validation splits, so they need to be adapted to this folder's episode-level split. LeWM's checked-in default uses `history_size=3`, `num_preds=1`; Flow-JEPA defaults use `history_size=1`, `num_preds=5`. Those defaults are not comparable for the proposed horizon-8 study. Both configs use `pretrained: false` for their tiny ViT encoders. LeWM trains MSE embedding prediction plus SIGReg; Flow-JEPA trains flow-matching velocity MSE plus SIGReg. Set shared encoder, embedding width, history/context and stride explicitly in new configs; keep the two prediction objectives and document any adjustments. Pin these revisions in experiment metadata and vendor/adapt only the minimal code needed after licensing/dependency review.

## Shared training adapter

`train_model.py` trains either pinned model from the same raw `train.npz` and the deterministic episode-level split. It inflates the archive's large RGB member once to an ignored `.frames.npy` mmap cache, then samples only boundary-safe windows. The LeWM objective predicts the next embedding for each of two context frames with autoregressive MSE plus upstream SIGReg. Flow-JEPA uses those same two context frames and jointly trains an eight-frame future with upstream flow matching plus SIGReg. Each objective uses the same labelled train/validation episodes; their window lengths differ because LeWM learns one-step transitions and Flow-JEPA learns its joint horizon.

Both models use the same scratch patch-transformer RGB encoder, action one-hot encoding, latent width, optimizer, split and training budget. The encoder is a local small patch transformer rather than the upstream `stable_pretraining` tiny ViT wrapper; this is an explicit dependency-light architecture adaptation. The upstream JEPA, predictor, flow and SIGReg implementations are vendored under `vendor/` with trailing whitespace removed with their MIT licenses. Do not compare this small smoke architecture with the upstream paper's reported results as if it were the same model configuration.

Default shared settings are in `shared_config.json`. Training examples:

```sh
python experiments/lewm_flow_jepa/train_model.py --model lewm --data data/train.npz --out runs/lewm
python experiments/lewm_flow_jepa/train_model.py --model flow_jepa --data data/train.npz --out runs/flow_jepa
```

For worker checks, export a private, compact fixture from complete episodes. This writes eight training and eight validation windows (10 frames × 63 × 63 RGB, 9 actions per window), with disjoint episode keys and no boundary action:

```sh
python experiments/lewm_flow_jepa/export_smoke_data.py --out data/jepa_smoke_windows.npz --windows-per-split 8
```

Then pass the local fixture path or a ClearML `s3://` URI to `train_model.py --smoke --clearml --require-cuda`. Smoke mode requires CUDA by default and prints the detected GPU name before training; local CPU debugging must opt in with `--allow-cpu`. It runs one epoch with two optimizer batches and one validation batch, writes a model checkpoint, config and metrics, and uploads them as ClearML artifacts. ClearML initialization happens before `argparse` parses CLI values, so worker-side overrides are applied. Required Python packages are in `requirements.txt`; the lab's PyTorch CUDA image provides PyTorch. Both smoke runs completed on RTX 3090 workers.

Full training writes an atomic `resume.pt` at every completed epoch. It includes model parameters, optimizer moments, Python/NumPy/PyTorch/CUDA RNG state, the next epoch, and model/split/config metadata. ClearML runs upload this as the `resume` artifact each epoch. Resume from a local file or storage URI with `--resume <path-or-s3-uri>`; the loader rejects checkpoints whose model revision, data split, or training config differs.

## Known gaps to resolve

- The train split has stream and episode IDs; the eval file is pre-windowed and lacks IDs. Do not use it to claim train/eval trajectory independence.
- Original public TinyWMCraft pretraining reset seeds and per-episode keys are unavailable, so disjointness between held-out planner seeds and original pretraining trajectories cannot be proven.
- Goal-head scores and planning quality depend on the separate controlled Craftax fixtures; they do not establish broad goal generalization.

## Paired planning evaluation and diagnostics

`planning_eval.py` runs categorical CEM-MPC with frozen LeWorldModel and Flow-JEPA adapters, plus a Craftax simulator oracle. The fixed-candidate protocol remains available as `--planning-mode equal_candidates` and retains its candidate and round counts. The matched-time protocol uses `--planning-mode wallclock --wallclock-budget-seconds 0.10`. Each planning decision completes whole 64-candidate batches (or the configured candidate count), synchronizes CUDA around completed model score batches, and reports actual time, CEM rounds, candidate evaluations, and budget overshoot. This is a soft time budget: batch completion can exceed the requested budget. The adapter is warmed on a full candidate batch before evaluation timing. LeWorldModel uses one predicted sample; Flow-JEPA uses four, with shared noise across candidates.

The wall-clock output is written to `paired_goal_evaluation_wallclock.csv` and `summary_wallclock.json`; fixed-candidate outputs use `paired_goal_evaluation.csv` and `summary.json`. Both planners use the same held-out Craftax seeds for each goal. A fixed-candidate oracle preflight must solve both goals before the comparison proceeds. Actual episode success is read from the Craftax `COLLECT_WOOD`/`COLLECT_STONE` achievement flags, and episodes stop on success.

Action-conditioning diagnostics compare every first action from the same controlled state, with common simulator randomness for each actual transition. For each model and goal they record predicted goal scores, ranks, DO-versus-NOOP margins, true inventory deltas and achievement flags, and frozen-head predictions on actual next observations. The CSV retains per-seed rows; the JSON summarizes score/rank distributions and head accuracy/Brier reliability. Diagnostic outputs are `action_conditioning_diagnostics.csv` and `action_conditioning_diagnostics.json`.

Example for a worker with the two trained model checkpoints and goal heads:

```sh
python experiments/lewm_flow_jepa/planning_eval.py \
  --lewm-checkpoint runs/lewm/lewm.pt \
  --flow-jepa-checkpoint runs/flow_jepa/flow_jepa.pt \
  --lewm-head runs/lewm/goal_heads/lewm_goal_head.pt \
  --flow-jepa-head runs/flow_jepa/goal_heads/flow_jepa_goal_head.pt \
  --planning-mode wallclock --wallclock-budget-seconds 0.10 \
  --clearml --require-cuda --out runs/lewm_flow_jepa/planning_eval
```

## Replay and separate goal-label collection

The public `train.npz` archive has action and episode arrays but no environment reset seeds, serialized initial states, per-episode environment keys, or the collection policy checkpoint/configuration needed to regenerate its trajectory. Its `eval.npz` is likewise a set of clips without reset seeds or episode identities. The environment version is recorded in metadata, but that alone does not permit exact replay. Consequently, an exact RGB replay comparison of the original archive cannot be run from the published files.

Use the separate controlled goal-label set for goal-head supervision:

```sh
python experiments/lewm_flow_jepa/collect_labeled.py --out data/labeled_goals.npz
```

The default writes 100 controlled episodes × 100 RGB observations (10,000 frames), alternating feasible wood and stone collection fixtures. Each episode has an explicit seed, an event time, incoming actions, per-frame counts for all 12 inventory fields, health and all 22 Craftax achievement flags. Collection is verified against the actual Craftax state and the script writes a compact JSON report beside the archive. `episode_ids` supports episode-level train/validation splits. This is a separate dataset: it does not rewrite either original world-model training archive. It is controlled supervision data, not a substitute for diverse world-model training data or proof that the original trajectories replay exactly.

Smoke collection (4 × 50 frames) succeeded with 2/2 wood episodes and 2/2 stone episodes recording their expected inventory increase after the gather action. Repeating that smoke collection with the same seed produced arrays identical byte for byte. The full default collection contains 50/50 successful wood and 50/50 successful stone episodes, 1,161 pre-event wood frames and 3,839 post-event wood frames, and 1,140 pre-event stone frames and 3,860 post-event stone frames. There were no terminated episodes or padding after termination. `data/train.npz` and `data/eval.npz` retain their original SHA-256 hashes from download.

## Goal head probes

`goal_heads.py` loads a trained world-model checkpoint, freezes it, and fits the same small two-output head to predict whether wood and stone inventory counts are nonzero. The labeled episodes are split by episode, stratified by wood/stone task, before latent extraction. It reports accuracy on held-out actual frame embeddings and on held-out predicted latent trajectories. LeWorldModel is rolled recursively; each prediction uses the incoming action for the second context frame followed by the future actions. Flow-JEPA receives only the eight future actions, samples four futures, and averages their head probabilities. The label archive is staged at `s3://10.90.120.109:9443/lab-temp/Datasets/private/craftax/tinywmcraft-jepa-goal-labels/v1/labeled_goals.npz`. Checkpoint and data arguments accept local paths or `s3://` URIs:

```sh
python experiments/lewm_flow_jepa/goal_heads.py --model lewm --checkpoint runs/lewm/lewm.pt --data data/labeled_goals.npz --out runs/lewm/goal_heads
python experiments/lewm_flow_jepa/goal_heads.py --model flow_jepa --checkpoint runs/flow_jepa/flow_jepa.pt --data data/labeled_goals.npz --out runs/flow_jepa/goal_heads
```

For worker runs, add `--clearml --require-cuda`. Both models use the same head architecture, seed, episode split, training labels and predicted rollout-start selection. Metrics include total and per-target accuracy, positive/negative counts, and positive/negative recall. The supervised labels come from separate controlled fixtures, so this measures probe fit and transfer on those task episodes. It is not broad goal generalization. Smoke checkpoints should only be used to validate the code path, not to report scientific accuracy.

## Dataset inspection

```sh
python experiments/lewm_flow_jepa/audit_dataset.py
```

The audit only reads `.npz` headers and arrays and emits a compact JSON report. Large arrays are inspected without copying them where possible.
