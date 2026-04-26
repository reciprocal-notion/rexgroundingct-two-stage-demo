# ReXGroundingCT Two-Stage Prototype

This repository contains a two-stage ReXGroundingCT prototype for CT lesion grounding and segmentation.

## Overview

- Stage 1 uses VoxTell as a prompt-conditioned coarse localizer.
- Stage 1 masks are converted into connected-component ROI boxes.
- Stage 2 uses STU-Net to segment each ROI.
- Verifier signals and clustering are applied after Stage 2.

The validated experiment is the 50-CT subset run under the `subset50_fixed` output names.

## Current Metrics

- CTs: `50`
- Prompts: `202`
- Proposals before clustering: `721`
- Clusters after clustering: `578`
- Stage 1 average Dice / Recall: `0.2507 / 0.3584`
- Proposal recall: `0.6337`
- Average best proposal GT coverage: `0.5017`
- Average best Stage 2 proposal GT coverage: `0.5811`
- Best Stage 2 average Dice / Recall: `0.3189 / 0.4820`
- Feedback-selected Stage 2 average Dice / Recall: `0.3264 / 0.4976`

## Repository Scope

This public GitHub repository intentionally keeps only code, documentation, and lightweight evaluation artifacts.

Large files are stored in the companion ModelScope dataset repository:

https://www.modelscope.cn/datasets/clover259/demo

Uploaded ModelScope archives:

- `rexgroundingct_project_lite.zip`: core project backup
- `rexgroundingct_modelscope_models.zip`: model cache and large model weights
- `rexgroundingct_2d_repo.zip`: local ReXGroundingCT 2D data repository snapshot
- `rexgroundingct_stage2_checkpoints.zip`: Stage 2 STU-Net checkpoints

## Tracked Outputs

The GitHub repo tracks selected lightweight outputs for inspection:

- `outputs/two_stage_subset50_fixed_summary.json`
- `outputs/eval_two_stage_pipeline_subset50_fixed_full.json`
- `outputs/eval_stage2_feedback_expand_rerun_subset50.csv`
- `outputs/stage2_feedback_selected_subset50_eval.json`
- `outputs/stage2_feedback_selected_subset50_decisions.csv`
- `outputs/stage2_feedback_policy_subset50/policy_summary.json`
- `outputs/stage2_feedback_policy_subset50/policy_decisions.csv`
- `outputs/visualizations/visualization_index.csv`
- `outputs/visualizations/visualization_index.json`

Heavy masks, CT volumes, ROI patches, model checkpoints, and zip archives are excluded from GitHub.

## Useful Commands

Render comparison visualizations:

```powershell
C:\Users\Sunyucheng\anaconda3\envs\pytorch\python.exe scripts\visualize_three_cases.py --top-k 5
```

Run the fixed subset pipeline launcher:

```powershell
scripts\run_two_stage_subset50_fixed_launcher.ps1
```

Upload/backup scripts are kept under `scripts/`, but credentials are read from local environment files and are not tracked.

## Technical Interpretation

The current bottleneck is Stage 1 recall. Stage 2 improves results when the Stage 1 proposal covers the target, but cannot recover lesions outside the ROI.

Coverage analysis separates two failure modes:

- `hit_but_stage2_poor`: often low GT coverage or wrong Stage 2 proposal selection.
- `strong_degradation`: often high GT coverage, so failures are mostly Stage 2 over/under-segmentation inside valid ROIs.

The feedback replay currently uses conservative signals:

- `needs_expand_rerun` when Stage 2 touches the ROI border.
- `possible_overseg_review` when Stage 2 appears to expand a small Stage 1 target.

Automatic fallback for all `possible_overseg_review` cases is intentionally not enabled, because aggressive replay can also flag true improvements.
