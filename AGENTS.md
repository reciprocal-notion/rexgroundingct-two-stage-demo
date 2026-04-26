# Agent Notes

## Project State

This project is a two-stage ReXGroundingCT prototype.

- Stage 1 uses VoxTell as a prompt-conditioned coarse localizer.
- Stage 1 outputs masks, which are converted into connected-component ROI boxes.
- Stage 2 uses STU-Net to segment each ROI.
- Verifier signals and clustering are used after Stage 2.

The current validated experiment is the 50-CT subset run under the `subset50_fixed` output names.

## Important Outputs

- `outputs/stage1_voxtell_baseline_subset50_fixed/`
- `outputs/stage1_voxtell_proposals_subset50_fixed/proposal_manifest.jsonl`
- `outputs/stage2_on_stage1_proposals_subset50_fixed/stage2_result_manifest.jsonl`
- `outputs/stage2_on_stage1_proposals_clustered_subset50_fixed/`
- `outputs/two_stage_subset50_fixed_summary.json`
- `outputs/eval_two_stage_pipeline_subset50_fixed_full.json`
- `outputs/visualizations/visualization_index.csv`
- `outputs/visualizations/visualization_index.json`
- `outputs/stage2_feedback_policy_subset50/policy_summary.json`
- `outputs/stage2_feedback_policy_subset50/policy_decisions.csv`
- `outputs/stage2_feedback_policy_subset50/expand_rerun_proposal_manifest.jsonl`
- `outputs/stage2_feedback_expand_rerun_subset50/stage2_result_manifest.jsonl`
- `outputs/eval_stage2_feedback_expand_rerun_subset50.csv`
- `outputs/stage2_feedback_selected_subset50_eval.json`
- `outputs/stage2_feedback_selected_subset50_decisions.csv`

## Current Metrics

- `50` CTs
- `202` prompts
- `721` proposals before clustering
- `578` clusters after clustering
- Stage 1 average Dice: `0.2507`
- Stage 1 average Recall: `0.3584`
- proposal recall: `0.6337`
- average best proposal GT coverage: `0.5017`
- average best Stage 2 proposal GT coverage: `0.5811`
- best Stage 2 average Dice: `0.3189`
- best Stage 2 average Recall: `0.4820`

## Current Technical Interpretation

The system bottleneck is Stage 1 recall. Stage 2 can improve results when the Stage 1 proposal covers the target, but it cannot recover lesions outside the ROI.

Do not assume `proposal hit` means the ROI fully contains the lesion. It only means the proposal intersects GT. GT coverage ratio inside the proposal is now written into `outputs/eval_two_stage_pipeline_subset50_fixed_full.json`.

Coverage analysis shows two different failure modes:

- `hit_but_stage2_poor` often has low GT coverage or selects a Stage 2 proposal with worse coverage than another available proposal.
- `strong_degradation` often has high GT coverage, so those failures are mostly Stage 2 over/under-segmentation inside a valid ROI rather than missed ROI coverage.

Stage 2 feedback policy replay has been implemented. The conservative default only flags:

- `needs_expand_rerun` when Stage 2 touches the ROI border.
- `possible_overseg_review` when Stage 2 looks like it expanded a small Stage 1 target.

Do not automatically fallback all `possible_overseg_review` cases yet. The aggressive replay catches some true degradations but also flags strong improvements, so a safer second signal is needed before automatic fallback.

Actual expand-and-rerun was tested for `needs_expand_rerun` cases:

- 16 proposals rerun with expanded boxes and Stage 2 patch `128 x 128 x 64`.
- 9 improved vs original Stage 2, 6 worsened, average Dice delta `+0.0491`.
- All rerun masks still touched the border, so larger patch helped some mass cases but is not a complete stopping criterion by itself.

Feedback selection was added to choose original Stage 2 vs expanded rerun without using GT. On subset50:

- Original best Stage 2, stage2-only average Dice / Recall: `0.3189 / 0.4820`.
- Feedback-selected Stage 2, stage2-only average Dice / Recall: `0.3264 / 0.4976`.
- Original best Stage 2 over all 202 prompts with missing Stage 2 as zero: `0.2731 / 0.4128`.
- Feedback-selected over all 202 prompts with missing Stage 2 as zero: `0.2795 / 0.4262`.
- Oracle best of original/rerun, for analysis only: stage2-only `0.3266 / 0.5015`.

## Visualization

Use:

```powershell
C:\Users\Sunyucheng\anaconda3\envs\pytorch\python.exe scripts\visualize_three_cases.py --top-k 5
```

The script selects examples from:

- `strong_improvement`
- `strong_degradation`
- `total_failure`
- `hit_but_stage2_poor`
- `best_stage2`

It renders CT / GT / Stage1 / best Stage2 panels and writes an index file for comparison.

## Implementation Notes

- `scripts/build_stage1_proposals.py` was optimized to avoid repeated full-volume scans during connected-component proposal extraction.
- `scripts/eval_two_stage_pipeline.py` was optimized to compute Stage 2 metrics in the proposal ROI instead of repeatedly loading full-volume masks.
- `scripts/add_proposal_gt_coverage.py` adds proposal-level GT coverage to an existing evaluation JSON without recomputing Stage 2 masks.
- `scripts/apply_stage2_feedback_policy.py` replays Stage 2 verifier feedback decisions from existing outputs.
- `scripts/build_stage2_feedback_rerun_manifest.py` builds expanded rerun proposals from feedback decisions.
- `scripts/eval_stage2_feedback_rerun.py` evaluates feedback rerun masks against original Stage 2 results.
- `scripts/select_stage2_feedback_results.py` selects original Stage 2 vs feedback rerun and reports final metrics.
- `scripts/visualize_three_cases.py` should use evaluation JSON and best Stage 2 proposal IDs, not a fixed `prop_000`.

## Next Recommended Work

- Use GT coverage analysis to separate Stage 1 coverage failures from Stage 2 refinement failures.
- Refine expand-and-rerun selection because larger patch improves some mass cases but worsens others.
- Add a safer second signal before automatic fallback for `possible_overseg_review` cases.
- Add prompt variants for Stage 1.
- Add lesion-type routing for single nodule, multiple nodules, mass/consolidation, and patchy/cavitary findings.
- Use Stage 2 verifier signals to expand ROI and rerun when masks touch crop borders or look truncated.
