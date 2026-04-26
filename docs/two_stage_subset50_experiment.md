# 50 CT Two-Stage Experiment Notes

## Experiment Scope

This experiment runs the current two-stage system on a 50-CT subset.

Inputs:

- subset manifest: `data/rexgroundingct_stage1_subset/manifest_stage1_subset_50images.jsonl`
- raw CT root: `data/rexgroundingct_2d_repo/`
- Stage 1 model: VoxTell checkpoint in `data/voxtell_ckpt/voxtell_v1.1`
- text model: `data/modelscope_models/Qwen/Qwen3-Embedding-4B`
- Stage 2 model: `outputs/stage2_stunet_full/best.pt`

Outputs:

- Stage 1 masks: `outputs/stage1_voxtell_baseline_subset50_fixed/`
- Stage 1 proposals: `outputs/stage1_voxtell_proposals_subset50_fixed/proposal_manifest.jsonl`
- Stage 2 masks: `outputs/stage2_on_stage1_proposals_subset50_fixed/`
- clustered results: `outputs/stage2_on_stage1_proposals_clustered_subset50_fixed/`
- summary: `outputs/two_stage_subset50_fixed_summary.json`
- evaluation: `outputs/eval_two_stage_pipeline_subset50_fixed_full.json`
- visualizations: `outputs/visualizations/`

## Metrics

System statistics:

- CT count: `50`
- prompt count: `202`
- Stage 1 non-empty masks: `174 / 202`
- proposals before clustering: `721`
- proposals after clustering: `578`
- average proposals per prompt: `4.1676`
- average proposals per CT: `14.42`
- average clusters per CT: `11.56`

GT metrics:

- Stage 1 average Dice: `0.2507`
- Stage 1 average Recall: `0.3584`
- proposal recall: `0.6337`
- average best proposal GT coverage: `0.5017`
- average best Stage 2 proposal GT coverage: `0.5811`
- best Stage 2 average Dice: `0.3189`
- best Stage 2 average Recall: `0.4820`

## Interpretation

The most important conclusion is that Stage 1 recall is the current bottleneck.

If Stage 1 does not cover the lesion, Stage 2 cannot recover it. If Stage 1 covers enough of the lesion, Stage 2 often improves Dice and Recall.

Important counts from evaluation:

- Stage 1 zero-recall prompts: `73`
- proposal misses: `74`
- Stage 2 better than Stage 1: `70`
- proposal hit and Stage 2 Dice >= `0.5`: `52`
- proposal hit but Stage 2 Dice < `0.2`: `21`
- proposal hit but best GT coverage < `0.25`: `11`
- proposal hit but best GT coverage < `0.5`: `23`
- proposal hit but best GT coverage < `0.75`: `42`
- proposal hit but best GT coverage < `0.9`: `49`

This means Stage 2 is useful, but `proposal hit` is too weak as a success definition. A proposal can intersect GT while still missing most of the lesion. The next metric should be GT coverage ratio inside each proposal.

The GT coverage metric is now included in `outputs/eval_two_stage_pipeline_subset50_fixed_full.json` and summarized in `outputs/proposal_gt_coverage_analysis.csv`.

Coverage-based readout:

- `hit_but_stage2_poor` mixes Stage 1 and selection failures. Some examples barely cover GT, and some have a better-covering proposal than the proposal selected as best Stage 2.
- `strong_degradation` is mostly not a coverage failure. The top degradation cases usually have high GT coverage, so the issue is Stage 2 refinement quality inside an already valid ROI.

## Visualization Categories

The visualization script currently outputs examples from five categories:

- `strong_improvement`: Stage 2 Dice improves most over Stage 1.
- `strong_degradation`: Stage 2 Dice is much worse than Stage 1.
- `total_failure`: Stage 1 and proposals fail to hit GT.
- `hit_but_stage2_poor`: proposal hits GT, but Stage 2 still performs poorly.
- `best_stage2`: highest best Stage 2 Dice samples.

Run:

```powershell
C:\Users\Sunyucheng\anaconda3\envs\pytorch\python.exe scripts\visualize_three_cases.py --top-k 5
```

Generated files:

- `outputs/visualizations/*.png`
- `outputs/visualizations/visualization_index.csv`
- `outputs/visualizations/visualization_index.json`

## Current Design Direction

Keep the two-stage architecture:

- `CT + finding`
- Stage 1 high-recall proposal generation
- connected-component proposal boxes
- Stage 2 ROI segmentation
- verifier signals
- clustering/deduplication
- final selection

But improve Stage 1 before making large Stage 2 changes.

Recommended Stage 1 improvements:

- generate prompt variants from each finding
- separate lesion types before proposal generation
- use adaptive ROI margins
- use proposal GT coverage metrics during evaluation
- use Stage 2 border/touching signals for expand-and-rerun

## Practical Warning

Do not use `prop_000` as the representative Stage 2 result. The correct visualization should use the best Stage 2 proposal recorded in `eval_two_stage_pipeline_subset50_fixed_full.json`.
