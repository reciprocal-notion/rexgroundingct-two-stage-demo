# Stage 1 Model Notes

## Stage 1 task definition

Current overall design:

- Stage 1: `CT + prompt -> 3D boxes`
- Stage 2: `ROI CT patch -> fine segmentation`

Important decision:

- The **prompt is essential in Stage 1**.
- Stage 1 without prompt would collapse into ordinary 3D lesion detection and would lose the core idea of **text-conditioned localization / visual grounding**.
- Stage 2 can omit prompt because the target region is already narrowed down by Stage 1.

## Why prompt matters

In the same chest CT, there may be multiple abnormalities. The Stage 1 goal is not:

- "find all abnormalities"

Instead it is:

- "find the region(s) corresponding to this specific text description"

So Stage 1 is conceptually closer to:

- 3D visual grounding
- text-conditioned 3D detection

than to plain 3D detection.

## Supervision format for Stage 1

Based on current data processing, the correct Stage 1 supervision unit should be:

- one CT volume
- one prompt
- one or more 3D boxes

This comes from the finding-level sample:

- one finding-level mask may contain multiple connected components
- each connected component can produce one 3D box

So Stage 1 labels should look like:

- `1 CT + 1 prompt -> N boxes`

This is different from Stage 2:

- `1 component -> 1 ROI patch + 1 mask`

## Existing model directions we discussed

### 1. nnDetection

Most practical off-the-shelf 3D detection backbone candidate.

Why it is useful:

- built for 3D medical detection
- input/output matches 3D box prediction better than generic vision models
- can consume current component-wise 3D boxes after data conversion

Limitation:

- no native prompt conditioning
- would need a separate text encoder + fusion design

Use case:

- strong engineering base if we insist on a **true box-first Stage 1**

References:

- repo: <https://github.com/MIC-DKFZ/nnDetection>
- paper: <https://huggingface.co/papers/2106.00817>

### 2. MONAI 3D detection / Retina U-Net style route

Another strong engineering base for 3D box prediction.

Why it is useful:

- mature medical imaging stack
- easier to integrate with current CT/NIfTI pipeline
- supports 3D detection models like RetinaNet-style detectors

Limitation:

- still no prompt conditioning by default

Use case:

- more flexible codebase if we want to build our own text-conditioned detection head

References:

- MONAI detection docs: <https://docs.monai.io/en/1.3.0/_modules/monai/apps/detection/networks/retinanet_detector.html>
- Retina U-Net paper: <https://huggingface.co/papers/1811.08661>

### 3. ConTEXTual Net 3D

Very relevant as a **3D text fusion reference**, but not a direct Stage 1 detector.

What it does:

- 3D PET/CT + lesion description -> segmentation mask

Why it matters:

- shows a real 3D medical visual grounding architecture
- useful reference for how to inject text into a volumetric network

Limitation:

- segmentation output, not detection boxes
- PET/CT domain, not chest CT only

Use case:

- architectural reference for text-conditioned 3D modeling

Reference:

- <https://link.springer.com/article/10.1007/s10278-026-01879-2>

### 4. GLIP / Grounding DINO

Important conceptually, but not direct candidates for the actual implementation.

Why they matter:

- they are classic text-conditioned detection models
- useful for understanding how `prompt -> box` grounding can be structured

Limitation:

- mainly 2D natural-image models
- not 3D medical CT detectors

Use case:

- conceptual reference only

References:

- GLIP: <https://www.microsoft.com/en-us/research/publication/grounded-language-image-pre-training/>
- Grounding DINO: <https://huggingface.co/papers/2303.05499>

### 5. Med-GLIP

Interesting direction, but not the recommended starting point.

Why:

- newer medical grounding direction
- less mature and less obviously aligned with current 3D CT engineering path

Reference:

- <https://huggingface.co/papers/2508.10528>

## VoxTell discussion

After further search, VoxTell is currently the **closest existing model** to the actual Stage 1 intent.

What VoxTell is:

- free-text promptable universal **3D medical image segmentation**
- input: volumetric image + free-text prompt
- output: 3D volumetric mask
- official implementation and checkpoints are public
- official repo states it reached first place on the ReXGroundingCT benchmark

References:

- paper page: <https://huggingface.co/papers/2511.11450>
- repo: <https://github.com/MIC-DKFZ/VoxTell>

### Why VoxTell feels closer than ConTEXTual Net 3D

Compared with ConTEXTual Net 3D:

- VoxTell is more directly a **free-text 3D medical prompt model**
- it works on CT / MRI / PET across many structures and pathologies
- it is already connected to the ReXGroundingCT benchmark

So even though VoxTell is a segmentation model, it is much closer to:

- `CT + prompt -> localized target`

than the generic 3D detector baselines.

### Important limitation of VoxTell

VoxTell outputs:

- 3D masks

not:

- 3D boxes

So it is not a direct Stage 1 detector unless we accept:

- `mask -> box`

### Practical ways to use VoxTell in our project

#### Option A: use VoxTell as a strong baseline

Pipeline:

- `CT + prompt -> mask`
- convert mask to component-wise 3D box
- compare this against our own two-stage method

Why useful:

- gives a strong prompt-driven 3D grounding baseline
- helps justify whether our own box-first route is actually better

#### Option B: use VoxTell as Stage 1 proposal generator

Pipeline:

- `CT + prompt -> mask`
- convert mask to box
- use the box as ROI proposal for Stage 2 segmentation

Why useful:

- more realistic than building a full text-conditioned 3D detector from scratch
- still preserves a two-stage pipeline

### Current judgment on VoxTell

If the question is:

- "Is there any existing model close to our Stage 1 idea?"

Then the current answer is:

- **Yes: VoxTell is the closest one we have found**

But:

- it is still a segmentation-first model rather than a box-first model

## Current design options for Stage 1

### Route 1: true text-conditioned 3D detector

Structure:

- CT encoder
- text encoder
- fusion module
- 3D detection head

Likely implementation base:

- nnDetection or MONAI detection

Pros:

- matches the intended `prompt -> 3D boxes` design exactly

Cons:

- much more engineering effort
- no fully ready-made medical model

### Route 2: prompt-conditioned 3D segmentation first

Structure:

- `CT + prompt -> 3D mask`
- `mask -> 3D boxes`
- Stage 2 uses those boxes for ROI refinement

Likely implementation base:

- VoxTell

Pros:

- closest available existing model
- likely much easier to get running
- preserves prompt as the core of Stage 1

Cons:

- not a pure detector
- first-stage box is derived from mask rather than predicted directly

## Current recommendation

Most realistic near-term path:

- treat **VoxTell as the strongest Stage 1 reference / baseline**
- keep the conceptual Stage 1 goal as prompt-conditioned localization
- be open to implementing Stage 1 as:
  - `prompt -> mask -> box`
  - rather than insisting immediately on a true detector

If later we still want the stricter detector formulation, the next engineering route is:

- nnDetection or MONAI 3D detector
- plus a text encoder and fusion module inspired by ConTEXTual Net 3D / grounding models

## Updated project understanding

After further discussion, the team understanding of Stage 1 is now more precise.

The actual Stage 1 requirement is not:

- perfectly precise box prediction
- or directly solving the final fine segmentation

Instead, Stage 1 should prioritize:

- **high-recall coarse localization**
- prompt-conditioned target grounding
- generating usable ROI proposals for Stage 2

So the current practical interpretation is closer to:

- `CT + finding text -> one or more coarse target regions`

than to:

- `CT + finding text -> one exact final box`

This means Stage 1 should be judged mainly by:

- whether the target lesion region is covered
- whether the produced ROI is still reasonably compact
- whether Stage 2 can refine it successfully

### Why multiple regions are acceptable

One finding text may correspond to:

- one lesion
- multiple disconnected lesions
- one finding-level mask with multiple connected components

So it is fully acceptable for Stage 1 to output:

- multiple coarse regions
- multiple boxes
- or a multi-component coarse mask

This is not an error. It is consistent with the current dataset structure.

## Revised view of VoxTell in our pipeline

The most realistic way to use VoxTell is now:

- input: `1 CT + 1 finding text`
- output: a prompt-conditioned **coarse 3D mask**

Then we post-process the coarse mask into Stage 1 proposals:

- connected components
- component-wise boxes
- optional box expansion / mask dilation
- one or more ROI candidates for Stage 2

So VoxTell is better viewed as:

- a **prompt-conditioned coarse localizer**
- or a **proposal generator**

not as the final answer by itself.

### Important implication

We should not treat the raw VoxTell mask as the final Stage 1 output without modification.

Instead, we should convert it into a more recall-oriented proposal representation, for example:

- coarse mask
- expanded box
- or `coarse mask + box`

The goal is:

- keep the true target inside the proposal
- while avoiding proposals that are unnecessarily huge

## Current preferred Stage 1 formulation

The current preferred Stage 1 formulation is:

- `CT + finding text -> high-recall coarse proposals`

In practical terms, a proposal means:

- a candidate target region
- an ROI candidate for Stage 2
- a region that says "look here more carefully"

Each proposal may be represented by:

- one coarse mask
- one expanded 3D box
- or both

The Stage 1 output may contain:

- one proposal
- or multiple proposals

depending on how many disconnected candidate regions are present.

## Relationship between Stage 1 and Stage 2

Stage 1 and Stage 2 should no longer be thought of as completely independent.

The current project idea is:

- Stage 1 generates coarse prompt-conditioned proposals
- Stage 2 refines each proposal by fine segmentation
- Stage 2 also acts as a **proposal verifier**

This verifier role is important because Stage 1 proposals may fail in two main ways.

### Failure type 1: ROI misses part of the lesion

This happens when:

- the Stage 1 box is too small
- the crop cuts off the lesion
- the target extends beyond the current ROI

Possible Stage 2 signals:

- predicted mask sticks to the patch boundary
- segmentation probability remains high near the ROI border
- prediction looks truncated rather than complete

Practical system action:

- enlarge the ROI
- rerun Stage 2 on the expanded proposal

### Failure type 2: ROI does not actually contain the target

This happens when:

- the Stage 1 proposal is a false positive
- the ROI is too far from the true lesion
- the region contains no meaningful target

Possible Stage 2 signals:

- almost empty predicted mask
- very low foreground confidence
- unstable or tiny meaningless prediction

Practical system action:

- reject this proposal
- or lower its priority

## Current system-level design idea

The current preferred system logic is:

- `CT + finding text`
- `-> Stage 1 coarse grounding / proposal generation`
- `-> one or more ROI proposals`
- `-> Stage 2 fine segmentation on each proposal`
- `-> Stage 2 confidence / boundary checks`
- `-> accept, reject, or expand-and-rerun`
- `-> final result merge / selection`

So this is no longer just:

- "coarse segmentation + fine segmentation"

It is closer to:

- **proposal generator + verifier + refiner**

## Current modeling conclusion

At the current stage, the team understanding is:

- Stage 2 is basically clear and already usable
- Stage 1 should focus on prompt-conditioned high-recall coarse localization
- VoxTell is currently the most realistic starting point
- Stage 1 output does not need to be limited to a single precise box
- Stage 2 should be designed to provide feedback on bad Stage 1 proposals

So the current implementation priority is:

- first build a usable `prompt -> coarse proposal` Stage 1
- then use Stage 2 to refine and verify those proposals
- only later consider whether a stricter text-conditioned 3D detector is worth building

## Practical summary

If we want the fastest path to a serious Stage 1:

- start from VoxTell

If we want the most faithful box-first formulation:

- start from a 3D detector base and add prompt conditioning

At the current stage, VoxTell is the most promising existing model discussed so far.

## 2026-04-25 50-CT experiment update

The current 50-CT two-stage run confirms the earlier design assumption:

- Stage 2 is useful when Stage 1 covers the lesion.
- Stage 2 cannot recover lesions outside the proposal ROI.
- Stage 1 high-recall proposal generation is the current bottleneck.

Key outputs:

- `outputs/two_stage_subset50_fixed_summary.json`
- `outputs/eval_two_stage_pipeline_subset50_fixed_full.json`
- `outputs/visualizations/`

Key metrics:

- prompt count: `202`
- Stage 1 non-empty masks: `174 / 202`
- proposal count before clustering: `721`
- proposal count after clustering: `578`
- Stage 1 average Dice: `0.2507`
- Stage 1 average Recall: `0.3584`
- proposal recall: `0.6337`
- best Stage 2 average Dice: `0.3189`
- best Stage 2 average Recall: `0.4820`

Important interpretation:

- `proposal hit` only means the proposal intersects GT.
- It does not guarantee that the ROI contains the full lesion.
- The next evaluation metric should include GT coverage ratio inside each proposal.

Current visualization command:

```powershell
C:\Users\Sunyucheng\anaconda3\envs\pytorch\python.exe scripts\visualize_three_cases.py --top-k 5
```

The visualization script now selects multiple representative cases from:

- `strong_improvement`
- `strong_degradation`
- `total_failure`
- `hit_but_stage2_poor`
- `best_stage2`

Recommended next Stage 1 work:

- prompt variants for each finding
- lesion-type routing before proposal generation
- adaptive ROI margins
- proposal GT coverage metrics
- expand-and-rerun based on Stage 2 verifier signals
