# Two-Stage Pipeline Interface Module

This document describes the two-stage medical image segmentation interface module under `interfaces/`, which connects VoxTell (Stage 1) and STU-Net (Stage 2).

---

## Directory Structure

```
interfaces/
├── __init__.py              # Module exports
├── configs.py               # Configuration classes
├── two_stage_pipeline.py    # Core pipeline classes
├── verifier.py              # Verifier and feedback policy
├── test_interface.py        # Unit test script
├── validate_interface.py    # Interface validation script
├── README_CN.md             # Chinese documentation
└── README_EN.md            # English Documentation
```

---

## Module Description

### 1. configs.py - Configuration Classes

| Config Class | Description |
|--------------|-------------|
| `Stage1Config` | VoxTell model config (model path, text encoder, device) |
| `Stage2Config` | STU-Net model config (checkpoint path, variant, patch size) |
| `ProposalConfig` | Proposal generation config (connectivity, min voxels, margin) |
| `FeedbackPolicyConfig` | Feedback policy config |

### 2. two_stage_pipeline.py - Core Pipeline

| Class | Description |
|-------|-------------|
| `Stage1VoxTell` | Stage 1 inference: text prompt → VoxTell → binary mask |
| `Stage1ProposalGenerator` | Proposal generation: mask → connected components → ROI bboxes |
| `Stage2STUNet` | Stage 2 inference: ROI patch → STU-Net → refined mask |
| `TwoStagePipeline` | Complete pipeline: Stage 1 → Proposal → Stage 2 |

### 3. verifier.py - Verification & Feedback

| Class | Description |
|-------|-------------|
| `Verifier` | Compute verifier signals (foreground voxels, border contact, components) |
| `FeedbackPolicy` | Decide whether to expand ROI and rerun |

---

## Stage 1 to Stage 2 Connection Logic

```
Input: CT image + text prompts
         │
         ▼
┌─────────────────────────────────────┐
│  Stage 1: VoxTell                    │
│  - Text encoding: Qwen3-Embedding-4B │
│  - Output: binary segmentation mask  │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Proposal Generator                  │
│  - Connected component labeling      │
│    (connectivity=26)                 │
│  - Filter small components          │
│    (min_voxels=20)                   │
│  - Expand bboxes (margin=6,6,3)      │
│  - Output: proposal_manifest         │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Stage 2: STU-Net-S                  │
│  - Crop ROI patch                   │
│  - Intensity clip + normalization    │
│    (-1000~400 HU)                    │
│  - Inference → refined mask          │
│  - Output: stage2_result_manifest   │
└─────────────────────────────────────┘
```

---

## Environment Setup

### Dependencies

```powershell
pip install torch numpy scipy nibabel medim modelscope matplotlib tqdm
```

### Data Preparation

```powershell
# Download CT images
python scripts/download_stage1_subset_images.py --manifest data/rexgroundingct_stage1_subset/manifest_stage1_subset_50images.jsonl

# Download STU-Net weights
python scripts/download_stunet_weights.py --variant STU-Net-S
```

### Directory Structure

```
data/
├── rexgroundingct_2d_repo/           # CT images
├── voxtell_ckpt/voxtell_v1.1/         # VoxTell weights
├── medim_ckpt/                        # STU-Net weights
└── modelscope_models/Qwen/Qwen3-Embedding-4B/  # Text encoder
```

---

## Usage

### Quick Test (no model weights required)

```powershell
python interfaces/test_interface.py --test all
```

### Unit Test Details

```powershell
# Test individual components
python interfaces/test_interface.py --test proposal   # Proposal generator
python interfaces/test_interface.py --test verifier    # Verifier signals
python interfaces/test_interface.py --test feedback    # Feedback policy
```

### Complete Pipeline Usage

```python
from pathlib import Path
from interfaces import TwoStagePipeline

pipeline = TwoStagePipeline(
    stage1_config={
        "model_dir": "data/voxtell_ckpt/voxtell_v1.1",
        "text_model": "data/modelscope_models/Qwen/Qwen3-Embedding-4B",
        "device": "cuda",
    },
    stage2_config={
        "checkpoint": "outputs/stage2_stunet_full/best.pt",
        "variant": "STU-Net-S",
        "patch_size_xyz": [96, 96, 48],
        "device": "cuda",
    },
    proposal_config={
        "connectivity": 26,
        "min_component_voxels": 20,
        "margin_xyz": [6, 6, 3],
    },
    raw_root="data/rexgroundingct_2d_repo",
)

result = pipeline.run_single(
    image_path=Path("data/rexgroundingct_2d_repo/case_001.nii.gz"),
    prompts=["lung nodule", "mass consolidation"],
    prompt_ids=["prompt_001", "prompt_002"],
)

print(f"Image: {result['image_path']}")
print(f"Num proposals: {result['num_proposals']}")
print(f"Stage 2 results: {len(result['stage2_results'])}")
```

### Batch Processing

```python
results = pipeline.run_batch(
    manifest_path=Path("data/rexgroundingct_stage1_subset/manifest_stage1_subset_50images.jsonl"),
    limit=5,
)
```

---

## Validation Methods

### 1. Structure Validation

Compare interface output with existing manifests in `outputs/`:

```powershell
python interfaces/validate_interface.py \
    --interface-manifest outputs/pipeline_interface_test/manifest.jsonl \
    --reference-stage2-manifest outputs/stage2_on_stage1_proposals_subset50_fixed/stage2_result_manifest.jsonl \
    --reference-proposal-manifest outputs/stage1_voxtell_proposals_subset50_fixed/proposal_manifest.jsonl
```

### 2. Available Reference Outputs

Use existing outputs in `outputs/` for validation:

| Reference File | Description |
|----------------|-------------|
| `outputs/stage1_voxtell_proposals_subset50_fixed/proposal_manifest.jsonl` | Proposal list |
| `outputs/stage2_on_stage1_proposals_subset50_fixed/stage2_result_manifest.jsonl` | Stage 2 results |
| `outputs/two_stage_subset50_fixed_summary.json` | End-to-end metrics |

### 3. Validation Checklist

Verify interface output compatibility with existing outputs:

- [ ] `proposal_id` field format matches
- [ ] `expanded_bbox_xyzxyz_exclusive` field range is correct
- [ ] `verifier` signal fields are complete (`foreground_voxels`, `touches_border`, `num_components`)
- [ ] Proposal count matches reference

---

## FAQ

### Q: Error `ModuleNotFoundError: No module named 'voxtell'`

Ensure VoxTell path is added to `sys.path`:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path("third_party/voxtell_pkg/voxtell_wheel").resolve()))
```

### Q: Error `FileNotFoundError: model checkpoint not found`

Download model weights first:

```powershell
python scripts/download_stunet_weights.py
python scripts/download_voxtell_checkpoint.py
```

### Q: How to change patch size?

Modify in `Stage2Config`:

```python
stage2_config = {
    "checkpoint": "...",
    "patch_size_xyz": [128, 128, 64],  # Increase patch size
}
```

---

## Extending Development

### Add New Feedback Policy

Inherit `FeedbackPolicy` class in `verifier.py`:

```python
class CustomFeedbackPolicy(FeedbackPolicy):
    def evaluate(self, verifier_result, stage1_voxel_count):
        # Custom decision logic
        pass
```

### Add New Post-Processing

Add post-processing steps in `TwoStagePipeline.run_single()` method.

---

## Contact

For questions, refer to the original implementations in `scripts/` directory for comparison.