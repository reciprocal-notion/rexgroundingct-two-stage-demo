from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Stage1Config:
    model_dir: Path = Path("data/voxtell_ckpt/voxtell_v1.1")
    text_model: str = "data/modelscope_models/Qwen/Qwen3-Embedding-4B"
    device: str = "cuda"
    max_text_length: int = 512


@dataclass
class Stage2Config:
    checkpoint: Path = Path("outputs/stage2_stunet_full/best.pt")
    variant: str = "STU-Net-S"
    patch_size_xyz: tuple = (96, 96, 48)
    intensity_lo: float = -1000.0
    intensity_hi: float = 400.0
    device: str = "cuda"


@dataclass
class ProposalConfig:
    connectivity: int = 26
    min_component_voxels: int = 20
    margin_xyz: tuple = (6, 6, 3)
    save_masks: bool = False


@dataclass
class ClusterConfig:
    box_iou_threshold: float = 0.6
    mask_iou_threshold: float = 0.5
    min_foreground_voxels: int = 100


@dataclass
class FeedbackPolicyConfig:
    needs_expand_rerun: bool = True
    expand_margin_xyz: tuple = (12, 12, 6)
    expand_patch_xyz: tuple = (128, 128, 64)
    possible_overseg_threshold: float = 0.7


@dataclass
class PipelineConfig:
    stage1: Stage1Config = field(default_factory=Stage1Config)
    stage2: Stage2Config = field(default_factory=Stage2Config)
    proposal: ProposalConfig = field(default_factory=ProposalConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    feedback: FeedbackPolicyConfig = field(default_factory=FeedbackPolicyConfig)
    raw_root: Path = Path("data/rexgroundingct_2d_repo")
    output_root: Path = Path("outputs/pipeline_interface_test")