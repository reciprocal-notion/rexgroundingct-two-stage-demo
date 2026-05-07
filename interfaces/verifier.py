import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class VerifierResult:
    foreground_voxels: int
    foreground_ratio: float
    touches_border: bool
    num_components: int
    largest_component_ratio: float
    needs_expand_rerun: bool = False
    possible_overseg: bool = False
    overseg_ratio: float = 0.0


class Verifier:
    @staticmethod
    def compute_signals(mask: np.ndarray) -> VerifierResult:
        from scipy import ndimage
        
        foreground_voxels = int(mask.sum())
        total_voxels = int(mask.size)
        foreground_ratio = float(foreground_voxels / total_voxels) if total_voxels > 0 else 0.0
        
        structure = ndimage.generate_binary_structure(rank=3, connectivity=3)
        labeled, num_components = ndimage.label(mask.astype(bool), structure=structure)
        component_sizes = np.bincount(labeled.ravel())[1:]
        largest_component_ratio = 0.0
        if len(component_sizes) > 0 and foreground_voxels > 0:
            largest_component_ratio = float(component_sizes.max() / foreground_voxels)
        
        touches_border = bool(
            mask[0].any()
            or mask[-1].any()
            or mask[:, 0].any()
            or mask[:, -1].any()
            or mask[:, :, 0].any()
            or mask[:, :, -1].any()
        )
        
        return VerifierResult(
            foreground_voxels=foreground_voxels,
            foreground_ratio=foreground_ratio,
            touches_border=touches_border,
            num_components=num_components,
            largest_component_ratio=largest_component_ratio,
        )
    
    @staticmethod
    def should_rerun(result: VerifierResult, config: dict) -> bool:
        needs_expand = result.touches_border and config.get("needs_expand_rerun", True)
        possible_overseg = (
            result.foreground_ratio > config.get("possible_overseg_threshold", 0.7)
            and result.num_components == 1
            and result.largest_component_ratio > 0.95
        )
        return needs_expand or possible_overseg


class FeedbackPolicy:
    def __init__(self, expand_margin_xyz: tuple = (12, 12, 6), expand_patch_xyz: tuple = (128, 128, 64)):
        self.expand_margin_xyz = expand_margin_xyz
        self.expand_patch_xyz = expand_patch_xyz
    
    def evaluate(self, verifier_result: VerifierResult, stage1_voxel_count: int) -> dict:
        decision = {
            "use_original": True,
            "needs_expand_rerun": False,
            "possible_overseg_review": False,
            "reason": [],
        }
        
        if verifier_result.touches_border:
            decision["needs_expand_rerun"] = True
            decision["reason"].append("touches_border=True")
        
        if (
            verifier_result.foreground_ratio > 0.7
            and verifier_result.num_components == 1
            and verifier_result.largest_component_ratio > 0.95
            and stage1_voxel_count > 0
        ):
            expansion_ratio = verifier_result.foreground_voxels / stage1_voxel_count
            if expansion_ratio > 2.0:
                decision["possible_overseg_review"] = True
                decision["overseg_ratio"] = expansion_ratio
                decision["reason"].append(f"possible_overseg: expansion_ratio={expansion_ratio:.2f}")
        
        if decision["needs_expand_rerun"] or decision["possible_overseg_review"]:
            decision["use_original"] = False
        
        return decision
    
    def get_expanded_bbox(
        self,
        original_bbox: list[int],
        image_shape: tuple[int, int, int],
    ) -> list[int]:
        x1, y1, z1, x2, y2, z2 = original_bbox
        mx, my, mz = self.expand_margin_xyz
        return [
            max(0, x1 - mx),
            max(0, y1 - my),
            max(0, z1 - mz),
            min(image_shape[0], x2 + mx),
            min(image_shape[1], y2 + my),
            min(image_shape[2], z2 + mz),
        ]