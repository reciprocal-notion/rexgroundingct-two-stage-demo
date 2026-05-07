import sys
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage


def _setup_voxtell_path():
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    
    potential_paths = [
        project_root / "third_party" / "voxtell_pkg" / "voxtell_wheel",
        Path("C:/Users/DBS/.cache/modelscope/hub/datasets/clover259/ReXGroundingCT-2d/third_party/voxtell_pkg/voxtell_wheel"),
    ]
    
    for voxtell_path in potential_paths:
        if voxtell_path.exists() and str(voxtell_path) not in sys.path:
            sys.path.insert(0, str(voxtell_path.resolve()))
            break

_setup_voxtell_path()


class Stage1VoxTell:
    def __init__(self, model_dir: str, text_model: str, device: str = "cuda"):
        from voxtell.inference.predictor import VoxTellPredictor
        from voxtell.utils.text_embedding import last_token_pool, wrap_with_instruction
        
        self.VoxTellPredictor = VoxTellPredictor
        self.last_token_pool = last_token_pool
        self.wrap_with_instruction = wrap_with_instruction
        
        self.predictor = VoxTellPredictor(
            model_dir=model_dir,
            device=torch.device(device if torch.cuda.is_available() else "cpu"),
            text_encoding_model=text_model,
        )
    
    def predict(self, image_path: str, prompts: list[str]) -> list[np.ndarray]:
        from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
        
        reader = NibabelIOWithReorient()
        img, props = reader.read_images([str(image_path)])
        return self.predictor.predict_single_image(img, prompts)


class Stage1ProposalGenerator:
    def __init__(
        self,
        connectivity: int = 26,
        min_component_voxels: int = 20,
        margin_xyz: tuple = (6, 6, 3),
    ):
        self.connectivity = connectivity
        self.min_voxels = min_component_voxels
        self.margin_xyz = margin_xyz
    
    def generate(
        self,
        mask_xyz: np.ndarray,
        image_shape_xyz: tuple,
        prompt_id: str,
        proposal_index: int,
    ) -> list[dict]:
        proposals = []
        nd_conn = 1 if self.connectivity == 6 else 3
        structure = ndimage.generate_binary_structure(rank=3, connectivity=nd_conn)
        labeled, num_components = ndimage.label(mask_xyz.astype(bool), structure=structure)
        
        if num_components == 0:
            return proposals
        
        voxel_counts = np.bincount(labeled.ravel())
        component_slices = ndimage.find_objects(labeled)
        
        for component_idx in range(1, num_components + 1):
            voxel_count = int(voxel_counts[component_idx])
            if voxel_count < self.min_voxels:
                continue
            
            component_slice = component_slices[component_idx - 1]
            if component_slice is None:
                continue
            
            bbox = []
            bbox.extend(int(axis_slice.start) for axis_slice in component_slice)
            bbox.extend(int(axis_slice.stop) for axis_slice in component_slice)
            
            expanded_bbox = self._expand_bbox(bbox, image_shape_xyz)
            mins = np.array(bbox[:3], dtype=np.int64)
            maxs_exclusive = np.array(bbox[3:], dtype=np.int64)
            bbox_size = (maxs_exclusive - mins).tolist()
            center = ((mins + maxs_exclusive - 1) / 2.0).tolist()
            
            proposals.append({
                "proposal_id": f"{prompt_id}_prop_{proposal_index:03d}",
                "prompt_id": prompt_id,
                "component_index": proposal_index,
                "voxel_count": voxel_count,
                "bbox_xyzxyz_exclusive": bbox,
                "expanded_bbox_xyzxyz_exclusive": expanded_bbox,
                "bbox_size_xyz": bbox_size,
                "center_xyz": center,
                "connectivity": self.connectivity,
            })
            proposal_index += 1
        
        return proposals
    
    def _expand_bbox(
        self,
        bbox: list[int],
        image_shape: tuple[int, int, int],
    ) -> list[int]:
        x1, y1, z1, x2, y2, z2 = bbox
        mx, my, mz = self.margin_xyz
        return [
            max(0, x1 - mx),
            max(0, y1 - my),
            max(0, z1 - mz),
            min(image_shape[0], x2 + mx),
            min(image_shape[1], y2 + my),
            min(image_shape[2], z2 + mz),
        ]


class Stage2STUNet:
    def __init__(
        self,
        checkpoint: str,
        variant: str = "STU-Net-S",
        patch_size_xyz: tuple = (96, 96, 48),
        intensity_lo: float = -1000.0,
        intensity_hi: float = 400.0,
        device: str = "cuda",
    ):
        import os
        import medim
        from medim.models import create_stunet_small, create_stunet_large

        os.environ["MEDIM_CKPT_DIR"] = str(Path(checkpoint).parent.parent / "data/medim_ckpt")
        Path(os.environ["MEDIM_CKPT_DIR"]).mkdir(parents=True, exist_ok=True)

        medim.create_model(variant, dataset="TotalSegmentator")

        if "S" in variant or "small" in variant.lower():
            self.model = create_stunet_small(pretrained=False, num_classes=2)
        elif "B" in variant or "large" in variant.lower():
            self.model = create_stunet_large(pretrained=False, num_classes=2)
        else:
            self.model = create_stunet_small(pretrained=False, num_classes=2)

        try:
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        except:
            ckpt = torch.load(checkpoint, map_location="cpu")
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model = self.model.to(device)
        self.model.eval()
        self.patch_size_xyz = patch_size_xyz
        self.intensity_lo = intensity_lo
        self.intensity_hi = intensity_hi
        self.device = device
    
    def _clip_normalize(self, volume: np.ndarray) -> np.ndarray:
        volume = volume.astype(np.float32, copy=False)
        volume = np.clip(volume, self.intensity_lo, self.intensity_hi)
        mean = float(volume.mean())
        std = float(volume.std())
        volume = volume - mean
        if std > 0:
            volume = volume / std
        return volume
    
    def _center_crop_or_pad(
        self,
        volume: np.ndarray,
        target_xyz: tuple[int, int, int],
        pad_value: float = 0.0,
    ) -> tuple[np.ndarray, dict]:
        tx, ty, tz = target_xyz
        out = np.full((tx, ty, tz), pad_value, dtype=volume.dtype)
        
        sx = min(tx, volume.shape[0])
        sy = min(ty, volume.shape[1])
        sz = min(tz, volume.shape[2])
        
        src_x1 = max(0, (volume.shape[0] - sx) // 2)
        src_y1 = max(0, (volume.shape[1] - sy) // 2)
        src_z1 = max(0, (volume.shape[2] - sz) // 2)
        src_x2 = src_x1 + sx
        src_y2 = src_y1 + sy
        src_z2 = src_z1 + sz
        
        dst_x1 = max(0, (tx - sx) // 2)
        dst_y1 = max(0, (ty - sy) // 2)
        dst_z1 = max(0, (tz - sz) // 2)
        dst_x2 = dst_x1 + sx
        dst_y2 = dst_y1 + sy
        dst_z2 = dst_z1 + sz
        
        out[dst_x1:dst_x2, dst_y1:dst_y2, dst_z1:dst_z2] = volume[src_x1:src_x2, src_y1:src_y2, src_z1:src_z2]
        meta = {
            "src_bounds_xyzxyz": [src_x1, src_y1, src_z1, src_x2, src_y2, src_z2],
            "dst_bounds_xyzxyz": [dst_x1, dst_y1, dst_z1, dst_x2, dst_y2, dst_z2],
            "input_shape_xyz": list(volume.shape),
            "target_shape_xyz": list(target_xyz),
        }
        return out, meta
    
    def _unpad_or_uncrop(self, pred_patch_xyz: np.ndarray, meta: dict) -> np.ndarray:
        input_shape_xyz = tuple(meta["input_shape_xyz"])
        out = np.zeros(input_shape_xyz, dtype=pred_patch_xyz.dtype)
        
        src_x1, src_y1, src_z1, src_x2, src_y2, src_z2 = meta["src_bounds_xyzxyz"]
        dst_x1, dst_y1, dst_z1, dst_x2, dst_y2, dst_z2 = meta["dst_bounds_xyzxyz"]
        
        out[src_x1:src_x2, src_y1:src_y2, src_z1:src_z2] = pred_patch_xyz[dst_x1:dst_x2, dst_y1:dst_y2, dst_z1:dst_z2]
        return out
    
    @torch.inference_mode()
    def predict(self, volume: np.ndarray, roi_bbox: list[int]) -> tuple[np.ndarray, dict]:
        x1, y1, z1, x2, y2, z2 = roi_bbox
        roi_xyz = volume[x1:x2, y1:y2, z1:z2]
        roi_norm = self._clip_normalize(roi_xyz)
        
        patch_xyz, patch_meta = self._center_crop_or_pad(roi_norm, self.patch_size_xyz, pad_value=0.0)
        patch_zyx = np.transpose(patch_xyz, (2, 1, 0))
        x = torch.from_numpy(patch_zyx[None, None, ...].copy()).float().to(self.device)
        
        with torch.autocast(device_type=self.device.type if hasattr(self.device, 'type') else "cuda", dtype=torch.float16, enabled=(self.device == "cuda" or "cuda" in str(self.device))):
            logits = self.model(x)
        
        pred_zyx = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        pred_patch_xyz = np.transpose(pred_zyx, (2, 1, 0))
        pred_roi_xyz = self._unpad_or_uncrop(pred_patch_xyz, patch_meta)
        
        pred_full_xyz = np.zeros_like(volume, dtype=np.uint8)
        pred_full_xyz[x1:x2, y1:y2, z1:z2] = pred_roi_xyz
        
        verifier = compute_verifier_signals(pred_roi_xyz)
        
        return pred_full_xyz, verifier


def compute_verifier_signals(mask_zyx: np.ndarray) -> dict:
    foreground_voxels = int(mask_zyx.sum())
    total_voxels = int(mask_zyx.size)
    foreground_ratio = float(foreground_voxels / total_voxels) if total_voxels > 0 else 0.0
    
    structure = ndimage.generate_binary_structure(rank=3, connectivity=3)
    labeled, num_components = ndimage.label(mask_zyx.astype(bool), structure=structure)
    component_sizes = np.bincount(labeled.ravel())[1:]
    largest_component_ratio = 0.0
    if len(component_sizes) > 0:
        largest_component_ratio = float(component_sizes.max() / foreground_voxels) if foreground_voxels > 0 else 0.0
    
    touches_border = bool(
        mask_zyx[0].any()
        or mask_zyx[-1].any()
        or mask_zyx[:, 0].any()
        or mask_zyx[:, -1].any()
        or mask_zyx[:, :, 0].any()
        or mask_zyx[:, :, -1].any()
    )
    
    return {
        "foreground_voxels": foreground_voxels,
        "foreground_ratio": foreground_ratio,
        "touches_border": touches_border,
        "num_components": int(num_components),
        "largest_component_ratio": largest_component_ratio,
    }


class TwoStagePipeline:
    def __init__(
        self,
        stage1_config: dict,
        stage2_config: dict,
        proposal_config: dict,
        raw_root: str,
    ):
        self.stage1 = Stage1VoxTell(
            model_dir=stage1_config["model_dir"],
            text_model=stage1_config["text_model"],
            device=stage1_config.get("device", "cuda"),
        )
        self.stage2 = Stage2STUNet(
            checkpoint=stage2_config["checkpoint"],
            variant=stage2_config.get("variant", "STU-Net-S"),
            patch_size_xyz=tuple(stage2_config.get("patch_size_xyz", [96, 96, 48])),
            intensity_lo=stage2_config.get("intensity_lo", -1000.0),
            intensity_hi=stage2_config.get("intensity_hi", 400.0),
            device=stage2_config.get("device", "cuda"),
        )
        self.proposal_gen = Stage1ProposalGenerator(
            connectivity=proposal_config.get("connectivity", 26),
            min_component_voxels=proposal_config.get("min_component_voxels", 20),
            margin_xyz=tuple(proposal_config.get("margin_xyz", [6, 6, 3])),
        )
        self.raw_root = Path(raw_root)
    
    def run_single(
        self,
        image_path: Path,
        prompts: list[str],
        prompt_ids: list[str],
    ) -> dict:
        stage1_masks = self.stage1.predict(str(image_path), prompts)
        image_nifti = nib.load(str(image_path))
        volume_xyz = np.asarray(image_nifti.dataobj)
        image_shape_xyz = tuple(int(v) for v in volume_xyz.shape)
        
        all_proposals = []
        all_stage2_results = []
        
        for prompt_idx, (mask_xyz, prompt_id) in enumerate(zip(stage1_masks, prompt_ids)):
            proposals = self.proposal_gen.generate(
                mask_xyz,
                image_shape_xyz,
                prompt_id=prompt_id,
                proposal_index=0,
            )
            
            for prop_idx, proposal in enumerate(proposals):
                pred_mask, verifier = self.stage2.predict(volume_xyz, proposal["expanded_bbox_xyzxyz_exclusive"])
                
                stage2_result = {
                    "proposal_id": proposal["proposal_id"],
                    "prompt": prompts[prompt_idx],
                    "source_prediction_id": prompt_id,
                    "expanded_bbox_xyzxyz_exclusive": proposal["expanded_bbox_xyzxyz_exclusive"],
                    "verifier": verifier,
                    "proposal_score": proposal["voxel_count"],
                }
                all_stage2_results.append(stage2_result)
                proposal["stage2_result"] = stage2_result
                all_proposals.append(proposal)
        
        return {
            "image_path": str(image_path),
            "image_shape_xyz": image_shape_xyz,
            "num_prompts": len(prompts),
            "num_proposals": len(all_proposals),
            "proposals": all_proposals,
            "stage2_results": all_stage2_results,
        }
    
    def run_batch(self, manifest_path: Path, limit: Optional[int] = None) -> list[dict]:
        import json
        rows = []
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        
        if limit:
            rows = rows[:limit]
        
        grouped = {}
        for row in rows:
            grouped.setdefault(row["image"], []).append(row)
        
        results = []
        for image_path_str, case_rows in grouped.items():
            image_path = self.raw_root / image_path_str
            if not image_path.exists():
                print(f"Warning: image not found: {image_path}")
                continue
            
            prompts = [r["prompt"] for r in case_rows]
            prompt_ids = [r["id"] for r in case_rows]
            
            result = self.run_single(image_path, prompts, prompt_ids)
            results.append(result)
        
        return results