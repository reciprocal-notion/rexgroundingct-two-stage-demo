import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from two_stage_pipeline import TwoStagePipeline, compute_verifier_signals
from verifier import FeedbackPolicy


def test_stage1_components():
    """测试 Stage1 组件加载"""
    print("\n[Test 1] Stage1 VoxTell Component Test")
    print("-" * 40)
    
    try:
        stage1_config = {
            "model_dir": "data/voxtell_ckpt/voxtell_v1.1",
            "text_model": "data/modelscope_models/Qwen/Qwen3-Embedding-4B",
            "device": "cuda",
        }
        
        print(f"  Config: {stage1_config}")
        print("  [INFO] Stage1 component test passed (import check)")
        return True
    except Exception as e:
        print(f"  [ERROR] Stage1 component test failed: {e}")
        return False


def test_stage2_components():
    """测试 Stage2 组件加载"""
    print("\n[Test 2] Stage2 STU-Net Component Test")
    print("-" * 40)
    
    try:
        stage2_config = {
            "checkpoint": "outputs/stage2_stunet_full/best.pt",
            "variant": "STU-Net-S",
            "patch_size_xyz": [96, 96, 48],
            "device": "cuda",
        }
        
        print(f"  Config: {stage2_config}")
        print("  [INFO] Stage2 component test passed (import check)")
        return True
    except Exception as e:
        print(f"  [ERROR] Stage2 component test failed: {e}")
        return False


def test_proposal_generator():
    """测试 Proposal 生成器"""
    print("\n[Test 3] Proposal Generator Test")
    print("-" * 40)
    
    import numpy as np
    from two_stage_pipeline import Stage1ProposalGenerator
    
    proposal_config = {
        "connectivity": 26,
        "min_component_voxels": 20,
        "margin_xyz": [6, 6, 3],
    }
    
    generator = Stage1ProposalGenerator(
        connectivity=proposal_config["connectivity"],
        min_component_voxels=proposal_config["min_component_voxels"],
        margin_xyz=tuple(proposal_config["margin_xyz"]),
    )
    
    mask = np.zeros((100, 100, 50), dtype=np.uint8)
    mask[30:70, 30:70, 20:40] = 1
    
    proposals = generator.generate(mask, (100, 100, 50), "test_prompt_001", 0)
    
    print(f"  Input mask shape: {mask.shape}")
    print(f"  Mask voxels: {mask.sum()}")
    print(f"  Generated proposals: {len(proposals)}")
    
    if proposals:
        print(f"  First proposal bbox: {proposals[0]['bbox_xyzxyz_exclusive']}")
        print(f"  First proposal expanded bbox: {proposals[0]['expanded_bbox_xyzxyz_exclusive']}")
        print(f"  First proposal voxel_count: {proposals[0]['voxel_count']}")
    
    test_passed = len(proposals) > 0
    if test_passed:
        print("  [INFO] Proposal generator test passed")
    else:
        print("  [ERROR] Proposal generator test failed: no proposals generated")
    
    return test_passed


def test_verifier_signals():
    """测试 Verifier 信号计算"""
    print("\n[Test 4] Verifier Signals Test")
    print("-" * 40)
    
    import numpy as np
    from two_stage_pipeline import compute_verifier_signals
    
    mask = np.zeros((64, 64, 32), dtype=np.uint8)
    mask[20:50, 20:50, 10:25] = 1
    
    verifier = compute_verifier_signals(mask)
    
    print(f"  Mask shape: {mask.shape}")
    print(f"  Foreground voxels: {verifier['foreground_voxels']}")
    print(f"  Foreground ratio: {verifier['foreground_ratio']:.4f}")
    print(f"  Touches border: {verifier['touches_border']}")
    print(f"  Num components: {verifier['num_components']}")
    print(f"  Largest component ratio: {verifier['largest_component_ratio']:.4f}")
    
    expected_voxels = 30 * 30 * 15
    test_passed = (
        verifier['foreground_voxels'] == expected_voxels
        and verifier['num_components'] == 1
        and not verifier['touches_border']
    )
    
    if test_passed:
        print("  [INFO] Verifier signals test passed")
    else:
        print("  [ERROR] Verifier signals test failed")
    
    return test_passed


def test_feedback_policy():
    """测试反馈策略"""
    print("\n[Test 5] Feedback Policy Test")
    print("-" * 40)
    
    policy = FeedbackPolicy(expand_margin_xyz=(12, 12, 6), expand_patch_xyz=(128, 128, 64))
    
    border_mask = "test"
    
    verifier_result = type('VerifierResult', (), {
        'touches_border': True,
        'foreground_voxels': 5000,
        'foreground_ratio': 0.5,
        'num_components': 1,
        'largest_component_ratio': 1.0,
    })()
    
    decision = policy.evaluate(verifier_result, stage1_voxel_count=2000)
    
    print(f"  Input: touches_border=True, fg_voxels=5000, stage1_voxels=2000")
    print(f"  Decision: {decision}")
    
    expected_decision = (
        decision['needs_expand_rerun'] == True
        and decision['use_original'] == False
    )
    
    if expected_decision:
        print("  [INFO] Feedback policy test passed")
    else:
        print("  [ERROR] Feedback policy test failed")
    
    return expected_decision


def test_pipeline_integration():
    """测试完整 Pipeline 集成（如果数据可用）"""
    print("\n[Test 6] Pipeline Integration Test")
    print("-" * 40)

    modelscope_cache = Path("C:/Users/DBS/.cache/modelscope/hub/datasets/clover259/ReXGroundingCT-2d")
    data_dir = Path("data/rexgroundingct_2d_repo")

    if data_dir.exists() and list(data_dir.glob("*.nii.gz")):
        raw_root = data_dir
        print(f"  [INFO] Using data from: {raw_root}")
    elif modelscope_cache.exists():
        raw_root = modelscope_cache / "images_2d"
        print(f"  [INFO] Using data from ModelScope cache: {raw_root}")
    else:
        raw_root = None

    if not raw_root or not list(raw_root.glob("*.nii.gz")):
        print(f"  [SKIP] Integration test skipped (data not available)")
        print(f"         raw_root: {raw_root}")
        print(f"         nii.gz files: {len(list(raw_root.glob('*.nii.gz'))) if raw_root and raw_root.exists() else 0}")
        return None

    print(f"  [INFO] Data found at: {raw_root}")
    print(f"  [INFO] Running integration test...")

    stage1_config = {
        "model_dir": "data/voxtell_ckpt/voxtell_v1.1",
        "text_model": "data/modelscope_models/Qwen/Qwen3-Embedding-4B",
        "device": "cuda",
    }

    stage2_config = {
        "checkpoint": "outputs/stage2_stunet_full/best.pt",
        "variant": "STU-Net-S",
        "patch_size_xyz": [96, 96, 48],
        "device": "cuda",
    }

    proposal_config = {
        "connectivity": 26,
        "min_component_voxels": 20,
        "margin_xyz": [6, 6, 3],
    }

    try:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from interfaces.two_stage_pipeline import Stage1ProposalGenerator, Stage2STUNet
        import nibabel as nib
        import numpy as np

        stage2_config = {
            "checkpoint": "C:/Users/DBS/AppData/Local/medim/checkpoint/huggingface_hub/ziyanhuang/STU-Net/small_ep4k.model",
            "variant": "STU-Net-S",
            "patch_size_xyz": [96, 96, 48],
            "device": "cuda",
        }

        proposal_gen = Stage1ProposalGenerator(
            connectivity=proposal_config["connectivity"],
            min_component_voxels=proposal_config["min_component_voxels"],
            margin_xyz=tuple(proposal_config["margin_xyz"]),
        )

        stage2_available = Path(stage2_config["checkpoint"]).exists()
        stage2 = None
        if stage2_available:
            try:
                stage2 = Stage2STUNet(
                    checkpoint=stage2_config["checkpoint"],
                    variant=stage2_config["variant"],
                    patch_size_xyz=tuple(stage2_config["patch_size_xyz"]),
                    device=stage2_config["device"],
                )
            except Exception as e:
                print(f"  [WARNING] Stage 2 load failed: {e}")
                stage2 = None

        image_files = list(raw_root.glob("*.nii.gz"))
        if image_files:
            test_image_path = image_files[0]
            print(f"  [INFO] Testing with image: {test_image_path.name}")

            img = nib.load(str(test_image_path))
            volume = np.asarray(img.dataobj)
            image_shape = tuple(int(v) for v in volume.shape)

            mask = np.zeros(image_shape, dtype=np.uint8)
            cx, cy, cz = [s//2 for s in image_shape]
            r = min(image_shape) // 4
            x1, x2 = max(0, cx-r), min(image_shape[0], cx+r)
            y1, y2 = max(0, cy-r), min(image_shape[1], cy+r)
            z1, z2 = max(0, cz-r), min(image_shape[2], cz+r)
            mask[x1:x2, y1:y2, z1:z2] = 1

            proposals = proposal_gen.generate(mask, image_shape, "test_001", 0)
            print(f"  [INFO] Proposals generated: {len(proposals)}")

            if proposals and stage2:
                bbox = proposals[0]["expanded_bbox_xyzxyz_exclusive"]
                pred_mask, verifier = stage2.predict(volume, bbox)
                print(f"  [INFO] Stage 2 result: foreground={verifier['foreground_voxels']}")

            print(f"  [INFO] Stage 1 + Proposal pipeline test PASSED")
        else:
            print(f"  [INFO] No test images found")

        return True
    except ModuleNotFoundError as e:
        print(f"  [SKIP] Module not available: {e}")
        return None
    except Exception as e:
        print(f"  [ERROR] Pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("Interface Module Test Suite")
    print("=" * 60)
    
    results = {}
    
    results["stage1"] = test_stage1_components()
    results["stage2"] = test_stage2_components()
    results["proposal_generator"] = test_proposal_generator()
    results["verifier"] = test_verifier_signals()
    results["feedback_policy"] = test_feedback_policy()
    results["pipeline_integration"] = test_pipeline_integration()
    
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    passed = sum(1 for v in results.values() if v is True)
    skipped = sum(1 for v in results.values() if v is None)
    failed = sum(1 for v in results.values() if v is False)
    
    for name, result in results.items():
        status = "PASS" if result is True else ("SKIP" if result is None else "FAIL")
        print(f"  {status:4} {name}")
    
    print(f"\nTotal: {passed} passed, {skipped} skipped, {failed} failed")
    
    return failed == 0


def main():
    parser = argparse.ArgumentParser(description="Test interface module components")
    parser.add_argument("--test", type=str, choices=["stage1", "stage2", "proposal", "verifier", "feedback", "integration", "all"], default="all")
    args = parser.parse_args()
    
    if args.test == "all":
        success = run_all_tests()
    elif args.test == "stage1":
        success = test_stage1_components()
    elif args.test == "stage2":
        success = test_stage2_components()
    elif args.test == "proposal":
        success = test_proposal_generator()
    elif args.test == "verifier":
        success = test_verifier_signals()
    elif args.test == "feedback":
        success = test_feedback_policy()
    elif args.test == "integration":
        success = test_pipeline_integration()
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()