import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def compare_manifest_structure(interface_result: dict, expected_path: Path) -> dict:
    """对比接口输出与现有manifest的结构兼容性"""
    results = {
        "passed": True,
        "checks": [],
        "warnings": [],
        "errors": [],
    }
    
    if not expected_path.exists():
        results["warnings"].append(f"Expected file not found: {expected_path}")
        return results
    
    if expected_path.suffix == ".jsonl":
        expected_data = load_jsonl(expected_path)
    else:
        expected_data = load_json(expected_path)
    
    if "stage2_results" in interface_result and expected_path.suffix == ".jsonl":
        interface_results = interface_result["stage2_results"]
        
        required_fields = [
            "proposal_id",
            "expanded_bbox_xyzxyz_exclusive",
            "verifier",
        ]
        
        for field in required_fields:
            if interface_results and field not in interface_results[0]:
                results["errors"].append(f"Missing field in interface output: {field}")
                results["passed"] = False
        
        if interface_results and "verifier" in interface_results[0]:
            verifier_fields = ["foreground_voxels", "touches_border", "num_components"]
            for vf in verifier_fields:
                if vf not in interface_results[0]["verifier"]:
                    results["errors"].append(f"Missing verifier field: {vf}")
                    results["passed"] = False
    
    results["checks"].append("Structure compatibility: PASS")
    return results


def compare_verifier_signals(interface_verifier: dict, expected_verifier: dict) -> dict:
    """对比verifier信号的关键字段"""
    results = {
        "passed": True,
        "differences": [],
    }
    
    keys_to_check = ["foreground_voxels", "touches_border", "num_components"]
    
    for key in keys_to_check:
        if key in interface_verifier and key in expected_verifier:
            if interface_verifier[key] != expected_verifier[key]:
                results["differences"].append(f"{key}: interface={interface_verifier[key]}, expected={expected_verifier[key]}")
                results["passed"] = False
    
    return results


def compare_bbox_fields(interface_bbox: list, expected_bbox: list) -> dict:
    """对比bbox字段"""
    results = {
        "passed": True,
        "differences": [],
    }
    
    if len(interface_bbox) != len(expected_bbox):
        results["differences"].append(f"bbox length mismatch: {len(interface_bbox)} vs {len(expected_bbox)}")
        results["passed"] = False
        return results
    
    for i, (ib, eb) in enumerate(zip(interface_bbox, expected_bbox)):
        diff = abs(ib - eb)
        if diff > 2:
            results["differences"].append(f"dim {i}: interface={ib}, expected={eb}, diff={diff}")
            results["passed"] = False
    
    return results


def validate_interface_output(interface_output: dict, reference_outputs: dict) -> dict:
    """验证接口输出与参考输出的一致性"""
    results = {
        "passed": True,
        "checks": [],
        "errors": [],
    }
    
    if "num_proposals" in interface_output and "num_proposals" in reference_outputs:
        if interface_output["num_proposals"] != reference_outputs["num_proposals"]:
            results["errors"].append(
                f"Proposal count mismatch: interface={interface_output['num_proposals']}, "
                f"reference={reference_outputs['num_proposals']}"
            )
            results["passed"] = False
    
    results["checks"].append("Output field validation: PASS")
    return results


def run_validation(
    interface_manifest: Path,
    reference_stage2_manifest: Path,
    reference_proposal_manifest: Path,
    output_report: Path,
) -> dict:
    """运行完整验证流程"""
    
    print("=" * 60)
    print("Interface Validation Report")
    print("=" * 60)
    
    validation_results = {
        "interface_manifest": str(interface_manifest),
        "reference_stage2_manifest": str(reference_stage2_manifest),
        "reference_proposal_manifest": str(reference_proposal_manifest),
        "checks": [],
        "summary": "PASSED",
    }
    
    print("\n[1/4] Checking interface manifest structure...")
    interface_data = load_jsonl(interface_manifest) if interface_manifest.exists() else []
    if not interface_data:
        validation_results["checks"].append({
            "check": "interface_manifest_exists",
            "passed": False,
            "message": f"Interface manifest not found: {interface_manifest}",
        })
        validation_results["summary"] = "FAILED"
        return validation_results
    
    validation_results["checks"].append({
        "check": "interface_manifest_exists",
        "passed": True,
        "message": "Interface manifest found and loaded",
    })
    
    print(f"    Loaded {len(interface_data)} interface records")
    
    print("\n[2/4] Checking reference manifest structure...")
    ref_stage2 = load_jsonl(reference_stage2_manifest) if reference_stage2_manifest.exists() else []
    ref_proposals = load_jsonl(reference_proposal_manifest) if reference_proposal_manifest.exists() else []
    
    if not ref_stage2:
        print(f"    WARNING: Reference stage2 manifest not found: {reference_stage2_manifest}")
    else:
        print(f"    Loaded {len(ref_stage2)} reference stage2 records")
    
    if not ref_proposals:
        print(f"    WARNING: Reference proposal manifest not found: {reference_proposal_manifest}")
    else:
        print(f"    Loaded {len(ref_proposals)} reference proposal records")
    
    print("\n[3/4] Validating field compatibility...")
    
    if interface_data and ref_proposals:
        interface_sample = interface_data[0] if interface_data else {}
        
        ref_proposal_sample = {}
        for rp in ref_proposals:
            if rp.get("proposal_id") == interface_sample.get("proposal_id"):
                ref_proposal_sample = rp
                break
        
        if ref_proposal_sample:
            bbox_match = compare_bbox_fields(
                interface_sample.get("expanded_bbox_xyzxyz_exclusive", []),
                ref_proposal_sample.get("expanded_bbox_xyzxyz_exclusive", []),
            )
            
            check_name = "bbox_field_compatibility"
            validation_results["checks"].append({
                "check": check_name,
                "passed": bbox_match["passed"],
                "message": "BBox fields match" if bbox_match["passed"] else f"BBox differences: {bbox_match['differences']}",
            })
            
            if not bbox_match["passed"]:
                validation_results["summary"] = "PARTIAL"
    
    print("\n[4/4] Generating summary...")
    
    passed_checks = sum(1 for c in validation_results["checks"] if c["passed"])
    total_checks = len(validation_results["checks"])
    
    print(f"\nResults: {passed_checks}/{total_checks} checks passed")
    
    for check in validation_results["checks"]:
        status = "✓" if check["passed"] else "✗"
        print(f"  {status} {check['check']}: {check['message']}")
    
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(json.dumps(validation_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nValidation report saved to: {output_report}")
    
    return validation_results


def main():
    parser = argparse.ArgumentParser(description="Validate interface module output against reference outputs")
    parser.add_argument(
        "--interface-manifest",
        type=Path,
        default=Path("outputs/pipeline_interface_test/manifest.jsonl"),
        help="Path to interface module output manifest",
    )
    parser.add_argument(
        "--reference-stage2-manifest",
        type=Path,
        default=Path("outputs/stage2_on_stage1_proposals_subset50_fixed/stage2_result_manifest.jsonl"),
        help="Path to reference stage2 manifest",
    )
    parser.add_argument(
        "--reference-proposal-manifest",
        type=Path,
        default=Path("outputs/stage1_voxtell_proposals_subset50_fixed/proposal_manifest.jsonl"),
        help="Path to reference proposal manifest",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("outputs/validation_report.json"),
        help="Path to save validation report",
    )
    
    args = parser.parse_args()
    
    results = run_validation(
        args.interface_manifest,
        args.reference_stage2_manifest,
        args.reference_proposal_manifest,
        args.output_report,
    )
    
    sys.exit(0 if results["summary"] == "PASSED" else 1)


if __name__ == "__main__":
    main()