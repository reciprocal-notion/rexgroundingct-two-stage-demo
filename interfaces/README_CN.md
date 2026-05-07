# Two-Stage Pipeline 接口模块

本文档介绍 `interfaces/` 目录下的两阶段医学影像分割接口模块，用于实现 VoxTell (Stage 1) 和 STU-Net (Stage 2) 的连接。

---

## 目录结构

```
interfaces/
├── __init__.py              # 模块导出
├── configs.py               # 配置类定义
├── two_stage_pipeline.py    # 核心管道类
├── verifier.py              # 验证器和反馈策略
├── test_interface.py        # 单元测试脚本
├── validate_interface.py    # 接口验证脚本
├── README_CN.md             # 中文说明文档
└── README_EN.md             # English Documentation
```

---

## 模块说明

### 1. configs.py - 配置类

| 配置类 | 说明 |
|-------|------|
| `Stage1Config` | VoxTell 模型配置（模型路径、文本编码器、设备） |
| `Stage2Config` | STU-Net 模型配置（权重路径、变体、patch大小） |
| `ProposalConfig` | Proposal 生成配置（连通性、最小体素、边距） |
| `FeedbackPolicyConfig` | 反馈策略配置 |

### 2. two_stage_pipeline.py - 核心管道

| 类 | 说明 |
|----|------|
| `Stage1VoxTell` | Stage 1 推理：文本提示 → VoxTell → 二值掩码 |
| `Stage1ProposalGenerator` | Proposal 生成：掩码 → 连通组件 → ROI 边界框 |
| `Stage2STUNet` | Stage 2 推理：ROI patch → STU-Net → 精细掩码 |
| `TwoStagePipeline` | 完整管道：串联 Stage 1 → Proposal → Stage 2 |

### 3. verifier.py - 验证与反馈

| 类 | 说明 |
|----|------|
| `Verifier` | 计算 verifier 信号（前景体素、边界接触、连通组件数） |
| `FeedbackPolicy` | 决定是否需要扩展 ROI 重新推理 |

---

## Stage 1 与 Stage 2 的连接逻辑

```
输入: CT图像 + 文本提示词
         │
         ▼
┌─────────────────────────────────────┐
│  Stage 1: VoxTell                    │
│  - 文本编码: Qwen3-Embedding-4B      │
│  - 输出: 二值分割掩码                │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Proposal Generator                  │
│  - 连通组件标记 (connectivity=26)    │
│  - 过滤小组件 (min_voxels=20)        │
│  - 扩展边界框 (margin=6,6,3)         │
│  - 输出: proposal_manifest           │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Stage 2: STU-Net-S                  │
│  - 裁剪 ROI patch                   │
│  - 强度裁剪 + 标准化 (-1000~400 HU)  │
│  - 推理 → 精细掩码                   │
│  - 输出: stage2_result_manifest      │
└─────────────────────────────────────┘
```

---

## 环境准备

### 依赖安装

```powershell
pip install torch numpy scipy nibabel medim modelscope matplotlib tqdm
```

### 数据准备

```powershell
# 下载 CT 图像
python scripts/download_stage1_subset_images.py --manifest data/rexgroundingct_stage1_subset/manifest_stage1_subset_50images.jsonl

# 下载 STU-Net 权重
python scripts/download_stunet_weights.py --variant STU-Net-S
```

### 目录结构

```
data/
├── rexgroundingct_2d_repo/           # CT 图像
├── voxtell_ckpt/voxtell_v1.1/         # VoxTell 权重
├── medim_ckpt/                        # STU-Net 权重
└── modelscope_models/Qwen/Qwen3-Embedding-4B/  # 文本编码器
```

---

## 使用方法

### 快速测试（不需要模型权重）

```powershell
python interfaces/test_interface.py --test all
```

### 单元测试详情

```powershell
# 测试各个组件
python interfaces/test_interface.py --test proposal   # Proposal 生成器
python interfaces/test_interface.py --test verifier    # Verifier 信号
python interfaces/test_interface.py --test feedback    # 反馈策略
```

### 完整 Pipeline 调用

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

print(f"图像: {result['image_path']}")
print(f"Proposal 数量: {result['num_proposals']}")
print(f"Stage 2 结果: {len(result['stage2_results'])}")
```

### 批量处理

```python
results = pipeline.run_batch(
    manifest_path=Path("data/rexgroundingct_stage1_subset/manifest_stage1_subset_50images.jsonl"),
    limit=5,
)
```

---

## 验证方法

### 1. 结构验证

将接口输出与现有 `outputs/` 目录下的 manifest 进行对比：

```powershell
python interfaces/validate_interface.py \
    --interface-manifest outputs/pipeline_interface_test/manifest.jsonl \
    --reference-stage2-manifest outputs/stage2_on_stage1_proposals_subset50_fixed/stage2_result_manifest.jsonl \
    --reference-proposal-manifest outputs/stage1_voxtell_proposals_subset50_fixed/proposal_manifest.jsonl
```

### 2. 已有参考输出

可以直接使用 `outputs/` 目录下的现有输出进行验证：

| 参考文件 | 说明 |
|---------|------|
| `outputs/stage1_voxtell_proposals_subset50_fixed/proposal_manifest.jsonl` | Proposal 列表 |
| `outputs/stage2_on_stage1_proposals_subset50_fixed/stage2_result_manifest.jsonl` | Stage 2 结果 |
| `outputs/two_stage_subset50_fixed_summary.json` | 端到端指标 |

### 3. 验证要点

验证接口模块输出的 manifest 与现有输出的结构兼容性：

- [ ] `proposal_id` 字段格式一致
- [ ] `expanded_bbox_xyzxyz_exclusive` 字段范围正确
- [ ] `verifier` 信号字段完整（`foreground_voxels`, `touches_border`, `num_components`）
- [ ] Proposal 数量与参考一致

---

## 常见问题

### Q: 报错 `ModuleNotFoundError: No module named 'voxtell'`

确保 VoxTell 路径已添加到 `sys.path`：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path("third_party/voxtell_pkg/voxtell_wheel").resolve()))
```

### Q: 报错 `FileNotFoundError: model checkpoint not found`

需要先下载模型权重：

```powershell
python scripts/download_stunet_weights.py
python scripts/download_voxtell_checkpoint.py
```

### Q: 如何修改 patch 大小？

在 `Stage2Config` 中修改：

```python
stage2_config = {
    "checkpoint": "...",
    "patch_size_xyz": [128, 128, 64],  # 增大 patch
}
```

---

## 扩展开发

### 添加新的反馈策略

在 `verifier.py` 中继承 `FeedbackPolicy` 类：

```python
class CustomFeedbackPolicy(FeedbackPolicy):
    def evaluate(self, verifier_result, stage1_voxel_count):
        # 自定义决策逻辑
        pass
```

### 添加新的后处理

在 `TwoStagePipeline.run_single()` 方法中添加后处理步骤。

---

## 联系方式

如有问题，请查看 `scripts/` 目录下的原始实现进行对比。