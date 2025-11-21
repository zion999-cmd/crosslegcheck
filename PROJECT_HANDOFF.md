## 项目交接（PROJECT_HANDOFF）

日期：2025-11-08

简短说明：
本文件汇总当前仓库 `crosslegcheck` 的状态、已完成工作、关键文件与产物、如何在本地复现验证、已知问题与已采取的修复、以及推荐的下一步行动。

## 一、核心目标回顾

- 本项目目标是基于 256 个压力传感器数据，实现坐姿/交叉腿检测的机器学习模型，并将选定的 12 个传感器映射导出为可运行在 STM32 上的 C 代码。
- 关键工作流：数据（`data/`）→ 训练/分析脚本（`scripts/`）→ 模型（`models_12_sensors/`, `models/`）→ 嵌入式导出（`embedded_12_sensors/`）→ 集成到 `cubeide/` 工程并在 STM32 上运行。

## 二、目前状态（已完成的要点）

- 已验证并可在主机上运行的快速测试脚本：`scripts/test_12_sensor_quick.py`（结果：LR ≈ 95.2%，RF ≈ 97.2% 在 `data/test_dataset_12_sensors.csv`）。
- 修复了 macOS 上的 numpy/OpenBLAS 导入问题（原因：用户站点里的 numpy 引用了不可用/未签名的 OpenBLAS `.dylib`），临时解决方案是将用户站点 numpy 移至备份目录，使用 conda 环境 `crosslegcheck` 下的 numpy。
- 已生成并保存特征重要性/复现分析产物：
  - `models_12_sensors/reproduced_top12.json`（RandomForest 基于 `data/dataset.csv` 的特征重要性，复现出的 Top-12 索引）
  - `models_12_sensors/cnn_augmented_model_occlusion_importances.json`（对 `cnn_augmented_model.keras` 的 occlusion 重要性）
  - `models_12_sensors/simple_effective_model_occlusion_importances.json`（对 `simple_effective_model.keras` 的 occlusion 重要性）
- 仓库中已存在并审阅的嵌入式导出代码：`embedded_12_sensors/posture_classifier_12.c`、`embedded_12_sensors/posture_classifier_12.h`，以及示例 `embedded_12_sensors/example_usage.c`。
- 已实现并运行用于复现 Top-12 的脚本：`scripts/reproduce_top12.py` 与 `scripts/compute_cnn_occlusion_importance.py`。
- 对 STM32 项目的保护措施与改动：已将我们新增/修改的代码置于 `/* USER CODE BEGIN */` / `/* USER CODE END */` 块中；实现了一个 CubeMX 合并/备份脚本用于提取/恢复 USER CODE 区块（脚本及说明已添加）。

## 三、关键文件与产物位置（快速索引）

- 数据集
  - `data/dataset.csv` — 原始 256-sensor 训练集
  - `data/test_dataset_12_sensors.csv` — 12-sensor 的测试集

- 脚本
  - `scripts/test_12_sensor_quick.py` — 快速验证 LR / RF 在 12-sensor 数据上的表现
  - `scripts/reproduce_top12.py` — 用 RandomForest 复现 Top-12 特征
  - `scripts/compute_cnn_occlusion_importance.py` — 对 Keras 模型做 occlusion 重要性评估

- 模型与分析输出
  - `models_12_sensors/logistic_regression_12.pkl`
  - `models_12_sensors/random_forest_12.pkl`
  - `models_12_sensors/scaler_12.pkl`
  - `models_12_sensors/reproduced_top12.json`
  - `models_12_sensors/*_occlusion_importances.json`

- 嵌入式代码
  - `embedded_12_sensors/posture_classifier_12.c`
  - `embedded_12_sensors/posture_classifier_12.h`
  - `embedded_12_sensors/example_usage.c`

- STM32 CubeIDE 工程
  - `cubeide/`（请在对该目录做任何 CubeMX 重新生成前先备份）

## 四、如何在本地复现与验证（快速入门）

1) 激活 conda 环境（推荐使用已配置的 `crosslegcheck`）：

```bash
conda activate crosslegcheck
```

2) 运行快速测试脚本，验证 LR & RF 在 12-sensor 测试集上的表现：

```bash
python3 scripts/test_12_sensor_quick.py
```

输出应打印样本数、两种模型的 accuracy 与分类报告（之前记录结果：LR ≈ 95.2%，RF ≈ 97.2%）。

3) 查看/复现 Top-12（RandomForest）：

```bash
python3 scripts/reproduce_top12.py
# 输出并会将结果写入 models_12_sensors/reproduced_top12.json
```

4) 运行 occlusion 重要性分析（若需要重新计算）：

```bash
python3 scripts/compute_cnn_occlusion_importance.py --model models/cnn_augmented_model.keras --out models_12_sensors/cnn_augmented_model_occlusion_importances.json
```

5) 嵌入式示例（主机编译/测试）

- `embedded_12_sensors/example_usage.c` 演示如何在主机上调用 `posture_classifier_12`（可用作移植/单元测试参考）。
- 在把 `posture_classifier_12.c/.h` 拷贝到 `cubeide/` 工程并恢复 USER CODE 后，可尝试在 STM32Toolchain 上编译（请先备份 `cubeide/`）。

## 五、已知问题与已采取的解决方案

- macOS numpy/OpenBLAS dlopen 错误：发现 `~/.local/.../numpy/.dylibs/libopenblas64_.0.dylib` 被引用但缺少正确代码签名/格式，导致 `_multiarray_umath` 无法加载。
  - 处理：将用户站点 numpy 目录移动到带时间戳的备份（例如 `numpy_quarantine_bak_<ts>`），此后 Python 使用 conda 环境内的 numpy（版本 2.2.6）并能正常导入。
  - 建议：若长期使用 conda，请清理或移除冲突的用户站点 numpy，或确保 `~/.local` 下的库与系统/conda 兼容。

- Top-12 的来源不一致：仓库 `scripts/create_12_sensor_model.py` 中的 `key_12_sensors`（硬编码）与本次用 RandomForest/occlusion 复现得到的 Top-12 列表存在显著差异（仅 1/12 重合）。
  - 这反映出不同模型/方法对重要性度量的差异（RF importance vs. model-occlusion vs. 设计时的手工选择）。建议运行统一的“候选集比较”实验来量化不同候选集在相同评估流程下的表现（见下一节）。

## 六、推荐的下一步（优先级建议）

1) 可视化重要性热图（优先级高，易做）
  - 将 `models_12_sensors/*_occlusion_importances.json` 与 `reproduced_top12.json` 按 16×16 网格画热图（`results/` 下保存 PNG），快速判断空间分布与候选点是否集中在某些区域。

2) 自动候选集比较实验（优先级高）
  - 针对下列候选集分别构建 12-sensor 数据并评估：
    - 仓库现有 `scripts/create_12_sensor_model.py` 中的 `key_12_sensors`
    - `models_12_sensors/reproduced_top12.json`（RF）
    - `cnn_augmented_model` 的 occlusion top-12
    - `simple_effective_model` 的 occlusion top-12
  - 对每个候选集训练相同的 LR（或直接用已有的 LR 权重）并在相同测试集上评估准确率/精确率/召回率，结果保存为 CSV/表格。

3) 在 `cubeide/` 做任何自动生成前务必备份（优先级高）
  - 先将 `cubeide/` 目录压缩存档并在 Git 上新建分支/提交，再运行 CubeMX 重新生成或修改项目。

4) 将 `embedded_12_sensors/posture_classifier_12.*` 集成并尝试 MCU 构建（优先级中）
  - 在 `cubeide/` 工程中添加 C 文件，确保包含的 scaler/weight 定义与 Python 中 `scaler_12.pkl` / `logistic_regression_12.pkl` 一致（可用 `scripts` 中的导出工具再次导出以保证一致性）。

5) 文档与测试
  - 增加一个 `README_EMBEDDED.md`：描述如何把 `embedded_12_sensors` 中的代码集成到 CubeIDE，说明编译器/优化级别建议，以及如何在裸机上做回归测试。

## 七、验收标准（短清单）

- 本地能在 conda 环境中运行 `scripts/test_12_sensor_quick.py` 并输出合理结果。
- `models_12_sensors/` 中的 JSON/PKL 文件与 `embedded_12_sensors/` 的数组保持一致（scale/weights 数值一一对应）。
- 在将来的 CubeMX 再生成流程中，可通过 `USER CODE` 区块恢复自定义改动且不会丢失关键逻辑。

## 八、快速命令汇总（复制粘贴即可）

```bash
# 激活虚拟环境
conda activate crosslegcheck

# 运行快速测试
python3 scripts/test_12_sensor_quick.py

# 复现 RF Top-12
python3 scripts/reproduce_top12.py

# 重新计算 occlusion（示例）
python3 scripts/compute_cnn_occlusion_importance.py --model models/cnn_augmented_model.keras

# 备份 cubeide 目录（请根据需要修改目标路径）
tar -czf cubeide_backup_$(date +%Y%m%d_%H%M%S).tar.gz cubeide/
```

## 九、后续（可选）交接说明

- 若你要把任务交给下一位工程师，建议附上以下信息：
  - conda 环境导出（`conda env export > env_crosslegcheck.yaml`）
  - 运行过的关键脚本（上面列出的命令），以及生成的 JSON/PKL 的校验和（sha256）。
  - CubeIDE 备份位置与分支名，以及任何手工修改的 `USER CODE` 块说明。

## 十、总结

当前仓库已经完成了模型的快速验证、多个重要性的分析与导出，并修复了主机端可重复运行所需的环境问题。下一步建议优先做：重要性热图可视化、自动候选集比较实验、以及在对 `cubeide/` 做任何自动生成或改动之前先备份工程。

—— 结束
