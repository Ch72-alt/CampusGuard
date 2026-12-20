# CampusGuard：校园电动车头盔安全检测系统

CampusGuard 把前三次校园安全报告中的视觉检测、空间关联、混合风险推理和知识图谱多跳推理，与第四次报告的 HelmetML 小样本识别连接成一条可运行的视频处理链路。项目属于课程系统集成实践，不重新训练既有模型，也不把候选预警表述为现实执法结论。

Streamlit 同一个系统内提供“综合工作台、① YOLOv10 头盔检测、② 混合风险推理、③ 知识图谱多跳推理、④ HelmetML 小样本、实验结果与消融分析、系统模块与运行状态”七个入口。综合工作台让同一张图片连续经过四个模块；分模块页面用于检查各阶段原始证据和统计口径。

左侧另设“实验结果与消融分析”入口，直接读取四次汇报保存的 CSV/JSON：包含 HelmetML 数据去重、A0–A5 主结果、Accuracy/Macro-F1/FNR、相对 A0 增量、逐折热力图、aligned/no-align 配对置信区间、微调对照、mini-ImageNet 独立实验，以及混合推理决策构成、知识图谱开销/耗时和 YOLO 测试/训练曲线等 14 类图表。

混合风险推理沿用第二次汇报的并行逻辑：规则、贝叶斯网络和 D-S 同时计算，再由选择性混合决策给出最终级别。页面内可以切换查看“混合选择性决策、确定性规则、贝叶斯网络、D-S、全部方法对比”，切换视图不会修改算法结果。

知识图谱多跳推理页面沿用第三次汇报的查询方式：可以先选择 2 跳、3 跳、4 跳或辅助复核，再选择对应本体问答模板；也可以切换为当前场景的公开问答集，并选择固定 A*、BFS、MCTS、GA-A*、ML 或 LLM 搜索方法执行。每条结果保留查询约束、真实路径和 Guard 拒绝原因。

HelmetML 小样本页面沿用第四次汇报流程：选择全盔/半盔/揭面盔/越野盔及 1-shot/5-shot，提供正确与错误佩戴支持图片，上传查询图片后比较 A0–A5 六种方法；支持内置半盔演示、自定义支持集、普通识别、人工真值测试评估、逐方法正确数和结果 CSV 下载。

## 系统链路

```text
图片 / 视频帧
  → YOLOv10 目标检测
  → V3 人员—车辆—头盔空间关联
  → 可选 HelmetML 头盔 ROI 小样本识别
  → R01–R06 规则 + 贝叶斯网络 + D-S + 选择性混合决策
  → 静态领域图谱 ∪ 当前场景动态事实
  → 固定权重 A* 多跳路径与专家 Guard 校验
  → JSON / CSV、标注图和 Streamlit 页面
```

小样本分类结果作为独立辅助证据，只参与一致性复核，不覆盖已经由 YOLO 观测校准的规则、BN 和 D-S 输入。图谱路径只用于解释真实关系，不反向充当视觉证据。

## 旧工程复用关系

| 来源 | 在本项目中的职责 |
|---|---|
| 第一次汇报 `课程报告/ebike_yolov10` | 校园头盔 YOLOv10 检测、人车头盔关联、语义网络和早期规则路线 |
| 第二次汇报 `课程报告2/ebike_yolov10` | 基于 YOLOv10 与规则/BN/D-S 的混合风险推理路线 |
| 课程报告3 `ebike_yolov10_report3` | 最终 V3 检测关联、R01–R06、BN/D-S、选择性混合决策、知识图谱与 A*/BFS/MCTS 搜索 |
| 课堂报告4 `helmet_fewshot` | ResNet12 640维特征、ProtoNet、A0–A5 校准与残差适配器 |

项目通过适配层导入上述源码，避免复制或改动已有权重、实验数据与结果。详细核对见 [docs/source_audit.md](docs/source_audit.md)。

## 目录

```text
CampusGuard/
├── app.py
├── main.py
├── configs/
│   ├── system.yaml
│   └── system.local.yaml
├── modules/
│   ├── perception/
│   ├── fewshot/
│   ├── hybrid_reasoning/
│   ├── knowledge_graph/
│   └── integration/
├── assets/demo.jpg
├── tests/
├── docs/
└── results/
```

## 环境与配置

已验证环境为 Windows 11、Python 3.10.22、PyTorch 2.0.1+cpu、Ultralytics 8.1.34 和 OpenCV 4.8.1。该机器未启用 CUDA。

```powershell
conda activate campus_yolo
Set-Location "C:\path\to\CampusGuard"
python main.py check --config configs/system.local.yaml
```

`configs/system.yaml` 是可移植模板。复制为 `configs/system.local.yaml` 后，填写：

- `legacy_root`：课程报告3工程目录；
- `fewshot_root`：课堂报告4工程目录；
- `report1_root`：第一次汇报的 YOLOv10 工程目录；
- `course_report2_root`：课程报告2目录，用于来源核对；
- 两个 YOLO 权重、BN/D-S 参数和静态三元组文件。

也可以使用环境变量 `CAMPUSGUARD_LEGACY_ROOT` 和 `CAMPUSGUARD_FEWSHOT_ROOT` 覆盖源码目录。模型权重和数据集不应在无授权的情况下提交到公开仓库。

## 运行

单图完整链路，不启用小样本模块：

```powershell
python main.py image `
  --config configs/system.local.yaml `
  --input assets/demo.jpg `
  --output results/demo `
  --campus-scene
```

单图加入第四次报告的 `half-face` 5-shot 演示支持集，方法为 A0：

```powershell
python main.py image `
  --config configs/system.local.yaml `
  --input assets/demo.jpg `
  --output results/demo_fewshot `
  --campus-scene `
  --fewshot-demo `
  --fewshot-method A0
```

自定义 1-shot 或 5-shot 支持样本：

```powershell
python main.py image `
  --input path/to/image.jpg `
  --campus-scene `
  --fewshot `
  --helmet-type half-face `
  --shot 5 `
  --support-correct-dir path/to/correct `
  --support-incorrect-dir path/to/incorrect
```

视频默认不逐帧调用小样本模型，以控制 CPU 延迟：

```powershell
python main.py video `
  --config configs/system.local.yaml `
  --input path/to/short_video.mp4 `
  --output results/video `
  --campus-scene `
  --max-frames 30 `
  --frame-step 1
```

交互界面：

```powershell
python -m streamlit run app.py
```

## 输出

每帧遵循 `campusguard-frame-v1`，主要包括：

- `detection`：V3 道路、头盔、骑行者、规则和诊断；
- `association`：关联结果的只读统一视图；
- `fewshot`：ROI 裁剪、A0–A5 方法和相对匹配分数；
- `risk`：R01–R06、BN、D-S 与选择性混合决策；
- `auxiliary_review`：小样本与 YOLO 的一致性及复核标记；
- `knowledge`：动态场景图、真实路径、关系、Guard 拒绝原因；
- `final_result`：风险级别、规则、路径数、动作和边界声明；
- `timings_ms`：各阶段耗时。

## 验证

```powershell
python -m pytest -q
```

实验消融页还支持A0–A5结构对照、1-shot/5-shot切换、逐Fold Win/Tie/Loss、aligned/no-align总体配对与置信区间、真实Episode差异样本与图片集合查看，以及主表、逐折表、Pair Bootstrap和胜负统计CSV下载。

当前集成测试为 `12 passed`。真实模型的单图和 3 帧视频冒烟结果已保存在 `results/`，实验口径见 [docs/experiment_evidence.md](docs/experiment_evidence.md)。

## 已知限制

1. `bicycle/motorcycle` 是 COCO 通用两轮车类别，不等同于经校园数据确认的电动自行车类别。
2. 人车与头部关联是几何启发式，不是身份或行为真值；遮挡和多人重叠时会触发复核。
3. HelmetML 只识别其支持集指定的头盔类型和“正确/错误佩戴”，且相对匹配分数未经概率校准。
4. R01 需要明确的 `Without Helmet` 高置信度证据；没有头盔框不等于未佩戴。
5. 逐帧统计是画面帧次数，不是独立违规人数；当前没有跨帧身份跟踪。
6. 知识图谱问答的高一致率不等于现实风险识别准确率。
7. 首次加载 YOLO、PyTorch 和 HelmetML 需要明显时间，CPU 不适合实时多路视频。

