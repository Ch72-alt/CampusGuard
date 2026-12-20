# 历史工程审计与复用清单

审计日期：2026-12-19。以下结论来自对实际目录、入口代码、资源文件和结果表的只读核对。

## 1. 第一次汇报：`课程报告\ebike_yolov10`

该目录包含第一次校园头盔 YOLOv10 检测的完整工程入口、`ebike_safety` 包、数据与训练资源。第一次汇报形成的技术路线是：YOLOv10 识别人员、两轮车、With Helmet 与 Without Helmet；空间关联将头盔证据归属到人员；语义网络和 R01–R06 将视觉事实转换为风险线索。

CampusGuard 的 `modules/perception/` 对应第一次汇报模块。最终运行入口采用第三次目录中经过 V3 修正的检测关联代码，避免重复加载旧版本的重复框和归属错误。

## 2. 第二次汇报：`课程报告2\ebike_yolov10`

实际目录包含旧版 `ebike_app.py`、运行说明和依赖说明。旧入口引用 `ebike_safety`、`models/` 与训练产物，但这些运行资源没有完整保留在该目录中。因此 CampusGuard 不直接加载该目录，而把它作为报告3 V3 修正版的早期来源记录。

该工程确定了本项目的基础路线：YOLOv10 目标检测、人员与两轮车及头盔的几何关联、语义网络三原则和 R01–R06 产生式规则。

## 3. 第三次汇报：`ebike_yolov10_report3`

运行入口和资源核对结果：

| 能力 | 实际文件 |
|---|---|
| 检测、下部车辆补充检测、绘图 | `ebike_safety/detection.py` |
| V3 去重、归属歧义、冲突传播 | `ebike_safety/association_fixed.py` |
| R00–R06 | `ebike_safety/rules.py` |
| 检测与关联总入口 | `ebike_safety.detection.infer()` |
| 规则、BN、D-S、混合决策并行层 | `reasoning/pipeline.py` |
| BN 参数 | `reasoning/models/bn_cpt.json` |
| D-S 参数 | `reasoning/models/ds_reliability.json` |
| 知识图谱适配与 Guard | `kg_reasoning/integration/` |
| 静态领域三元组 | `kg_data/static_triples.jsonl` |
| 道路模型 | `models/yolov10n.pt` |
| 头盔模型 | `outputs/train/ebike_v10n/weights/best.pt` |

主链路使用固定权重 A*。BFS、MCTS、GA、ML 与真实 LLM 保留在原工程的对比入口，不由每一帧强制调用。

## 4. 第四次汇报：`helmet_fewshot`

实际入口为 `helmet_inference.py::HelmetFewShotEngine`。它加载 FEAT ResNet12 640维特征、四折元数据、A5 残差适配器和 HelmetML 特征缓存，并复用成员B的 A0–A5 距离规则。

主要口径：

- 输入使用 Resize、CenterCrop、ToTensor 与 `mean=(0.485,0.456,0.406)`、`std=(0.229,0.224,0.225)`；
- 折映射为 `full-face→1`、`half-face→2`、`modular→3`、`off-road→4`；
- 预测标签 0 为正确佩戴，1 为错误佩戴；
- 页面分数由两个类别距离取指数归一化得到，是相对匹配分数，不是校准概率；
- 仓库自带 5-shot 支持集只覆盖 `half-face`。

## 5. 原算法结果核对

| 模块 | 记录的可核查数值 | 解释边界 |
|---|---|---|
| 头盔 YOLOv10 | Precision 65.90%，Recall 71.29%，mAP@0.5 72.07%，mAP@0.5:0.95 43.28% | 头盔目标检测指标，不是骑行违规率 |
| HelmetML 四折平均 A0 | 1-shot 54.10%，5-shot 60.85% | 2-way 跨头盔类型小样本任务 |
| HelmetML 四折平均 A2 | 1-shot 54.11%，5-shot 61.41% | 同上；并非所有方法都稳定提升 |
| 知识图谱冻结 Test | A*、BFS、MCTS 均为 10/10；固定A*平均扩展 3.8 | 是当前问答 Gold 一致率，不是现实风险准确率 |
| 混合代理 Test | 103 个已匹配头盔框，完整策略自动判定 68 个，复核 35 个；自动判定条件正确率 89.71% | 代理样本，不包含人车头盔归属真值 |

所有统计保持原实验口径；CampusGuard 不把单模块结果拼接成虚构的端到端准确率。

