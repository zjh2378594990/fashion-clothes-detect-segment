# 基于预训练模型的时尚图像服装检测与解析演示系统

> 赵俊恒 · 人工智能12402班 · 学号 2404300213  
> 《时尚智能》课程论文配套项目

本项目把课程第3章的目标检测与服装解析串成一条可运行的流水线：

1. **Faster R-CNN（COCO）** 检测人物和手提包、领带、背包等配饰；
2. **DeepLabV3（COCO/VOC 21类）** 生成人体/背景分割，复现 PPT 推荐的基线；
3. **SegFormer-B2（ATR 服装解析18类）** 补足上衣、裤装、裙装、鞋、包等服装类别；
4. 将检测框、服装掩码、图例和统计融合为一张结果图，同时保存基线结果用于对比。

所有模型均为预训练权重推理，不需要在本项目中训练；代码可在 CPU 上运行。测试集包含 **50 张 Pexels 时尚图片、8 个风格组**，全部结果已经保存在 `results/`。

## 运行效果

![S04 四分支对比](results/selected/S04_panel.jpg)

![50 张融合结果总览](results/gallery_combined.jpg)

## 功能

- 输入单张图片或整个目录，输出带检测框和服装掩码的图片；
- 默认 `full` 模式同时生成：
  - `results/combined/`：检测框 + SegFormer 服装掩码的融合结果；
  - `results/baseline/`：检测框 + DeepLabV3 人体掩码的课程推荐基线；
- 可选 `--details` 输出检测图、DeepLabV3 图、SegFormer 图、四宫格展示图；
- 输出 `summary.csv` 和 `summary.json`，记录检测数量、置信度、像素占比、前景 IoU 和耗时；
- `--mode baseline` 只运行 Faster R-CNN + DeepLabV3；
- `examples/` 附带 50 张测试图片，`examples/SOURCES.md` 记录摄影者与来源。

## 环境与依赖

已验证环境：

- Windows 11
- Python 3.12.3
- torch 2.12.0+cpu
- torchvision 0.27.0
- transformers 4.57.6
- numpy、Pillow

`requirements.txt` 给出了依赖范围。首次运行会自动下载约 450 MB 的预训练权重（Faster R-CNN、DeepLabV3、SegFormer），权重不会存入仓库。

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

如果使用 CPU-only 环境，可先安装 CPU 版 torch/torchvision：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 快速开始

在仓库根目录执行：

```bash
# 处理 examples/ 下的全部 50 张图片
python app.py --input examples --output results

# 单张图片，并输出完整中间结果和四宫格
python app.py --input examples/S04.jpg --output results --details

# 只运行课程推荐的 Faster R-CNN + DeepLabV3 基线
python app.py --input examples/S04.jpg --output results --mode baseline
```

默认参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--input` | `examples` | 单张图片或目录 |
| `--output` | `results` | 输出目录 |
| `--mode` | `full` | `full` 使用三个模型；`baseline` 不使用 SegFormer |
| `--threshold` | `0.5` | Faster R-CNN 置信度阈值 |
| `--device` | `auto` | 自动选择 CUDA/CPU |
| `--details` | 关闭 | 额外保存细节图和四宫格 |
| `--max-side` | `1600` | 输入图片最长边限制 |
| `--limit` | 不限制 | 只处理前若干张，便于快速检查 |

首次运行或更换缓存目录时，可用环境变量指定权重缓存位置：

```powershell
$env:TORCH_HOME = "$PWD\work\torch_cache"
$env:HF_HOME   = "$PWD\work\hf_cache"
```

## 输出文件

```text
results/
├─ combined/                 50 张融合结果（检测框 + SegFormer 服装掩码）
├─ baseline/                 50 张课程基线结果（检测框 + DeepLabV3 人体掩码）
├─ selected/                 精选图片的检测、分割、解析和四宫格
├─ summary.csv               汇总表，可直接用 Excel 打开
├─ summary.json              完整统计（含每张图的检测明细）
├─ gallery_inputs.jpg        50 张输入图片总览
└─ gallery_combined.jpg      50 张融合结果总览
```

`summary.csv` 的列包括：图片名、风格组、检测框数量、人物框数量、配饰、DeepLabV3 人体占比、SegFormer 前景占比、服装占比、前景 IoU、主要服装类别、耗时。

## 模型与标签说明

| 模型 | 预训练数据/标签 | 输出 | 在本项目中的作用 |
|---|---|---|---|
| Faster R-CNN ResNet50-FPN | COCO 80类 | 边界框、类别、置信度 | 检测人物和 5 类与时尚相关的配饰 |
| DeepLabV3 ResNet50 | COCO 权重 / VOC 21类 | 21类逐像素标签 | 人体/背景分割，作为课程推荐基线 |
| SegFormer-B2 | ATR 人体解析18类 | 18类逐像素标签 | 上衣、裤装、裙装、鞋、包等服装解析 |

**重要说明**：torchvision 的 DeepLabV3 COCO 权重采用 VOC 的 21 类标签体系，其中与服装相关的只有 `person` 类，不包含上衣、裤装、裙装等细类。因此本项目没有把 DeepLabV3 的输出误称为服装类别，而是把它作为课程推荐基线；服装解析由 SegFormer 完成。这也解释了为什么仓库同时保留 `baseline` 和 `combined` 两套结果。

## 测试集

50 张图片全部来自 Pexels 免费图库，覆盖 8 个风格组：

| 风格组 | 图片数 |
|---|---:|
| 街头休闲 | 9 |
| 商务通勤 | 9 |
| 裙装礼服 | 9 |
| 运动休闲 | 5 |
| 外套冬装 | 5 |
| 高级时装 | 7 |
| 传统服饰 | 3 |
| 配饰造型 | 3 |

每张图片的摄影者、风格组和来源链接见 [examples/SOURCES.md](examples/SOURCES.md)。图片仅用于课程演示，原图为等比缩放后的版本，最长边不超过 1200 像素。

## 主要结果

在 50 张图片上（CPU 环境，无人工像素标注）：

- 所有图片都检测到至少一个人物框，共 90 个人物框，平均置信度 0.919；
- 配饰框 17 个：领带 10、手提包 5、背包 2；雨伞和行李箱为 0；
- DeepLabV3 平均人体像素占比 30.47%，SegFormer 平均前景占比 28.81%，服装/配饰占比 20.98%；
- 两种前景掩码的平均 IoU 为 0.867，最低 0.467，最高 0.983；
- 单张平均推理约 5.0 秒，模型缓存加载约 7.4 秒；
- 50 张图片中有 11 张出现明显的嵌套重复人物框，例如 S01、S19、S23。

这里的 IoU 衡量的是 DeepLabV3 的 person 掩码和 SegFormer 全部前景在像素上的一致性，**不是服装分类准确率**。本项目没有人工像素标注，因此不报告 mAP、mIoU 等需要真值的指标。

## 已知限制

- Faster R-CNN 的 COCO 类别不包含大部分服装细类，配饰召回和重复框问题仍然存在；
- SegFormer 的类别较粗，不能区分 T 恤/衬衫，也不能输出颜色、材质、风格；
- ATR 与 Pexels 时尚图存在域差异，夸张毛绒外套等形态可能被误分为 `Dress`；
- 多人、遮挡、远景和小目标会降低解析质量；
- 当前只处理静态单张图片，没有视频时序信息和 Web 界面；
- 仓库不分发预训练权重，首次运行需要联网下载。

## 仓库结构

```text
.
├─ app.py
├─ fashion_demo/
│  ├─ labels.py
│  ├─ models.py
│  ├─ pipeline.py
│  └─ visualization.py
├─ examples/
│  ├─ S01.jpg ... S50.jpg
│  ├─ metadata.csv
│  └─ SOURCES.md
├─ results/
│  ├─ combined/
│  ├─ baseline/
│  ├─ selected/
│  ├─ gallery_inputs.jpg
│  ├─ gallery_combined.jpg
│  ├─ summary.csv
│  └─ summary.json
├─ requirements.txt
├─ LICENSE
└─ .gitignore
```

## 方法与实现

- 检测：`torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=COCO_V1)`；
- 基线解析：`torchvision.models.segmentation.deeplabv3_resnet50(weights=COCO_WITH_VOC_LABELS_V1)`；
- 增强解析：Hugging Face `mattmdjaga/segformer_b2_clothes`（ATR 微调）；
- 输出前把 SegFormer logits 双线性插值回原图尺寸，避免掩码与框错位；
- 可视化使用约 0.55 透明度的类别配色、白色类别边界、检测框标签和底部图例；
- `--details` 会生成原图/检测/基线/融合的四宫格。

## 许可与来源

- 代码：MIT License，见 [LICENSE](LICENSE)；
- 测试图片：Pexels 免费图库，来源见 [examples/SOURCES.md](examples/SOURCES.md)；
- 预训练权重：由 torchvision 和 Hugging Face 在运行时下载，遵循各自模型卡的许可；本仓库不包含权重文件；
- 模型论文与课程资料引用见课程论文的参考文献。

## 课程对应

- 课程第3章 3.1.1 基于边界框的检测 → Faster R-CNN；
- 课程第3章 3.1.2 基于关键点的检测 → 本版本未接入，论文中作为后续工作讨论；
- 课程第3章 3.2.1 传统服装解析（CRF） → 理解结构先验与服装类别问题；
- 课程第3章 3.2.2 基于深度学习的服装解析 → DeepLabV3 + SegFormer；
- 课程第2章 PyTorch 示例 → 本项目的预训练模型调用方式与代码起点。
