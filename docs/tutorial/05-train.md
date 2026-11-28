# 第 5 章　训练自己的模型

> **目标**：用自己的数据把 YOLOv8n"微调"成更懂你家的猫：攒数据 → 标注 → 划分 → 训练 → 评估，并且**用数字判断它是不是真的更好**。
> **需要**：一台电脑（有 NVIDIA 显卡最快，没有也行）；第 4 章导出的 ONNX；相机里攒下来的样本（没有？先用练习数据集走通）。
> **时间**：动手约 2 小时；攒数据要几天。

```mermaid
flowchart LR
    CAM["相机：存样本<br/>连拍 / 自动收集"] --> RAW["电脑：raw/<br/>原始画面"]
    RAW --> PRE["预标注<br/>大模型先标一遍"]
    PRE --> FIX["人工检查和修改<br/>label_sheet.py"]
    FIX --> SPLIT["划分<br/>make_dataset.py"]
    SPLIT --> TRAIN["训练<br/>yolo detect train"]
    TRAIN --> EVAL["评估<br/>eval_model.py"]
    EVAL -->|"不够好：看错图，补数据"| RAW
    EVAL -->|"够好"| EXP["导出 → 第 6 章"]
```

## 5.1 先想清楚：为什么训练、训练什么

**要解决的问题**。第 2、4 章让你用"检测诊断"和算术把认不出来的原因分了类。训练能解决的是其中"**模型没见过**"的那一类：
背对镜头的猫、特定姿势的猫、被认成狗的猫、被当成猫的靠垫和玩偶。它**解决不了**像素不够（3 米外猫只有 30 个像素，再怎么训练信息也不在图里）
和运动模糊的一部分——那些靠摄像头位置、引擎大小、曝光设置。**别用训练去补本该用别的办法解决的问题。**

**怎么算成功**。动手之前先写下来："在**没见过的**画面上，漏报从 X 降到 Y，误报不超过 Z"。事后拿数字对，别事后找理由。
本章会教你测三个数：**召回率**（真猫里有多少被认出来了）、**精确率**（报出来的猫里有多少是真的）、**AP50**（不依赖阈值的综合分）。

**我们的做法：保持 COCO 的 80 类不变。** 只在数据里标"猫"（COCO 的第 15 类），但模型的输出仍然是 80 类。这样做的理由：

- 新模型和旧模型**输出形状完全一样**（`(1, 84, N)`），程序不用改一行，换个引擎文件就行（第 6 章）。
- 预训练的权重里已经有"猫是什么"的知识；保留 80 类的输出层，训练只是**在它基础上调整**，数据少的时候比从零学一个新的输出层稳得多。
- 代价：数据里没标的类别（狗、人……）会被当成背景，微调后模型对它们会变差。对一台只关心猫的相机这正是想要的（比如"认成狗"的情况会越来越少），
  但如果你想追踪别的东西，就得改程序，见[第 7 章](07-exercises.md)练习 12。

## 5.2 准备训练环境

```bash
python3 -m venv ~/catcam-train
. ~/catcam-train/bin/activate
pip install ultralytics onnxruntime
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

最后一行打印的第二项是 `True` 就能用显卡训练。是 `False` 的话：

- 有 NVIDIA 显卡：装的是 CPU 版 PyTorch（Windows 上直接 `pip install ultralytics` 就会这样），去 [pytorch.org](https://pytorch.org) 按你的 CUDA 版本装 GPU 版。
  **RTX 50 系列显卡需要 CUDA 12.8 以上的版本（`cu128`）**；我们在一块 RTX 5070 上用 `cu128` 版的 PyTorch 验证过。
- 没有显卡：**照样能做**。练习数据集在 CPU 上训 40 轮约 19 分钟，有显卡（RTX 5070）约 50 秒（见 5.3；我们 CPU 是 Intel Core Ultra 7 265K，你的可能慢几倍）；
  真数据几百张的话 CPU 上要几小时，可以在晚上跑，或者租一台按小时计费的云 GPU。

> **路径里别用中文和空格**，尤其在 Windows 上（OpenCV 读不了中文路径的图片）。下面的例子都假设你在一个全英文路径的工作目录里，里面有项目的 `tools/`（或者用绝对路径调用）。

`yolo` 命令是 ultralytics 装好之后自带的。第一次训练它会自动下载预训练权重 `yolov8n.pt`（约 6 MB，从 GitHub）；国内网络下载不了的话，先在别处下好，放到当前目录。

## 5.3 先用练习数据集走通一遍

**为什么要先做这个？** 因为真数据要攒好几天。先用一个**不需要相机、不需要标注**的数据集，30 分钟走完"数据 → 训练 → 评估"的全过程，
知道每一步在干什么、输出长什么样，之后用真数据时才不会手忙脚乱。

### 数据：把猫贴进房间里

`tools/make_demo_dataset.py` 用几张房间照片和几张猫的照片**合成**训练图：把猫抠出来，随机大小（宽度占画面的 4%～30%，大多数是小而远的猫——正是原版模型的弱项）、
随机位置、有的带运动模糊、随机亮度和偏色（NoIR 摄像头白天偏紫）、加上镜头的模糊和噪声。因为猫是我们贴上去的，**框是精确的，不用标注**。

准备：3 张以上**没有猫**的房间照片，3 张以上猫的照片（能放大看清楚的，一张一只猫），第 4 章导出的 `yolov8n_768x1024.onnx`（用来把猫从照片里抠出来）：

```bash
python3 tools/make_demo_dataset.py --rooms 房间1.jpg 房间2.jpg 房间3.jpg \
    --cats 猫1.jpg 猫2.jpg 猫3.jpg 猫4.jpg \
    --detector ~/yolo-export/yolov8n_768x1024.onnx --out demo --train 160 --val 40
```

```
train   160 pictures (25 without a cat),  150 cats   by width: <5% 21  5-10% 57  10-20% 34  >=20% 38
val      40 pictures (4 without a cat),   39 cats   by width: <5% 4  5-10% 11  10-20% 17  >=20% 7
train cats from 3 photos in 3 rooms; validation cats from 1 photos in 3 rooms
```

看看输出：训练 160 张、验证 40 张；有的图里没有猫（用来教"不是猫"）；按猫的宽度分成四档，小猫（<5%、5%～10%）占不少。
**最后一只猫被留下来只用于验证**：模型训练时从没见过这只猫，所以验证成绩测的是"学会了认小猫"还是"只学会了认这三只猫"。

先看一眼数据，**永远要看一眼**：

```bash
python3 tools/label_sheet.py demo/images/train --out sheet.jpg --limit 12
```

`sheet.jpg` 是一张拼图：每张图上画着绿色的标注框，左上角是文件名。看看框准不准，大小是不是你想要的，有没有没猫的图。
（`label_sheet.py` 第 5.4 节里还会用来检查真数据。）

> **合成数据的坑，先说在前面**：猫是我们"贴"上去的，边缘是柔化的、光照和房间对不上。网络可能学到"贴图的痕迹"而不是"猫"。
> 所以它是用来**练手**的——体会整个流程、体会评估怎么做；**真正的提升要靠你的相机拍到的真实画面**（5.4）。

### 基线：没训练的原版模型有多差

```bash
python3 tools/eval_model.py demo --model ~/yolo-export/yolov8n_768x1024.onnx --conf 0.3
```

```
40 pictures (4 without a cat), 39 cats; a report is right when its box overlaps a marked cat by 0.50 or more

reports of conf 0.30 or more:
model                AP50  found  missed  false    recall precision  false/picture
yolov8n_768x1024    0.574     15      24      1     38.5%     93.8%           0.03

recall by the width of the cat in the picture (found / marked):
model                          <5%          5-10%         10-20%          >=20%
yolov8n_768x1024        0.0% (0/4)    0.0% (0/11)  64.7% (11/17)    57.1% (4/7)
```

怎么读（在 `tools/eval_model.py` 的开头有完整的定义）：**found** 是报出来的框和某只标注的猫重叠 ≥ 50% 的次数，**missed** 是没被任何报告找到的猫，
**false** 是不对应任何标注的报告（误报）。**recall = found / 标注的猫数**，**precision = found / 报出来的框数**。
下面一张表按猫的宽度分档给出召回率：看得出原版模型的弱点在小猫上。

### 训练

```bash
yolo detect train model=yolov8n.pt data=demo/data.yaml imgsz=1024 epochs=40 batch=8 freeze=10 name=cat1
```

没有显卡就加 `device=cpu`；有显卡可以显式写 `device=0`，并把 `batch` 提到 16。**每个参数是什么意思**：

| 参数 | 含义 | 这里为什么这么设 |
|---|---|---|
| `model=yolov8n.pt` | 从哪里开始 | 预训练权重。这就是**迁移学习**：不从零学，在"已经认识 80 种东西"的基础上学你的数据 |
| `data=demo/data.yaml` | 数据集描述 | `make_dataset.py` / `make_demo_dataset.py` 生成的，里面是路径和 80 个类别名 |
| `imgsz=1024` | 训练时图片的长边 | 和要部署的 768×1024 引擎一致；训练和部署的尺度一致，模型才不会"尺寸不对" |
| `epochs=40` | 把训练集过几遍 | 数据少，40～60 够；看验证指标不再涨就够了 |
| `batch=8` | 一次喂几张 | 显存或内存不够就调小（`CUDA out of memory` 时 16 → 8 → 4） |
| `freeze=10` | 冻结前 10 层（主干） | 数据少时只训练后面的部分，**更不容易过拟合，也更快** |
| `name=cat1` | 结果放哪 | `runs/detect/cat1/`（在你运行命令的目录下）。同名的已经存在，就会变成 `cat12`、`cat13`……，注意用对目录。别设 `project=`：相对路径会被放到 `runs/detect/` 底下，容易迷路 |

其他没写的参数都用默认值，其中值得知道的：数据增强默认是开的（马赛克拼图、随机缩放 ±50%、左右翻转、色相饱和度亮度扰动），
这对小数据集很重要——它让每个 epoch 里同一张图看起来都不一样。`close_mosaic=10`：最后 10 个 epoch 关掉马赛克，让模型适应"正常"的图。

屏幕上会滚过这样的内容（每个 epoch 两行，这是我们 CPU 训练第 1 个 epoch 的真实输出）：

```
      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
       1/40         0G      1.358      4.355      1.329         11       1024: 100% ━━━━━━━━━━━━ 20/20 1.2s/it 24.9s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 3/3 1.3it/s 2.4s
                   all         40         39      0.888      0.538      0.609      0.383
```

- 第一行：**训练**一个 epoch。`20/20` 是 20 个 batch（160 张 ÷ 8）。三个 loss 是"现在离正确答案还差多远"：
  `box_loss`（框的位置）、`cls_loss`（类别）、`dfl_loss`（框边界的细分分布）。**它们应该一路下降。**
- 第二行：用**验证集**打分：`P` 精确率、`R` 召回率、`mAP50`（AP50）、`mAP50-95`（更严的指标，要求框更准）。**看 `mAP50` 涨不涨。**

训练结束后，结果在 `runs/detect/cat1/`：

```
weights/best.pt      验证 mAP 最好的那个 epoch 的权重     ← 要用的就是它
weights/last.pt      最后一个 epoch 的权重（想接着训练用它）
results.csv          每个 epoch 的所有数字
args.yaml            这次训练用的全部参数（记录用）
```

屏幕最后几行是这样的：

```
40 epochs completed in 0.311 hours.
Optimizer stripped from runs/detect/cat1/weights/last.pt, 6.6MB
Optimizer stripped from runs/detect/cat1/weights/best.pt, 6.6MB
Validating runs/detect/cat1/weights/best.pt...
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95)
                   all         40         39      0.998          1      0.995      0.896
                   cat         36         39      0.998          1      0.995      0.896
```

**用时**：这 40 轮在我们的 CPU（Intel Core Ultra 7 265K）上是 0.311 小时，约 19 分钟；同样的训练在一块 RTX 5070 上（`device=0 batch=16`，占约 4 GB 显存）是 0.014 小时，**约 50 秒**。
有显卡就快得多，但没有显卡也完全做得了这一章。

**怎么看训练有没有问题**：打开 `results.csv`，对比训练和验证的损失：

```bash
python3 - <<'EOF'
import csv
for r in csv.DictReader(open("runs/detect/cat1/results.csv")):
    r = {k.strip(): v for k, v in r.items()}
    if int(float(r["epoch"])) in (1, 5, 10, 20, 30, 40):
        print("%2d  训练 cls_loss %.3f  验证 cls_loss %.3f  验证 mAP50 %.3f" % (int(float(r["epoch"])), float(r["train/cls_loss"]), float(r["val/cls_loss"]), float(r["metrics/mAP50(B)"])))
EOF
```

```
 1  训练 cls_loss 4.355  验证 cls_loss 2.988  验证 mAP50 0.609
 5  训练 cls_loss 0.872  验证 cls_loss 0.671  验证 mAP50 0.988
10  训练 cls_loss 0.554  验证 cls_loss 0.440  验证 mAP50 0.994
20  训练 cls_loss 0.382  验证 cls_loss 0.363  验证 mAP50 0.995
30  训练 cls_loss 0.323  验证 cls_loss 0.340  验证 mAP50 0.995
40  训练 cls_loss 0.248  验证 cls_loss 0.347  验证 mAP50 0.995
```

读这张表：

- **mAP50 在第 10 轮就到了 0.994，之后再没涨**——这个验证集已经"满分"了，后面的训练没有新东西可学。数据越简单，这一天来得越早。
- **第 30 轮以后，训练损失还在降（0.323 → 0.248），验证损失却不再降、微微回升（0.340 → 0.347）。** 这就是过拟合的早期迹象：模型开始"背"训练集了。
  看到这样的曲线就该停（`patience` 默认是 100，不会替你停得这么早，所以要自己看）。我们这次训满了 40 轮，`best.pt` 取的是第 32 轮。
- 对照一下后面"压力测试"那次训练：到第 40 轮，训练 `cls_loss` 是 0.245，验证是 **1.225**——差了 5 倍。
  **训练损失和验证损失的差距，就是模型"没学到、只背下来"的那部分**。差距越大，越要怀疑数据（太单一？验证集太不一样？）。

### 导出，然后评估**要上线的那个东西**

训练时 ultralytics 报的是 `best.pt` 在它自己的流程里的分数。**我们要上线的是导出后的 ONNX（再编成引擎），用的是我们自己的解码**——所以拿它来评估：

```bash
WEIGHTS=runs/detect/cat1/weights/best.pt NAME=cat1 SIZES="384x512 768x1024" bash tools/export_yolo.sh
python3 tools/eval_model.py demo \
    --model ~/yolo-export/yolov8n_384x512.onnx --model ~/yolo-export/cat1_384x512.onnx \
    --model ~/yolo-export/yolov8n_768x1024.onnx --model ~/yolo-export/cat1_768x1024.onnx \
    --conf 0.3,0.5
```

```
40 pictures (4 without a cat), 39 cats; a report is right when its box overlaps a marked cat by 0.50 or more

reports of conf 0.30 or more:
model                AP50  found  missed  false    recall precision  false/picture
yolov8n_384x512     0.309      7      32      1     17.9%     87.5%           0.03
cat1_384x512        0.923     35       4      0     89.7%    100.0%           0.00
yolov8n_768x1024    0.574     15      24      1     38.5%     93.8%           0.03
cat1_768x1024       1.000     39       0      0    100.0%    100.0%           0.00

recall by the width of the cat in the picture (found / marked):
model                          <5%          5-10%         10-20%          >=20%
yolov8n_384x512         0.0% (0/4)    0.0% (0/11)   17.6% (3/17)    57.1% (4/7)
cat1_384x512           75.0% (3/4)  90.9% (10/11)  88.2% (15/17)   100.0% (7/7)
yolov8n_768x1024        0.0% (0/4)    0.0% (0/11)   64.7% (11/17)    57.1% (4/7)
cat1_768x1024         100.0% (4/4) 100.0% (11/11) 100.0% (17/17)   100.0% (7/7)

reports of conf 0.50 or more:
model                AP50  found  missed  false    recall precision  false/picture
yolov8n_384x512     0.309      5     34      1     12.8%     83.3%           0.03
cat1_384x512        0.923     34      5      0     87.2%    100.0%           0.00
yolov8n_768x1024    0.574     13     26      0     33.3%    100.0%           0.00
cat1_768x1024       1.000     39      0      0    100.0%    100.0%           0.00

recall by the width of the cat in the picture (found / marked):
model                          <5%          5-10%         10-20%          >=20%
yolov8n_384x512         0.0% (0/4)    0.0% (0/11)    5.9% (1/17)    57.1% (4/7)
cat1_384x512           75.0% (3/4)   81.8% (9/11)  88.2% (15/17)   100.0% (7/7)
yolov8n_768x1024        0.0% (0/4)    0.0% (0/11)   52.9% (9/17)    57.1% (4/7)
cat1_768x1024         100.0% (4/4) 100.0% (11/11) 100.0% (17/17)   100.0% (7/7)
```

**这张表就是整章的核心**。每一行是一个模型，在同一批它从没见过的猫上的成绩。教你几个读法：

- 先看 **AP50**：它不依赖阈值，适合比较模型。
- 再看**固定阈值下的召回和误报**（这才是相机实际会遇到的）。**同一个模型在不同阈值下的表现差很多**，所以 `--conf` 给了两个值。
- 看**按猫的大小分档的召回**：微调的收益在哪一档？
- 最后看**最错的几张图**：`eval_model.py` 末尾列出了错得最多的图片（上面的新模型一张都没错，所以没有这一段）。打开看！

```bash
python3 tools/label_sheet.py demo/images/val --model ~/yolo-export/cat1_768x1024.onnx --conf 0.5 --out check.jpg
```

绿框是标注，黄框是模型报告的（带置信度）。**看图往往比表格告诉你的多**。

对这张表，我们读到：微调把 384×512 的召回从 17.9% 拉到 89.7%，小猫（宽度不到画面 10%）从 0 拉到 75%～91%；768×1024 的新模型**一只不漏、零误报，AP50 = 1.000**。

**满分，是该提高警惕的信号，不是好消息。** 这是合成数据：验证用的猫贴在训练见过的房间里，贴图的方式和训练图一模一样，近乎"开卷考试"。
你拿真数据做不会看到 1.000——如果看到了，先怀疑验证集：它是不是和训练集太像了？（下面的压力测试就是换一种更难的考法。）

### 压力测试：房间也没见过

上面的验证图里，房间是训练时见过的（一台固定的相机，看的永远是同一个房间）。如果连房间都是新的呢？

```bash
python3 tools/make_demo_dataset.py --rooms 房间1.jpg 房间2.jpg 房间3.jpg --cats 猫1.jpg 猫2.jpg 猫3.jpg 猫4.jpg \
    --detector ~/yolo-export/yolov8n_768x1024.onnx --out demo_newroom --holdout-rooms 1
```

这一次最后一个房间也只用于验证。我们重新训练、导出之后（过程同上），把原版模型和新模型放在这个"没见过的房间"的验证图上比：

```bash
python3 tools/eval_model.py demo_newroom --model ~/yolo-export/yolov8n_768x1024.onnx --model ~/yolo-export/newroom_768x1024.onnx --conf 0.3,0.7
```

```
40 pictures (4 without a cat), 40 cats; a report is right when its box overlaps a marked cat by 0.50 or more

reports of conf 0.30 or more:
model                AP50  found  missed  false    recall precision  false/picture
yolov8n_768x1024    0.486     13      27      2     32.5%     86.7%           0.05
newroom_768x1024    0.840     36       4    110     90.0%     24.7%           2.75

recall by the width of the cat in the picture (found / marked):
model                          <5%          5-10%         10-20%          >=20%
yolov8n_768x1024        0.0% (0/3)    22.2% (2/9)   42.1% (8/19)    33.3% (3/9)
newroom_768x1024      100.0% (3/3)    88.9% (8/9)  84.2% (16/19)   100.0% (9/9)

reports of conf 0.70 or more:
model                AP50  found  missed  false    recall precision  false/picture
yolov8n_768x1024    0.486      3     37      0      7.5%    100.0%           0.00
newroom_768x1024    0.840     29     11      4     72.5%     87.9%           0.10

recall by the width of the cat in the picture (found / marked):
model                          <5%          5-10%         10-20%          >=20%
yolov8n_768x1024        0.0% (0/3)     0.0% (0/9)   10.5% (2/19)    11.1% (1/9)
newroom_768x1024       66.7% (2/3)    77.8% (7/9)  73.7% (14/19)   66.7% (6/9)
```

**换到训练时没见过的房间：召回率还是高，但在阈值 0.3 时每张图有 2.75 个误报，精确率只有 24.7%。**
为什么？打开 `label_sheet.py --model` 的拼图一看就明白：模型把墙上一幅白鹭的画、枕头、灯罩都认成了"猫"，
分数 0.3～0.7；而真猫的分数是 0.86～0.97。训练只见过两个房间，它没学到"这些东西不是猫"。

这个实验有三个教训，它们会在你用真数据时反复出现：

1. **阈值是（模型，数据）的函数，不是常数。** 微调把猫的分数整体抬高了，原来的 0.3 就太低了。从上表看，
   这个模型在 0.7 时召回率 72.5%、精确率 87.9%，**比原版模型在 0.3 时（召回 32.5%、精确率 86.7%）在精确率持平的情况下，召回翻了一倍多**；
   但如果你不重选阈值，就会得到一个误报满天飞的相机。第 6 章会再提。
2. **负样本很重要。** 模型只能学到"不是猫"的东西，是你给它看过的。多放没有猫的画面（空房间、靠垫、玩偶、白天和夜里）。
3. **固定的相机反而占便宜。** 你的相机永远看着同一个房间，所以**在你自己的房间里训练**，模型"认识"这个背景，误报会少得多；
   换一个房间，就是这个压力测试的情形。这也是为什么这套流程鼓励你用相机自己攒的数据。

## 5.4 用真数据

### 收集

第 2 章的三个工具，按需要用：

| 工具 | 什么时候用 | 存到哪 |
|---|---|---|
| 设置 → **存一张样本** | 猫在画面里却没认出来的那一刻 | `data/samples/` |
| 设置 → **连拍 20 秒** | 猫在动：走近走远、背对、转身、跑 | `data/samples/` |
| `samples.auto`（配置里打开） | 让相机自己攒"可疑画面"（模型没认出猫，却看到了像猫的东西） | `data/samples/auto/` |

**要攒什么样的画面？** 模型已经会的不用再攒，攒它**不会的**：

- **背对镜头**、侧躺、蜷成一团、半个身子被挡住
- **远的**（3～5 米）、**在动的**
- **不同的光线**：白天、傍晚、夜里（红外补光下）、逆光
- **没有猫的画面**：空房间、靠垫、毛绒玩具、衣服——这些是"负样本"，占整个数据集的 15%～30% 比较合适
- 先 **100～300 张有猫的**起步。多不如好：标得准、多样，比几千张近似重复的强

把它们拷到电脑上（样本只存在板子上）：

```bash
scp -r <用户名>@<板子地址>:JetsonCatCam/data/samples ./raw          # 手动样本和 auto/ 子文件夹一起拷
```

样本文件名是时间（`20261122-121838.jpg`）；每张图旁边有一个同名的 `.json`，记着**模型当时的判断**。
**它不是标准答案，别拿它当标签**——模型当时的判断恰恰是我们要改进的部分。

先**看**。把它们拼成图，翻几页：

```bash
python3 tools/label_sheet.py raw --out raw-1.jpg --limit 24
python3 tools/label_sheet.py raw --out raw-2.jpg --limit 24 --start 24
```

删掉没用的：糊得人眼都看不出的、重复得太多的（0.5 秒一张的连拍，隔一张留一张就够）、**有人脸的或你不想留的**（隐私）。
**别把这些照片上传到公开的地方**，它们是你的家。

### 标注

**标注 = 在每张图里的每只猫上画一个框**。文件格式是 YOLO 的文本文件：每张图一个同名的 `.txt`，每只猫一行：

```
15 0.574578 0.533424 0.156517 0.236443
│    │        │        │        └── 框的高（占图高的比例）
│    │        │        └── 框的宽
│    │        └── 框中心的 y（占图高的比例）
│    └── 框中心的 x（占图宽的比例）
└── 类别号：猫是 15（COCO 的编号）
```

没有猫的图：`.txt` 是空的，或者没有这个文件（**都表示"这张图里没有猫"**，也就是负样本）。

**标注规则**（先定好、写下来、全程一致；一致比"对"还重要）：

1. 框住猫**可见的身体**，从头到屁股；尾巴尖可以不框，但要前后一致。
2. 被挡住一部分的，框可见的部分；挡得只剩一小角、人眼也认不出的，**别标**（标了是在教模型"看到一点毛就是猫"）。
3. 两只猫就两个框；重叠的各框各的。
4. **毛绒玩具、画上的猫、屏幕里的猫，都不标**——它们是负样本。
5. 拿不准的，不标，并且把这张图记下来（可能是需要补的难例）。

**用模型帮忙：预标注。** 从零标几百张很累。更好的办法：先让一个**更大的模型**把能认出来的标一遍，你只检查和修改。
`yolov8x` 是同系列最大的一号（第一次会自动下载约 130 MB），用更大的输入（1280）能认出更小的猫：

```bash
yolo detect predict model=yolov8x.pt source=raw imgsz=1280 conf=0.25 classes=15 save=False save_txt=True name=prelabel
```

`classes=15` 只要猫；`save_txt=True` 把结果存成 YOLO 格式的 `.txt`；`save=False` 不存带框的图片。标签在 `runs/detect/prelabel/labels/`，
**模型一只猫都没认出的图，不会有 `.txt` 文件。**

预标注**省力但不省检查**，因为它的毛病是有规律的：它会漏掉恰恰是最难的那些（背影、很远的），也会把靠垫、玩偶标成猫。所以分两步检查：

```bash
# 1) 模型认出了猫的图：框对不对？有没有标错的（靠垫）、框得偏的、漏了第二只的？
python3 tools/label_sheet.py raw --labels runs/detect/prelabel/labels --only cat --out check-cat.jpg --limit 24
# 2) 模型没认出任何猫的图：真的没有猫吗？背影、远处的猫都在这里面——这些是最值钱的
python3 tools/label_sheet.py raw --labels runs/detect/prelabel/labels --only no-cat --out check-nocat.jpg --limit 24
```

发现错的，用标注工具改。能打开 YOLO 格式、能保存 YOLO 格式的标注工具都行：
LabelImg（老牌、简单）、X-AnyLabeling、Label Studio、CVAT；Roboflow 之类的在线服务也能用，**但会把你家的照片传到别人的服务器上，请想清楚再用**。
改完之后，一定要把修改后的标签放在一个文件夹里，名字和图片对应。

> **一个很常见的坑：类别号。** 很多标注工具让你自己建类别列表，你只建了一个 `cat`，它就导出 `0`。但我们用的是 COCO 的编号，猫是 `15`。
> 如果标签里的猫是 `0`，训练时模型会以为那是"人"，**训练不会报错，但结果是废的**。`make_dataset.py` 在你的标签里一只 15 号也找不到时会警告你，
> 这时加 `--cat-is 0`（"我的工具把猫编成了 0"）就会帮你换成 15。

### 划分：训练集和验证集

**验证集是考卷：模型训练时绝不能见过它，也不能"半见过"。** 这里有一个很容易犯的错：

> 一段 20 秒的连拍有 40 张图，彼此几乎一模一样。如果把这 40 张**随机**分成训练和验证两边，验证集里的每一张，训练集里都有一张"双胞胎"。
> 模型只要把训练集背下来，验证成绩就很漂亮——但这不是它**会认猫**，是它**认得这张图**。你得到的是一个虚高的数字。

`tools/make_dataset.py` 的做法：**按时间成组**。相邻两张间隔不超过 `--group-seconds`（默认 120 秒）的图算一组，**整组**分到一边：

```bash
python3 tools/make_dataset.py raw --labels labels --out dataset --val 0.2
```

```
dataset: 240 pictures
train   190 pictures (48 without a cat),  214 cats   by width: <5% 22  5-10% 61  10-20% 80  >=20% 51
val      50 pictures (12 without a cat),   57 cats   by width: <5% 6  5-10% 14  10-20% 22  >=20% 15
note: 31 pictures have no label file and count as 'no cat in this picture'
```

（上面是格式示例，数字会因你的数据而不同。）它会告诉你每份有多少图、多少猫、按大小分布，并在可疑的时候发警告：验证集里的猫太少（成绩会跳）、训练图太少、没有 15 号标签……

- **`--val-after 20261125`**：把这个时间**以后**的所有图都当验证集。这是最诚实的考卷：用"最新几天"考一个用"更早的数据"训出来的模型，
  因为你要预测的正是**未来**。强烈建议至少在最后做一次。
- **`--skip-unlabeled`**：没有标签文件的图不要。还没检查完全部图片的时候用它。
- **`--group-seconds 0`**：每张图自成一组，等于"随机每张图划分"。**不要用它来训练**——它是用来演示上面那个泄漏的坑的（课堂上很有说服力：比较两种划分下的验证成绩）。

### 训练和评估

和 5.3 完全一样，只是换成你的数据：

```bash
yolo detect train model=yolov8n.pt data=dataset/data.yaml imgsz=1024 epochs=60 batch=16 freeze=10 name=cat1
WEIGHTS=runs/detect/cat1/weights/best.pt NAME=cat1 SIZES="384x512 768x1024" bash tools/export_yolo.sh
python3 tools/eval_model.py dataset --model ~/yolo-export/yolov8n_768x1024.onnx --model ~/yolo-export/cat1_768x1024.onnx --conf 0.3,0.5,0.7
```

怎么判断结果：

| 你看到 | 可能说明 | 怎么办 |
|---|---|---|
| 新模型召回高了、误报没多 | 有效 | 选阈值，进入第 6 章 |
| 召回高了，误报也多了很多 | 阈值不对，或负样本不够 | 先扫阈值；还不行就补"没有猫"的图（尤其是误报的那些东西） |
| 和原版差不多 | 数据太少、太单一，或问题本来就不是"没见过" | 回 5.1：这个问题真的是训练能解决的吗？ |
| 比原版还差 | 标注有问题（类别号、框得偏）；或学习过头了 | 用 `label_sheet.py` 再看标注；减少 `epochs`；加 `freeze=10` |
| 验证成绩好得不像话 | 泄漏，或验证集太小 | 检查划分；加大验证集；用 `--val-after` 重来 |

**看错图**。不管数字多好看，把模型最错的那几张图打开看：它是在哪些画面上错的？是都在逆光、都在同一个角落、都是某种姿势？
**错误是有规律的，规律就是你下一轮要补的数据**。这就是下面这个循环。

### 数据飞轮

```
部署 → 相机继续攒"可疑画面"（samples.auto）→ 隔一阵看一遍、标注 → 加进数据集 → 重新训练 → 评估 → 部署
```

每一轮，模型会少犯一些错误，而你对"它还犯什么错"的理解更深一层。**这个循环比任何一次训练都重要。**
记得每一轮都**留一份新的考卷**（比如最新一周的数据），别用已经拿来训练的数据评估。

## 5.5 参数速查

| 想做什么 | 调哪个参数 |
|---|---|
| 显存不够（`CUDA out of memory`） | `batch` 调小；或 `imgsz` 调小 |
| 数据很少（<100 张有猫的） | `freeze=10`（甚至 `freeze=22`），`epochs` 少一点 |
| 数据比较多（>1000 张） | 可以不冻结，`epochs` 多一点 |
| 想让模型更看重小猫 | `imgsz` 调大（1024 → 1280）；数据里多放小猫 |
| 想接着上次训练 | `yolo detect train resume model=runs/detect/cat1/weights/last.pt` |
| 只想用 CPU | `device=cpu` |
| 训练过程的图（曲线、混淆矩阵） | 默认就会画，要联网下载一个字体；联网不了、或者不需要图，加 `plots=False` |

## 5.6 常见问题

见[附录 A](appendix.md#a-排错手册)的"电脑上"一节。最常见的三个：`CUDA out of memory`（调小 `batch`）、`torch.cuda.is_available()` 是 `False`（装的是 CPU 版 PyTorch）、
训练指标一直很低（标签的类别号不对）。

## 检查点

- [ ] 用练习数据集走通了：数据 → 训练 → 导出 → 评估，并且**打开拼图看了错图**
- [ ] 能解释 `found / missed / false` 以及召回率、精确率、AP50
- [ ] 能解释"为什么连拍的图不能随机分到两边"，并说出 `make_dataset.py` 是怎么避免的
- [ ] （有相机数据的话）至少标注了 100 张真实的画面，用 `label_sheet.py` 检查过
- [ ] 能说出这个实验里"阈值要重新选"的证据是什么

## 想一想

1. 压力测试里，模型在训练时没见过的房间里每张图有 2.75 个误报。如果你的相机**永远**看着同一个房间，这个数字对你有多大意义？什么情况下你的相机会"换房间"？
2. 为什么要保留一个"最新几天"的验证集，而不是一直用同一个？
3. 预标注的模型和被训练的模型有可能犯**同样的错**吗？如果有，用预标注来训练会让这种错误"自我强化"吗？人工检查在这里起什么作用？
4. 微调之后，模型对狗、人等别的类别会变差。对这台相机来说重要吗？什么情况下就重要了？
5. 假设你只有 30 张有猫的图。你会怎么做？（提示：合成数据、数据增强、冻结更多层、更小的 `epochs`，以及"现在不训练也是一个选项"。）

下一章：[部署到开发板](06-deploy.md)。
