# 第 6 章　部署到开发板

> **目标**：把第 5 章训出的模型变成板子上跑的 TensorRT 引擎；先验证、再切换；有对比数据；出了问题一分钟内回退。
> **需要**：第 5 章的 `best.pt`；开机、联网、能 `ssh` 的板子（项目已装好）；板子上能用 `sudo`。
> **时间**：1～2 小时，其中每个引擎的编译要等 10～14 分钟。

## 6.1 全景

```mermaid
flowchart TD
    A["电脑：best.pt"] -->|"export_yolo.sh<br/>WEIGHTS= NAME="| B["电脑：cat1_384x512.onnx<br/>cat1_768x1024.onnx"]
    B -->|"eval_model.py<br/>评估的是要上线的东西"| C{"够好吗"}
    C -->|"不够"| A2["回第 5 章：改数据"]
    C -->|"够"| D["scp 到板子的 models/"]
    D --> E["板子：停服务<br/>build_engine.sh 编译"]
    E --> F["板子：smoke_detect.py<br/>bench_yolo.py 验证"]
    F --> G["改 config.json<br/>启动服务"]
    G --> H["观察一段时间<br/>和旧模型对比"]
    H -->|"出问题"| I["回退：旧配置 + 重启"]
```

两条原则贯穿整章：

1. **评估要上线的那个东西**，不是训练时的那个。`best.pt` 的指标好，不代表导出的 ONNX、编译出的引擎一样好（尺寸变了、精度变了）。每一步都验证。
2. **永远留着回头路**：旧引擎文件不删、旧配置备份、每个模型有名字和记录。

## 6.2 在电脑上导出 ONNX

和第 4 章导出原版模型是同一个脚本，只是多告诉它两件事：训练出来的权重在哪（`WEIGHTS`），导出的文件叫什么（`NAME`）：

```bash
WEIGHTS=runs/detect/cat1/weights/best.pt NAME=cat1 SIZES="384x512 768x1024" bash tools/export_yolo.sh
```

`WEIGHTS` 用相对路径也行（脚本会先把它换成绝对路径，因为它接下来要进入自己的工作目录）。导出的文件在 `~/yolo-export/`：

```
wrote cat1_384x512.onnx
wrote cat1_768x1024.onnx
```

脚本打印的 `output shape(s) (1, 84, 4032)` 和 `(1, 84, 16128)` 要和第 4 章里原版模型的一模一样——**84 行没变，说明类别表还是 COCO 的 80 类**，程序不用改就能读。
如果这里不是 84，说明训练时类别表被改过，程序**读不对**（它按 COCO 的编号找 `cat`），回第 5 章。

**要导出哪几种尺寸？** 看你怎么用：

| 用法 | 引擎 | 说明 |
|---|---|---|
| 简单 | 只用 `384x512` 一个，配成 `engine` | 编译快（约 10 分钟）、运行快（整帧约 40 ms，可以每帧检测），识别距离近一些 |
| 看得远 | `768x1024` 作 `engine`，`384x512` 作 `track_engine` | 全图找猫用大的（慢，`max_fps: 4`），找到后贴着看用小的（快）。第 3 章讲过这个设计 |

我们建议先只做 `384x512`：几十分钟内就能走完整条链，之后再加大的。

## 6.3 复制到板子

```bash
scp ~/yolo-export/cat1_384x512.onnx <用户名>@<板子地址>:JetsonCatCam/models/
```

`models/` 不在 git 里（模型文件很大），板子上的项目目录里应该已经有这个文件夹；没有就 `mkdir -p ~/JetsonCatCam/models`。

## 6.4 在板子上编译引擎

```bash
ssh <用户名>@<板子地址>
cd ~/JetsonCatCam
sudo systemctl stop catcam                    # 先停服务：让编译独占内存和 GPU
bash tools/build_engine.sh 384x512 cat1       # models/cat1_384x512.onnx -> models/cat1_384x512.fp16.engine
```

> **为什么必须先停服务？** 板子的可用内存只有 150～250 MB，服务在跑时再起一个吃内存的程序，整块板子会抖，
> 服务里的"看门狗"（20 秒没画面就退出）会让它重启。编译本身也需要内存和整个 GPU：服务在跑时，编译会变慢，还可能选到更慢的内核（引擎质量更差）。

脚本调用的是 NVIDIA 的 `trtexec`：

```
/usr/src/tensorrt/bin/trtexec --onnx=cat1_384x512.onnx --fp16 --workspace=256 --saveEngine=cat1_384x512.fp16.engine --warmUp=500 --duration=5
```

它做了这些事（所以这么慢）：**读 ONNX → 合并层 → 对每一层试各种 GPU 内核、选最快的 → 用 FP16 → 序列化成引擎文件 → 跑 5 秒测速**。
`--workspace=256` 是允许它用的临时内存（MB），板子内存小，不能给多。

脚本只显示关键的几行（这是我们的 Nano 2GB 上编 `cat1_384x512` 的真实输出）：

```
[11/23/2026-19:57:11] [I] Engine built in 583.893 sec.
[11/23/2026-19:57:17] [I] Throughput: 38.5236 qps
[11/23/2026-19:57:17] [I] GPU Compute Time: min = 24.8397 ms, max = 29.6792 ms, mean = 25.5886 ms, median = 25.3821 ms, percentile(99%) = 29.2126 ms
[11/23/2026-19:57:17] [I] Total GPU Compute Time: 4.96419 s
&&&& PASSED TensorRT.trtexec [TensorRT v8001] # /usr/src/tensorrt/bin/trtexec --onnx=cat1_384x512.onnx --fp16 --workspace=256 --saveEngine=cat1_384x512.fp16.engine --warmUp=500 --duration=5
-rw-rw-r-- 1 user user 17602881 11月 23 19:57 cat1_384x512.fp16.engine
use it with:  "detector": {"type": "yolo", "engine": "models/cat1_384x512.fp16.engine"}
```

**耗时**（服务停着、板子独占时实测）：384×512 用了 **584 秒（不到 10 分钟）**，768×1024 用了 **803 秒（约 13 分钟）**。
更早在服务还在跑、`nice` 低优先级的情况下编 768×1024，也是 803 秒，但日志里多了一条 `Skipping tactic ... due to oom error`（内存不够，TensorRT 跳过了一些优化方案，引擎可能不是最快的）；
这次停了服务，这条警告没有出现。
**编译期间 GPU 长时间满载，供电不够的板子会重启**，所以这时候别拔排线、别接别的 USB 设备、别动电源线。

`GPU Compute Time` 是网络本身的耗时：这次 384×512 的 `mean` 是 25.6 ms，768×1024 的是 92.7 ms，和原版引擎（约 24 ms、约 95 ms）几乎一样——
**你训练的模型结构没变，所以耗时应该和原版几乎一样**，这是一个检查：差得多就有问题。

出错时：

| 现象 | 办法 |
|---|---|
| 一开始就失败，报解析 ONNX 的错 | ONNX 导出方式不对（必须静态形状、`opset=12`），回电脑上用 `export_yolo.sh` 重新导出 |
| 进程被杀、板子卡住 | 内存不够：确认服务已停，关桌面（`sudo systemctl isolate multi-user.target`），别同时开别的程序 |
| 板子重启 | 供电，见第 2 章 |

## 6.5 先验证，再上线

服务还停着，先在命令行里验证这个引擎。

**① 冒烟测试**：对几张图跑一遍，看结果和耗时（`smoke_detect.py` 报告所有类别）：

```bash
python3 tools/smoke_detect.py --engine models/cat1_384x512.fp16.engine \
    ~/val-set/images/val/demo_val_0002.jpg ~/val-set/images/val/demo_val_0005.jpg
```

```
detector ready in 7.9 s
demo_val_0002.jpg: 2 detections, 69.6 ms/image (incl. file decode): cat 0.99, cat 0.88
demo_val_0005.jpg: 1 detections, 54.5 ms/image (incl. file decode): cat 0.67
```

引擎加载用了 7.9 秒；两张图各检出 2 只和 1 只猫，分数和电脑上用 ONNX 看到的一致。（`ms/image` 包含读 JPEG 和缩放，所以比下面"网络"那一段大。）

**② 测速**（耗时拆成"准备 / 网络 / 解码"三段，并显示占了多少内存）。旧引擎和新引擎各测一次，对着看：

```bash
python3 tools/bench_yolo.py models/yolov8n_384x512.fp16.engine --frame 640x480     # 旧
python3 tools/bench_yolo.py models/cat1_384x512.fp16.engine --frame 640x480        # 新
```

```
engine input 512x384, frame 640x480, memory taken: 1156 MB of the board's (RSS +1328 MB)
prepare 7.9 ms   network 28.4 ms   decode 0.3 ms   total 36.5 ms (27.4 per second)      ← 旧
engine input 512x384, frame 640x480, memory taken: 1152 MB of the board's (RSS +1322 MB)
prepare 7.2 ms   network 26.9 ms   decode 0.2 ms   total 34.4 ms (29.1 per second)      ← 新
```

**两个几乎一样快**：模型的结构没变，只是权重不同。768×1024 的引擎也一样（整帧 115.0 ms 对 116.1 ms，约 8.7 次/秒）。
还有一个数字值得停下来看：**`memory taken` 约 1150 MB**——一个 TensorRT 进程（CUDA 和 TensorRT 的库，加上引擎）就要占这么多。
这就是为什么服务在跑时不能再起第二个（第 2 章说过），也是为什么编译和评估前要先停服务。

**③ 在板子上评估**：这是最有用的一步。把验证集（只要 `images/val`、`labels/val`，几十张）拷过来，用和电脑上一样的命令评估引擎：

```bash
# 电脑上：
ssh <用户名>@<板子地址> 'mkdir -p ~/val-set/images ~/val-set/labels'
scp -r dataset/images/val <用户名>@<板子地址>:val-set/images/
scp -r dataset/labels/val <用户名>@<板子地址>:val-set/labels/

# 板子上（服务还停着）：
cd ~/JetsonCatCam
python3 tools/eval_model.py ~/val-set \
    --model models/yolov8n_384x512.fp16.engine --model models/cat1_384x512.fp16.engine \
    --model models/yolov8n_768x1024.fp16.engine --model models/cat1_768x1024.fp16.engine --conf 0.3,0.5
```

四个引擎、40 张图，整个评估在板子上用了 27 秒。我们得到的（只摘阈值 0.3 的两张表；`0.5` 的在同一次输出里）：

```
40 pictures (4 without a cat), 39 cats; a report is right when its box overlaps a marked cat by 0.50 or more

reports of conf 0.30 or more:
model                AP50  found  missed  false    recall precision  false/picture
yolov8n_384x512     0.311      8      31      1     20.5%     88.9%           0.03
cat1_384x512        0.923     35       4      0     89.7%    100.0%           0.00
yolov8n_768x1024    0.577     15      24      1     38.5%     93.8%           0.03
cat1_768x1024       1.000     39       0      0    100.0%    100.0%           0.00

recall by the width of the cat in the picture (found / marked):
model                          <5%          5-10%         10-20%          >=20%
yolov8n_384x512         0.0% (0/4)    0.0% (0/11)   17.6% (3/17)    71.4% (5/7)
cat1_384x512           75.0% (3/4)  90.9% (10/11)  88.2% (15/17)   100.0% (7/7)
yolov8n_768x1024        0.0% (0/4)    0.0% (0/11)  64.7% (11/17)    57.1% (4/7)
cat1_768x1024         100.0% (4/4) 100.0% (11/11) 100.0% (17/17)   100.0% (7/7)
```

拿它和第 5 章在电脑上用 ONNX（FP32）评的同一批图对照：

| 模型 | 电脑 ONNX：AP50 / found / false | 板子 TensorRT FP16：AP50 / found / false |
|---|---|---|
| 原版 384×512 | 0.309 / 7 / 1 | 0.311 / 8 / 1 |
| cat1 384×512 | 0.923 / 35 / 0 | 0.923 / 35 / 0 |
| 原版 768×1024 | 0.574 / 15 / 1 | 0.577 / 15 / 1 |
| cat1 768×1024 | 1.000 / 39 / 0 | 1.000 / 39 / 0 |

**新模型的数字完全一样，原版的只差一两个框**（FP16 和 FP32 的细微差别）。这就是"导出 → 编译"这条链没出问题的证据。
**差得很多**（比如 AP50 掉了十个点）则说明这条链上出了问题（拷错了文件、ONNX 没导对、引擎是旧的），
这时上线只会得到一个更糟的相机，而且你很难知道为什么。

## 6.6 选阈值，然后切换

**换了模型，阈值要重新选。** 这是微调最常见的坑。第 5 章的练习里，微调后模型对猫的分数普遍升到 0.9 以上，
同时对背景里的杂物也给出 0.3～0.7 的分——原来的 `min_conf: 0.3` 会让相机满屏都是误报（我们的实测：一个没见过的房间里，0.3 时每张图 2.75 个误报；调到 0.7 降到 0.10 个）。
在你的验证集上用 `eval_model.py --conf` 扫几个阈值，选一个**在你能接受的误报率下召回最高**的。

### 先试一下，不动线上的配置

在真的改线上配置之前，可以用一份**试用配置**把相机程序在前台跑一次：换一个端口、换一个数据目录，线上的配置、数据和服务都不受影响
（摄像头同一时刻只能被一个程序用，所以服务要先是停着的）：

```bash
cd ~/JetsonCatCam
cp config.json config.try.json
nano config.try.json     # 改三处："port": 8081，"data_dir": "/tmp/try-data"，"detector" 里的引擎文件
python3 -m catcam --backend jetson --config config.try.json     # 前台运行，浏览器开 http://<板子地址>:8081；Ctrl+C 退出
```

（`data_dir` 换了，会生成一个新的访问口令，启动时打印在屏幕上。）

我们这样试了两次：一次用 `cat1` 的两个引擎（768×1024 找、384×512 跟），一次用原版的两个引擎。每次都在程序启动后量"到出画面用了多久"，看三次状态，再停掉：

| | 启动到出画面 | 视频帧率 | 检测耗时（滑动平均） | 剩余可用内存 | 退出 |
|---|---|---|---|---|---|
| `cat1` 的两个引擎 | 14.5 秒 | 10.5～10.7 帧/秒 | 160～178 ms | 188 MB | 正常（退出码 0） |
| 原版的两个引擎 | 20.1 秒 | 10.7～10.8 帧/秒 | 158～177 ms | 153 MB | 正常（退出码 0） |

两边几乎一样：新模型没有让程序更慢或更占内存。启动时间的差别（14.5 对 20.1 秒）多半是文件缓存——新引擎刚编完、还在内存缓存里，旧引擎要从 SD 卡读，别把它当成新引擎更快。
（可用内存只剩一百多 MB，再次说明这块板子上"一次只跑一个"。）

试得没问题，再改线上的配置（先备份）：

```bash
cd ~/JetsonCatCam
cp config.json config.json.before-cat1
nano config.json
```

```json
"detector": {"type": "yolo", "engine": "models/cat1_384x512.fp16.engine", "min_conf": 0.6, "max_fps": 10}
```

（`min_conf` 填你自己选的值；`max_fps` 384×512 的引擎可以设 10～15，768×1024 的设 4。）
如果你同时用大小两个引擎（找 + 跟）：

```json
"detector": {"type": "yolo", "engine": "models/cat1_768x1024.fp16.engine", "min_conf": 0.6, "max_fps": 4,
             "track_engine": "models/cat1_384x512.fp16.engine", "track_conf": 0.3}
```

注意 `track_conf`（跟踪时"多不确定也认"，默认 0.15）也是个阈值，同样会受分数分布变化的影响，要一起重选。

然后启动服务，看日志：

```bash
sudo systemctl start catcam
journalctl -u catcam -f
```

网页会先显示"启动中……"：程序在加载引擎（我们量到加载两个编好的引擎要 14～20 秒；只有**第一次编译**才要十几分钟）。出来画面后，打开**检测诊断**，看看猫有没有被框住、灰框和别的框是什么情况。

## 6.7 观察和对比

别装上就走。至少观察一两天，并且**拿数据说话**：

- **离线对比（最好）**：把同一批画面分别用新旧引擎评估。画面最好是相机在真实使用中存下来的样本，而且**是训练之后才拍的**。第 5 章讲过怎么留一份"考卷"。
- **现场对比**：看历史页里的事件：有没有"进入"得不合理的（靠垫、玩偶）？有没有该有而没有的（你亲眼看到猫在沙发上，历史里没有）？
  打开 `samples.auto`，看新模型漏掉的是什么。
- **做个记录**：一张简单的表，贴在 `models/` 里或你的笔记里——

| 日期 | 模型 | 引擎 | `min_conf` | 训练数据（张数、日期） | 验证集上 AP50 / 召回 / 精确率 | 现场观察 | 决定 |
|---|---|---|---|---|---|---|---|
| （填你自己的） | cat1 | 384x512 | 0.6 | N 张，从哪天到哪天 | … / … / … | 观察了几天，误报几次，漏几次 | 保留 / 回退 |

**模型会"老化"**：猫长大了，家具换了位置，换季光线不同——一个月前训的模型，今天可能不如当时。把"攒新的难例、重新训练"当成一个定期的小任务（第 7 章练习 11）。

## 6.8 回退

新模型不行就退回去，**不需要重新编译任何东西**，因为旧引擎文件还在：

```bash
cd ~/JetsonCatCam
cp config.json.before-cat1 config.json
sudo systemctl restart catcam
```

约半分钟。**能这么快，是因为你在换之前做了备份、没删旧引擎。** 如果忘了备份：配置里的 `detector.engine` 改回旧文件名就行（`config.json.bak` 只保存"最近一次保存区域之前"的那一版，别指望它）。

## 6.9 模型的命名和记录（一个小习惯）

- 名字带版本：`cat1`、`cat2`……不要叫 `best`、`final`、`final2`、`final_真的`。
- 每个版本留一个小文本说明：用了哪些数据（多少张、哪几天）、训练命令、验证数字、上线日期。半年后你会感谢自己。
- 引擎和 ONNX 都留着（引擎只对编译它的那种 GPU 和 TensorRT 版本有效；回退要用旧引擎）。
- 训练用的数据集和 `runs/` 里的结果也留着（体积不大）；**它们含你家的照片，别提交到 git、别上传**（`.gitignore` 里已经排除了 `models/`、`data/`，数据集和 `runs/` 请你自己注意）。

## 6.10 常见问题

| 现象 | 原因和办法 |
|---|---|
| 日志：`cannot load TensorRT engine ... (built with another TensorRT version or for another GPU?)` | 引擎是在另一种 GPU 或另一个 TensorRT 版本上编译的（或者这块板子的系统升级过）。**在这块板子上重新编译** |
| 屏幕上有一行 `[TensorRT] WARNING: Using an engine plan file across different models of devices is not recommended and is likely to affect performance or even cause errors.` | 这个引擎不是在这种设备上编的。我们的板子上有两个较早编的引擎会打印它，后来编的不会；它们仍然能加载、结果也正常。能用，但 TensorRT 明确说不推荐——最稳妥是在这块板子上重新编一次 |
| 日志：`engine needs static shapes` | ONNX 导出时用了动态形状，重新导出 |
| 换了模型后到处是"猫" | 阈值没重选，见 6.6 |
| 换了模型后什么都认不出来 | 路径写错（日志里看加载的是哪个文件）；类别表不是 80 类；阈值定得太高 |
| 引擎编译成功，但画面卡、帧率低 | 大引擎 + `max_fps` 太高。768×1024 设 4；384×512 设 10～15 |
| 想同时留着几个模型，随时切 | 每个模型一个配置文件（`config.cat1.json`），启动时用 `--config` 指定；或者就改 `detector.engine` 再重启，反正 30 秒 |

## 检查点

- [ ] 导出的 ONNX 输出形状是 `(1, 84, N)`
- [ ] 板子上的引擎编译成功，`bench_yolo.py` 的耗时和旧引擎相近
- [ ] 板子上 `eval_model.py` 的数字和电脑上用 ONNX 评的接近
- [ ] 自己选了阈值，并能说出为什么选它
- [ ] 切换后相机正常工作，能在一分钟内回退（真的试过一次回退）
- [ ] 留了一份记录：模型、数据、阈值、对比数字

## 想一想

1. 为什么评估要在"要上线的那个东西"（引擎）上做，而不只是看训练时的指标？有哪几个环节可能让数字变坏？
2. 同一份 ONNX，在你的板子上编出来的引擎，能拷给同学的另一块板子用吗？如果板子型号、JetPack 版本都一样呢？（课本上的答案和你亲手试的结果可能不一样——试试，并说明为什么。）
3. 你的新模型把"认出来的比例"从 40% 提到了 85%，但每天会多出 3 次靠垫的误报。你会上线吗？这取决于什么？
4. 如果要给 20 块板子都部署这个模型，你会怎么安排？哪些步骤可以并行、哪些必须在每块板子上各做一遍？

下一章：[练习与进阶](07-exercises.md)。
