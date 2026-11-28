# 附录

- [A. 排错手册](#a-排错手册)
- [B. 命令速查](#b-命令速查)
- [C. 文件和目录速查](#c-文件和目录速查)
- [D. 术语表](#d-术语表)
- [E. 从一块空白的板子开始](#e-从一块空白的板子开始)

## A. 排错手册

先判断问题出在**哪一段**：摄像头 → 检测 → 状态机 → 存储/网页，每一段都有自己的症状。对不上号时，先看日志（`journalctl -u catcam -n 80 --no-pager`），再打开网页的"检测诊断"。

### 电脑上（模拟、训练、导出）

| 现象 | 原因和办法 |
|---|---|
| `ModuleNotFoundError: No module named 'catcam'` | 没在项目目录里运行（有 `catcam/` 文件夹的那一层） |
| `tools/*.py` 报 `No module named 'cv2'` 或 `numpy` | 没激活装了它们的 Python 环境（提示符前没有 `(…)`） |
| 网页有文字没画面 | 没装 `opencv-python-headless` |
| SQLite 报错、历史库打不开（WSL） | 项目放在了 `/mnt/c`、`/mnt/d`，挪到 Linux 自己的目录（`~`） |
| `torch.cuda.is_available()` 是 `False` | 装的是 CPU 版 PyTorch（Windows 上直接 `pip install ultralytics` 就是这样）。去 [pytorch.org](https://pytorch.org) 按你的 CUDA 版本装 GPU 版。RTX 50 系列显卡需要 CUDA 12.8 以上的版本（`cu128`） |
| `CUDA out of memory` | 调小 `batch`（16 → 8 → 4），或者调小 `imgsz` |
| 训练卡在开头不动（Windows） | 加 `workers=0`（Windows 上多进程读数据常出问题） |
| 训练一开始就联网卡很久，或有一堆"offline / unable to download"警告 | ultralytics 会尝试下载字体、`yolo11n.pt`（做混合精度检查）。联网失败只是警告，会自动跳过；加 `plots=False` 能少一些联网。国内网络下载 `yolov8n.pt` 慢，可以先在能访问的机器上下好放到当前目录 |
| `Dataset ... images not found` 或 `No labels found` | `data.yaml` 里的路径不对，或者图片和标签的文件夹结构不是 `images/train`、`labels/train` 那样一一对应。用 `make_dataset.py` 生成就不会错 |
| 训练指标一直很低，标签看着没问题 | 类别号不对：标注工具里 `cat` 是 0，但我们用的是 COCO 的编号（15）。`make_dataset.py --cat-is 0` |
| OpenCV 读不了中文路径的图片（Windows） | 路径里别用中文和空格；放到纯英文路径下 |
| `export_yolo.sh` 装包很慢或失败 | 脚本会建独立环境并从 PyTorch 官方源装 CPU 版 PyTorch。网络慢时，换成能用的镜像，或在已经装好 ultralytics 的环境里直接用 Python 调用 `YOLO(权重).export(format="onnx", imgsz=(高, 宽), opset=12, simplify=True, dynamic=False, batch=1)` |
| `eval_model.py` 说 `no pictures in ...` | `数据集/images/val` 是空的，或者 `--split` 写错了 |
| 评估数字好得离谱 | 先怀疑泄漏：同一段连拍的画面分到了训练集和验证集两边。用 `make_dataset.py` 划分（它按时间成组），或用 `--val-after` |
| 评估数字很好，实际用起来很差 | 看图！`label_sheet.py --model` 把模型的框画出来。多半是模型学到了捷径（背景、贴图的痕迹），或者验证集和真实使用差得太远 |

### 板子上（部署、运行）

| 现象 | 原因和办法 |
|---|---|
| 编译引擎时报 `trtexec: command not found` | 它在 `/usr/src/tensorrt/bin/trtexec`，不在 PATH 里；`tools/build_engine.sh` 用的是完整路径 |
| 编译引擎时进程被杀、板子卡死 | 内存不够：先 `sudo systemctl stop catcam`，必要时关掉桌面（`sudo systemctl isolate multi-user.target`），别同时做别的事 |
| 编译引擎时报解析 ONNX 的错 | 导出方式不对：必须是静态形状、`opset=12`（第 4 章）。回电脑上用 `tools/export_yolo.sh` 重新导出 |
| 编译引擎时板子重启 | 供电不够（编译时 GPU 满载很久）。换更好的电源和线，别在编译时接别的 USB 设备 |
| 程序报 `cannot load TensorRT engine ... built with another TensorRT version or for another GPU?` | 引擎是在另一种 GPU 或另一个 TensorRT 版本上编译的。**在这块板子上重新编译** |
| 程序报 `engine needs static shapes` | ONNX 导出时用了动态形状。重新导出（`dynamic=False`） |
| 换了模型后到处是"猫"（靠垫、画框都认成猫） | 微调后猫的分数整体变高，原来的 `min_conf: 0.3` 太低了。用 `eval_model.py --conf` 在你的验证集上重选（第 6 章） |
| 换了模型后什么都认不出 | 类别表不是 COCO 的 80 类（程序里按 COCO 编号找 `cat`）；或者引擎文件路径写错。看日志里加载的是哪个文件 |
| 服务老是重启 | `journalctl -u catcam` 里找 `camera: no frames for 20 s`（摄像头断流：排线、供电）或内存不足（`dmesg \| tail`） |
| 板子过一阵自己重启 | 多半是供电；`dmesg \| grep "OC ALARM"`、`grep 'PMC reset source' /var/log/syslog*`；调低 `detector.max_fps` |
| 在板子上跑 `smoke_detect.py` 时服务出问题 | 服务在运行时不要再起 TensorRT 程序：先 `sudo systemctl stop catcam` |

## B. 命令速查

### 电脑（项目目录里）

```bash
python3 -m catcam --backend fake                    # 模拟相机，浏览器打开 http://localhost:8080
python3 -m catcam code                              # 显示访问口令
python3 -m unittest discover -s tests               # 全部测试
python3 tools/seed_demo.py                          # 给模拟相机灌三周历史（启动前，数据库为空时）
python3 tools/make_tutorial_gifs.py                 # 重画教程里讲原理的三个动图（要较新的 Pillow、numpy、中文字体）

bash tools/export_yolo.sh                           # 导出 YOLOv8n 的 ONNX（默认四种尺寸）
WEIGHTS=runs/detect/cat1/weights/best.pt NAME=cat1 SIZES="384x512 768x1024" bash tools/export_yolo.sh

python3 tools/range_test.py 房间.jpg 猫*.jpg --degrade --places 6 --pipe 1024x768:模型.onnx
python3 tools/track_sim.py 房间.jpg 猫1.jpg 猫2.jpg --big 大.onnx --small 小.onnx --distance 4 --speed 1.0

python3 tools/make_demo_dataset.py --rooms 房间*.jpg --cats 猫*.jpg --detector 模型.onnx --out demo
python3 tools/make_dataset.py 图片目录 --labels 标签目录 --out dataset [--val-after 20261125] [--cat-is 0]
python3 tools/label_sheet.py dataset/images/val [--model 模型.onnx --conf 0.3] --out sheet.jpg
python3 tools/eval_model.py dataset --model 旧.onnx --model 新.onnx --conf 0.3,0.5

yolo detect predict model=yolov8x.pt source=图片目录 imgsz=1280 conf=0.25 classes=15 save=False save_txt=True name=prelabel
yolo detect train model=yolov8n.pt data=dataset/data.yaml imgsz=1024 epochs=60 batch=16 freeze=10 name=cat1
yolo detect val model=runs/detect/cat1/weights/best.pt data=dataset/data.yaml imgsz=1024
```

### 板子

```bash
sudo systemctl status|stop|start|restart catcam     # 服务
journalctl -u catcam -f                             # 日志，Ctrl+C 退出
python3 -m catcam code | new-code                   # 口令

bash tools/build_engine.sh 384x512 cat1             # models/cat1_384x512.onnx -> cat1_384x512.fp16.engine（先停服务）
python3 tools/smoke_detect.py --engine models/cat1_384x512.fp16.engine 图片.jpg
python3 tools/bench_yolo.py models/cat1_384x512.fp16.engine --frame 640x480
python3 tools/eval_model.py ~/val-set --model models/旧.fp16.engine --model models/cat1_384x512.fp16.engine
bash tools/power_watch.sh 120                       # 数过流告警

dmesg | grep "OC ALARM"                             # 过流告警（供电）
grep 'PMC reset source' /var/log/syslog*            # 上几次开机是怎么重启的
```

## C. 文件和目录速查

| 路径 | 是什么 | 在 git 里吗 |
|---|---|---|
| `config.json` | 你的配置（区域也在里面） | 否（`config.example.json` 是样板） |
| `data/catcam.db` | 事件历史库（SQLite） | 否 |
| `data/snapshots/` | 事件照片 | 否 |
| `data/samples/`、`data/samples/auto/` | 样本：`.jpg` 原始画面 + `.json` 模型当时的判断 | 否 |
| `data/access_code`、`data/secret` | 访问口令、签名密钥 | 否 |
| `models/` | ONNX 和 TensorRT 引擎（板子上）；`.rknn`（Rockchip） | 否 |
| `runs/detect/<名字>/` | 训练的结果：`weights/best.pt`、`last.pt`、`results.csv`、`args.yaml` | 否 |
| `~/yolo-export/` | `export_yolo.sh` 的工作目录：独立的 Python 环境和导出的 ONNX | 否 |
| `dataset/` | `make_dataset.py` 生成的数据集：`images/`、`labels/`、`data.yaml` | 否（含你家的照片，别提交！） |

## D. 术语表

**AP / AP50 / mAP**　综合衡量一个检测模型的单一数字：把置信度阈值从高扫到低，画出"精确率—召回率"曲线，曲线下的面积就是 AP。
AP50 表示"框和真实的框重叠 50% 以上算对"。mAP 是对各类别平均（我们只有一个类别 `cat`，所以 AP50 就是 mAP50）。**好处是不依赖某个具体阈值**，适合比较模型。

**batch / epoch**　batch：一次喂给网络的图片数。epoch：把整个训练集过一遍。训练 60 个 epoch = 每张图平均被看 60 次（每次增强都不同）。

**COCO**　一个常用的目标检测数据集，80 个类别，`cat` 是第 15 类（从 0 数）。YOLOv8n 的预训练权重就是在 COCO 上训的。

**CSI**　摄像头串行接口（Camera Serial Interface）。树莓派摄像头和 Jetson Nano 的摄像头口都是 CSI。

**debounce（防抖）**　把"忽而在、忽而不在"的原始信号，整理成稳定的事件。`ZoneTracker` 做的就是这个（第 3 章）。

**掉电复位 / OC ALARM**　这块板子在供电不足、GPU 满载时会掉电复位；内核会打 `soctherm: OC ALARM`（过流告警），说明板子在给自己限流。

**engine（引擎）**　TensorRT 把 ONNX 针对某一种 GPU 优化后的文件（`.engine`）。**只能在编译它的那种 GPU 和 TensorRT 版本上用。**

**fine-tune / transfer learning（微调 / 迁移学习）**　不从零开始训练，而是拿别人在大数据集上训好的权重当起点，用你自己的少量数据继续训。数据少的时候几乎总是该这么做。

**FP16**　半精度浮点数。计算比 FP32 快、占内存少，精度略低。我们的引擎都用 FP16。

**freeze（冻结）**　训练时让网络的一部分（比如前 10 层主干）保持不动，只训练后面的部分。数据少时能减少过拟合、加快训练。

**IoU（交并比）**　两个框重叠部分的面积 ÷ 合起来的面积，0～1。"框得准不准"的标准度量；NMS 和评估都用它。

**letterbox**　把图片等比缩放，塞进网络要求的固定大小，空出来的地方补灰色，不拉伸变形。

**MJPEG**　一个永不结束的 HTTP 响应，里面是一张接一张的 JPEG，浏览器的 `<img>` 就能播。网页上的实时视频用的就是它。

**mutation（变异）/ 存活的变异体**　故意改动代码的一个小地方（比如把 `>=` 改成 `>`），看测试会不会失败。测试没失败，说明这个地方没有被测试守住。

**NMS（非极大值抑制）**　同一个物体周围网络会给出一堆重叠的框，NMS 只留分数最高的，去掉和它重叠太多的。

**ONNX**　开放的神经网络交换格式，各种框架（PyTorch、TensorFlow）训的模型都能导成它，各种推理引擎（TensorRT、onnxruntime、RKNN）都能读它。

**overfitting（过拟合）**　模型把训练集"背下来"了：训练集上很好，没见过的图上很差。典型迹象：训练损失一直降，验证损失不降甚至升；或者验证集上好、真实使用时差。

**precision / recall（精确率 / 召回率）**　精确率 = 报出来的猫里有多少是真的（1 − 误报比例）；召回率 = 真的猫里有多少被报出来了（1 − 漏报比例）。两者此消彼长，由置信度阈值调节。

**stride（步长）**　网络某一层的一个格子对应输入图上的多少像素。YOLOv8 在步长 8、16、32 三个尺度上出框，所以 `N = 各尺度格子数之和`（第 4 章）。

**TensorRT / trtexec**　NVIDIA 的推理优化库 / 它自带的命令行工具，我们用 `trtexec` 把 ONNX 编译成引擎。

**validation（验证集）**　训练时不参与学习、专门用来"考试"的数据。**它必须是模型没见过、也不能"半见过"的**（比如同一段连拍的前后几张）。

**watchdog（看门狗）**　一个监视者：超过一段时间没有"心跳"（这里是摄像头 20 秒没有新画面），就让程序退出重启。

**WAL**　SQLite 的"先写日志再合并"模式，断电后不会留下写了一半的数据。我们的历史库用它。

## E. 从一块空白的板子开始

拿到的是预装好的套件，这一节用不到。只有一块空板子的话，下面是我们自己装这台相机用的步骤（JetPack 4.6、Python 3.6）。
都在我们的板子上做过；**每一步都会遇到网络和镜像的细节，对不上的地方以 NVIDIA 和 jetson-inference 的官方文档为准。**

**1. 烧录系统。** 用 NVIDIA 官方的 **JetPack 4.6** 的 Jetson Nano 2GB 开发套件 SD 卡镜像（约 6.5 GB），用 balenaEtcher 之类的工具写进 SD 卡：

```
https://developer.nvidia.com/embedded/l4t/r32_release_v6.1/jeston_nano_2gb/jetson-nano-2gb-jp46-sd-card-image.zip
```

（目录名里的 `jeston` 是 NVIDIA 的笔误，别"纠正"它。）**为什么特意用 4.6 而不是更新的 4.6.1 镜像？** 我们这块较早出厂的 2GB 板子，用 4.6.1 的镜像首次开机时，设置向导会崩溃
（"Installation failed … unrecoverable error"，然后掉进一个叫 other 的用户的登录界面）；换成 4.6 的镜像就好了。你的板子可能没有这个问题，但遇到了就知道怎么办。

**2. 首次开机。** 接显示器、键盘和网线，插上电源，按向导设置语言、键盘、用户名和密码。进系统后确认联网。

**3. 装依赖和 jetson-inference。** 项目的 CSI 摄像头采集走 OpenCV，但检测网络（SSD）和 Python 里的 `jetson.utils`（CUDA 内存）需要 jetson-inference。
我们的做法是绕开它官方的"一键脚本"（那个脚本要从 box.com 下载模型，常常打不开）：自己装依赖、从 GitHub 镜像下 SSD 模型，再用 `-DBUILD_DEPS=NO` 编译：

```bash
sudo apt-get update
sudo apt-get install -y dialog libpython3-dev python3-numpy libglew-dev glew-utils \
    libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev libglib2.0-dev qtbase5-dev

git clone --recursive --depth=1 -b L4T-R32.7.1 https://github.com/dusty-nv/jetson-inference ~/jetson-inference

# SSD-Mobilenet-v2 的模型文件，从 GitHub 镜像下载，解压到 data/networks
cd ~ && wget -c https://github.com/dusty-nv/jetson-inference/releases/download/model-mirror-190618/SSD-Mobilenet-v2.tar.gz
tar -xzf SSD-Mobilenet-v2.tar.gz -C ~/jetson-inference/data/networks

mkdir -p ~/jetson-inference/build && cd ~/jetson-inference/build
cmake -DBUILD_DEPS=NO ../
make -j2                      # 2GB 的板子，-j2：并行多了会内存不足
sudo make install && sudo ldconfig
```

（我们的板子是 JetPack 4.6，装的是 `L4T-R32.7.1` 分支，实测可用。）我们这次装下来：装依赖约 2 分钟，下模型约 20 秒，`make` 约 4 分钟，**一共不到 10 分钟**（`git clone` 的时间不算）。
验证：`python3 -c "import jetson.inference, jetson.utils; print('ok')"`。

**4. 装项目。**

```bash
git clone <仓库地址> ~/JetsonCatCam && cd ~/JetsonCatCam
cp config.example.json config.json         # 把 camera 改成 CSI（见 README"使用 CSI 摄像头"），zones 之后在网页里画
python3 -m catcam --backend jetson          # 先前台跑一次，看日志；第一次会为 ssd-mobilenet-v2 构建引擎，要等几分钟
```

**5. 开机自启，关桌面，改名字**（都要 `sudo`）：

```bash
sudo bash deploy/install-service.sh                 # 装成 systemd 服务
sudo systemctl set-default multi-user.target        # 不起桌面，省约 70 MB 内存
sudo bash deploy/set-hostname.sh catcam             # 局域网里用 catcam.local
```

**6. 换成 YOLO 引擎**（可选，识别距离更远）：第 4 章导出 ONNX，第 6 章在板子上编译引擎。

---

回到[教程首页](README.md)。
