# JetsonCatCam

[English](#english) · [中文](#中文说明)

## English

A local AI cat camera for one fixed spot, running on a Jetson Nano 2GB. Nothing goes to the cloud: you watch it from a phone or computer browser.

> The web app, the tutorial and the detailed documentation are in Chinese. This section is a summary.

### What it does

- Live view in the browser. Draw **zones** (sofa, food bowl, cat tree…) with your finger right on the picture; they apply as soon as you save.
- Logs when the cat enters or leaves a zone, keeps a photo of each entry, and can send a push notification to your phone.
- **History**: time spent in each zone per day, where the cat was through the day, photos of each appearance, CSV export.
- Protected by an access code. It can be added to a phone's home screen like an app.
- No training needed: it uses COCO-pretrained detectors, which include `cat` (jetson-inference `ssd-mobilenet-v2` by default, or the more accurate YOLOv8n with TensorRT). You can also [train a model on your own cat](docs/tutorial/05-train.md).

### How far it is tested

- On a real Nano 2GB: CSI camera capture, YOLOv8n TensorRT engines (about 40 / 72 / 122 ms per frame for 384×512 / 576×768 / 768×1024 inputs), and auto-start after a power cycle.
- Distance is the main limit. In tests with cat photos pasted into room pictures, the first setup found a cat 3 m away in only about 30% of trials; a bigger engine plus zooming into the drawn zones raised this to 50–100% at 3–5 m. This has not been verified with a real cat beyond 3 m.
- Not verified yet: push notifications against a real push service, and a training run on real footage of a real cat.

### Quick start

You need JetPack 4.6 (L4T R32.6/32.7, Python 3.6), the `L4T-R32.7.1` branch of [jetson-inference](https://github.com/dusty-nv/jetson-inference) with its Python bindings, a camera (Raspberry Pi Camera V2 / NoIR V2 on CSI, or USB) and a 5 V / 3 A power supply.

```bash
git clone https://github.com/kaienzhou/JetsonCatCam && cd JetsonCatCam
cp config.example.json config.json    # set the camera and zones for your room
python3 -m catcam --backend jetson
```

The first start builds the detector engine, which takes a few minutes (about 280 s on the board), and prints an access code (`python3 -m catcam code` shows it again). Then open `http://<jetson-ip>:8080`. The connection is plain HTTP, so use it only on a network you trust.

No Jetson? The same web app runs on a PC with a simulated cat (OpenCV is needed for the picture):

```bash
cp config.example.json config.json
python3 -m catcam --backend fake
```

### Documentation

- [Tutorial](docs/tutorial/README.md) (Chinese): run it on a PC, use it on the board, how it works, train your own model and deploy it with TensorRT, with exercises and a [teacher guide](docs/tutorial/teacher-guide.md).
- [Rockchip RK3588 route](docs/rockchip.md) (Chinese): the model conversion tools are ready; not yet run on real hardware.

### License

The code in this repository is MIT ([LICENSE](LICENSE)); it contains no model weights or engines. YOLOv8n comes from Ultralytics under AGPL-3.0 (a commercial license is available). A kit shipped with prebuilt engines is distributed as a whole under AGPL-3.0, with the license and corresponding source on its SD card (see the [master card checklist](docs/kit/master-card.md)). This is not legal advice.

---

## 中文说明

固定机位的本地 AI 猫咪相机，跑在 Jetson Nano 2GB 上。不上云，手机浏览器直接看。

- 手机或电脑浏览器里看实时画面，用手指直接在画面上**画区域**（沙发、食盆、猫爬架……），保存后马上生效
- 猫进入或离开区域时记录事件，进入时还会留一张照片，可推送到手机
- **历史记录**：每天各区域停留多久、一天里什么时候在哪、每次出现的照片，可导出 CSV
- 要**访问口令**才能看；网页可以添加到手机主屏幕，当 App 用
- 检测用 COCO 预训练模型（含 `cat` 类），**不需要自己训练**：默认的 jetson-inference `ssd-mobilenet-v2`，或精度更好的 YOLOv8n（TensorRT）；想更懂你家的猫，也可以用相机攒下的画面[自己训练并部署模型](docs/tutorial/05-train.md)

**想学怎么做？** [docs/tutorial/](docs/tutorial/README.md) 是一套完整的教程：从在电脑上用模拟摄像头跑起来、在板子上使用，到读懂代码，
再到攒数据、训练、导出、在 Jetson 上编译 TensorRT 引擎并上线，每一步都带着可以运行的命令和实测的输出。也适合做课程的案例（有[教师指南](docs/tutorial/teacher-guide.md)）。

## 状态

| 部分 | 状态 |
|---|---|
| 区域状态机（防抖、离开宽限、丢失） | 已完成，单元测试通过 |
| 网页 App：实时 / 历史 / 区域编辑 / 设置 | 已完成：电脑上用模拟摄像头逐页点过；板子上用真实摄像头测过登录、实时画面、区域编辑和历史接口 |
| 访问口令、历史库（SQLite，扛断电）、事件照片 | 已完成：全部单元测试在 Python 3.12 和板子的 Python 3.6 上都通过；事件照片还没用真猫在板子上录过 |
| 推送（`notify.url`） | 已实现（HTTP GET 模板，Bark 风格），尚未在真实推送服务上验证 |
| CSI 摄像头采集（OpenCV + GStreamer） | 真机验证：30 帧/秒，连续运行稳定 |
| 检测：ssd-mobilenet-v2 | 真机验证：约 21 帧/秒；猫要占画面宽度约四分之一以上才可靠 |
| 检测：YOLOv8n（TensorRT） | 真机验证：384×512 / 576×768 / 768×1024 三种引擎，整帧约 40 / 72 / 122 ms。旧默认在 3 米处只有约 30% 的试验认得出；换大引擎、只看区域并放大后，3～5 米能到 50%～100%，见"识别距离"（这是把猫的照片贴进房间画面测的，还没用真猫在 3 米以外验证）。640×480 满载约 3 分钟后板子曾掉电复位（疑似供电，未完全确认），见"供电" |
| 检测：Rockchip RK3588 的 NPU（RKNN） | 模型转换工具、CPU 解码、校准图片生成已完成，在 NPU 模拟器里和浮点结果对过；还没在真板子上跑过，见 [docs/rockchip.md](docs/rockchip.md) |
| 检测诊断、保存样本 | 已完成：网页上打开诊断可看到模型的判断，「存一张样本」「连拍 20 秒」存原始画面和模型的判断 |
| 找到猫后贴着追、曝光上限 | 逻辑和板子上的耗时已验证；用贴图的模拟猫验证了效果（见"猫在动、背对镜头时"），还没用真猫在 3 米以外验证 |
| 开机自启（systemd）+ 关桌面 | 真机验证：断电重启后自己起来，见"开机自启" |
| 教程（[docs/tutorial/](docs/tutorial/README.md)） | 已写完：使用、原理、训练、部署、练习、教师指南。命令和输出都实测过：电脑上（模拟相机、全新环境里的安装、训练、导出、评估；GPU 和 CPU 训练都跑过），板子上（全部测试在 Python 3.6 上通过；第 6 章的建引擎、冒烟测试、测速、板子上评估、新旧引擎切换试验都在 Nano 2GB 上走过一遍）。**还没做的：用真猫、真实画面训练一轮、上线并观察**——教程里训练和部署用的是合成的练习数据，只用于验证流程，没有上线 |
| 外壳、产品化镜像 | 未开始 |

## 在 Jetson 上运行

前提：JetPack 4.6（L4T R32.6/32.7，Python 3.6），已装好 [jetson-inference](https://github.com/dusty-nv/jetson-inference) 的 `L4T-R32.7.1` 分支（带 Python 绑定），摄像头接好。

```bash
git clone <本仓库> && cd JetsonCatCam
cp config.example.json config.json    # 按你的房间改 camera 和 zones
python3 -m catcam --backend jetson
```

首次启动会为 `ssd-mobilenet-v2` 构建 TensorRT 引擎，**要等几分钟**（板子上实测约 280 秒）。

**第一次启动时会生成访问口令**，并打印在日志里（用 systemd 的话看 `journalctl -u catcam`）。随时在项目目录里查看：

```bash
python3 -m catcam code        # 显示口令和一个自动登录的链接
python3 -m catcam new-code    # 换新口令，所有已登录的手机和电脑都要重新登录
```

然后手机或电脑浏览器打开 `http://<jetson-ip>:8080`，输入口令（或直接打开 `code` 命令给出的链接）。登录一次后浏览器会记住 180 天。

没有硬件时可以用模拟猫（一间小房间里走来走去的猫）测界面和逻辑，需要 OpenCV 才有画面：

```bash
python3 -m catcam --backend fake      # 配置里加 "fake": {"speed": 0.3} 让猫走快一点
python3 -m unittest discover -s tests
```

## 网页 App

- **实时**：视频、猫现在在哪个区域、今天各区域停留时间、最近事件（带照片）。没人看的时候板子不画图也不压 JPEG，更省电。
- **历史**：最近 7 / 14 / 30 天每天的停留时间（按区域叠起来的柱状图）；点某一天看它按小时的分布和当天所有事件；可导出 CSV。
- **区域**：在一张没有叠加图形的实时画面上画区域。点「＋ 新区域」依次点出几个角；点区域选中它，拖圆点改形状，拖区域里面整体移动，点边线加顶点，长按圆点删顶点。保存后立刻生效，不用重启。
- **设置**：设备信息、存储用量、导出全部记录、退出登录；还有「检测诊断」：打开后直播画面上会画出模型看到了什么（黄框是认出的猫，灰框带问号是"有点像猫但没到阈值"，白色细框是检测范围），猫离得远却没被认出来时先看这个；「存一张样本」把当时的原始画面和模型的判断存下来，用来分析为什么没认出来，以后也能用来训练只认你家猫的模型。

手机上把它加到主屏幕：iPhone 用 Safari（分享 → 添加到主屏幕）；安卓用 Chrome（菜单 → 添加到主屏幕）。通过普通 HTTP 访问时，安卓只能做成"快捷方式"，要完整的"安装"需要 HTTPS。

### 数据放在哪

都在 `data/`（可用 `data_dir` 改）：

| 文件 | 内容 |
|---|---|
| `catcam.db` | 所有事件（SQLite，写入是原子的，断电不会留下写了一半的记录；文件损坏时会改名保留并重新开始） |
| `snapshots/` | 出现和进入区域时的照片，默认保留 30 天、总共不超过 500 MB |
| `samples/` | 在「设置」里手动存的样本：原始画面（`.jpg`，没有任何标注，是检测器看到的大小）和模型当时的判断（`.json`），最多保留最新 300 张。只存在这台相机上 |
| `access_code`、`secret` | 访问口令和签名密钥（只有自己能读） |

旧版的 `events.jsonl` 会在第一次启动时自动导入一次。

### 接口

登录后（cookie，或请求头 `Authorization: Bearer <口令>`）可以用，方便写脚本：

| 路径 | 内容 |
|---|---|
| `GET /api/hello` | 不用登录：`{"app": "catcam", "api": 1, "version", "name", "login"}`，客户端用它认出相机 |
| `GET /api/state` | 现在的状态、今天各区域停留、最近事件 |
| `GET /api/history?days=14` | 每天各区域的停留秒数和次数 |
| `GET /api/day?date=2026-11-16` | 一天里按小时的分布和事件 |
| `GET /snap/<事件 id>.jpg` | 事件照片 |
| `GET /api/export.csv?days=365` | 导出事件 |
| `GET/POST /api/zones` | 读取 / 保存区域 |
| `POST /api/debug` | `{"on": true}`：打开 / 关闭直播画面上的检测诊断 |
| `POST /api/sample` | 保存当前的原始画面和模型的判断，返回样本名字；`{"burst": 40, "every": 0.5}` 是连拍：立刻返回，之后每隔 `every` 秒存一张，共 `burst` 张 |
| `GET /api/samples`、`GET /sample/<名字>.jpg`（或 `.json`） | 样本列表；取回样本 |
| `GET /stream.mjpg` | 实时视频（最多同时 6 路） |

### 安全

口令连错 5 次会把那个地址锁 1 分钟。页面和视频没有加密（普通 HTTP），所以**只在信得过的局域网里用**；要从外面看，请走 VPN（例如 Tailscale），不要把端口直接映射到公网。

## 配置要点

`config.json` 里的坐标全部是 0 到 1 的归一化坐标，左上角为原点。

- `zones`：多边形顶点列表，按顺序排列。平时在网页的「区域」页里画就行，保存时程序会改写这一项（其余内容不动，并留一份 `config.json.bak`）。
- `data_dir`：数据目录，默认 `data`，放历史库、事件照片和口令文件，见"数据放在哪"。
- `auth`：`{"enabled": true, "code": ""}`。`code` 留空就用自动生成的随机口令，想用自己的口令就填在这里；`enabled` 设成 `false` 会关掉口令，只在完全信得过的网络里这么做。
- `snapshots`：`{"enabled": true, "keep_days": 30, "max_mb": 500}`，事件照片的开关、保留天数和总大小上限。
- `samples`：`{"enabled": true, "keep": 300, "auto": {"enabled": false, "keep": 200, "every": 20}}`，手动保存的样本的开关和最多保留几张；`auto` 是自动收集：某次检测没认出猫、却看到了可疑的东西（一个置信度到 `conf`（0.15）但没到阈值、而且不是大得占去画面三分之一的"猫"，或认成了狗、熊之类，置信度至少 0.25）时，每 `every` 秒最多自动存一张到 `data/samples/auto/`（最多 `keep` 张，旧的自动删）。同一个东西在同一个位置（比如一个像猫的靠垫）十分钟内只存一次，免得把名额占满。猫的背影、跑动的猫多半就在这里面。默认关，要用的话把 `enabled` 改成 `true`。
- `fake`：只对 `--backend fake` 有效，例如 `{"speed": 0.3}`。
- `log`：旧版事件日志的路径，只在第一次启动时导入一次。
- `tracker.enter_frames`：连续多少帧在区域内才算进入（防误检抖动）。
- `tracker.leave_seconds`：离开区域多久才算离开（猫短暂探头不算）。
- `notify.url`：推送地址模板，`{title}` 和 `{body}` 会被替换，例如 Bark：`https://api.day.app/<key>/{title}/{body}`。`notify.zones` 指定哪些区域进入时推送。
- `debug`：设为 `true` 时直播画面里画出模型看到了什么：黄框是认出的猫（带置信度），灰框带问号是"有点像猫、但没到 `min_conf`"，白色细框是检测范围。网页「设置」页里的「检测诊断」开关可以随时打开和关闭，不用改配置。YOLO 要同时设 `detector.all_classes: true` 才会报告猫以外的物体。
- `max_fps`：处理帧率上限，0 为不限制。限制后 GPU 有空闲，发热和功耗都更低；盯猫 4～15 帧/秒足够，引擎越大，这个数要设得越小，见"识别距离"。
- `detector`、`camera`：见下文。

## 检测模型

`config.json` 里的 `detector` 选择检测器：

```json
"detector": {"type": "ssd", "min_conf": 0.4}
"detector": {"type": "yolo", "engine": "models/yolov8n_768x1024.fp16.engine", "min_conf": 0.3, "max_fps": 4}
```

YOLO 的可选项：

- `min_conf`（默认 0.4）：置信度达到多少才算认出猫。远处的猫置信度本来就低，0.3 左右比较合适；太低会把靠垫、毛绒玩具当成猫。
- `max_fps`（默认 0，每帧都检测）：检测器每秒最多跑几次。引擎大的时候设 4 左右：检测慢一点，但视频仍然按摄像头的帧率走，GPU 也有空闲（更省电、更不容易触发过流）。
- `zoom`（默认 `true`）、`zoom_margin`（0.08）、`zoom_min`（0.3）：只看区域所在的那块画面并放大，见"识别距离"。
- `track`（默认 `true`）：找到猫以后贴着它看，见"猫在动、背对镜头时"。相关：`track_engine`（跟踪用的小引擎，不写就用主引擎，每次要 100 毫秒以上）、`track_fps`（10，跟踪时每秒看几次）、`track_conf`（0.15，跟踪时多不确定也认）、`track_scale`（2.6，看猫的几倍大的一块）、`track_min`（0.2，这一块至少占画面宽度的多少）、`track_miss`（4，连续几次没看到就放弃）。
- `cat_like`（默认 `[]`）：哪些别的类别也当作猫，比如 `["dog"]`；`animal_conf`（0.15）：诊断画面里别的动物从多少置信度起用品红框画出来。
- `iou`（0.5）：同一只猫的重叠框合并的阈值。
- `all_classes`（默认 `false`）：设成 `true` 时诊断画面里也会显示猫以外的物体。
- `weak_conf`（默认 0.1）：低于 `min_conf`、高于它的"疑似猫"，诊断画面里用灰框带问号显示，不参与判断。

### 为什么要换 YOLO

用 `tools/size_test.py` 把猫图缩小贴进真实房间画面测试：`ssd-mobilenet-v2` 要求猫宽度占画面的 25%～45% 以上才可靠（约 1～1.3 米内），再小就基本检不到。偏色（NoIR 白天偏紫）对它影响不大，瓶颈是目标大小。

### 准备 YOLO 引擎

1. 在普通电脑（Linux / WSL）上导出 ONNX：`bash tools/export_yolo.sh`（用独立 venv，装 CPU 版 PyTorch 和 ultralytics，权重来自官方发布，约 6 MB）。默认导出 384×512、480×640、576×768、768×1024 四种输入尺寸（高×宽），只要其中几种用 `SIZES="768x1024" bash tools/export_yolo.sh`。
2. 把 `.onnx` 复制到 Jetson 的 `models/`，在 Jetson 上编译引擎（引擎只能用于编译它的那块 GPU 和 TensorRT 版本）：

   ```bash
   sudo systemctl stop catcam              # 先停掉服务，让编译独占内存和 GPU
   bash tools/build_engine.sh 768x1024     # 实测（Nano 2GB）：384x512 约 10 分钟（584 秒），576x768 和 768x1024 约 13 分钟（800 秒）
   sudo systemctl start catcam
   ```
3. 冒烟测试：`python3 tools/smoke_detect.py --engine models/yolov8n_384x512.fp16.engine <图片>`；测速：`python3 tools/bench_yolo.py <引擎> --frame 640x480`。

输入尺寸都是 3:4，和摄像头 4:3 的画面一致，不需要补边。输入越大，越远、越小的猫越认得出来，但耗时按像素数增长，见下面的"识别距离"。

**用自己训练的模型**：训练、数据集和评估的工具和完整流程见[教程第 5、6 章](docs/tutorial/README.md)。导出和编译时告诉脚本权重在哪、文件叫什么
（类别表必须还是 COCO 的 80 类，程序才不用改）：

```bash
WEIGHTS=runs/detect/cat1/weights/best.pt NAME=cat1 SIZES="384x512 768x1024" bash tools/export_yolo.sh   # 电脑
bash tools/build_engine.sh 384x512 cat1                                                                   # 板子：models/cat1_384x512.onnx -> cat1_384x512.fp16.engine
```

**换了模型，`min_conf` 要重新选**：微调会改变分数的分布，原来的阈值多半不再合适，用 `tools/eval_model.py --conf` 在你的验证集上扫一遍。

## 识别距离

**猫在检测器输入里有多宽（像素），决定认不认得出来。** YOLOv8n 要猫有 70 像素宽左右才稳（置信度 0.3 以上），小于 40 像素基本认不出。Pi 摄像头 V2 视野 62°，35 厘米宽的猫（侧着走或趴着）在检测器输入里的宽度：

| 检测器输入的宽度（整个 62° 视野） | 2 米 | 3 米 | 4 米 | 5 米 | 6 米 |
|---|---|---|---|---|---|
| 512（旧默认：640×480 的画面，网络输入 512×384） | 74 | 50 | 37 | 30 | 25 |
| 768（576×768 引擎） | 111 | 74 | 56 | 45 | 37 |
| 1024（768×1024 引擎） | 149 | 99 | 74 | 59 | 50 |
| 1640（传感器的原始分辨率，只看一块区域时） | 238 | 159 | 119 | 95 | 79 |

坐着正对镜头的猫只有 22 厘米宽，上面的数字要乘 0.63。旧默认在 3 米处猫只有 50 像素（坐着的 31 像素），正好落在"认不认得出"的边缘，这就是"3 米左右认不出来"的原因。

### 三个办法，可以叠加

1. **更大的引擎**（`detector.engine`）：768×1024 的引擎让猫在输入里大一倍，代价是网络耗时约 4 倍（见下表）。
2. **只看区域并放大**（`detector.zoom`，默认开）：区域圈得集中时，检测器只看区域所在的那块画面，并且直接取传感器的原始像素，等于数码变焦，花的时间却不变。画面要用传感器的原始大小（`camera.width/height` 写 1640×1232），否则没有更多像素可看。网页「区域」页里的白色虚线框就是检测范围，框外的猫不会被认出来。区域满屏或分散在画面各处时，框盖不住大部分画面，这一项自动不起作用。
3. **让猫在画面里更大**：摄像头离猫常待的地方近一点、高一点往下看；或换窄视角（长焦）的镜头。这是最有效的办法，什么算力都不用花。

另外，**缩放算法**也有影响：传感器画面缩小时，GStreamer 的 `nvvidconv` 默认用最近邻，会直接丢像素，现在默认改成了高质量算法（`camera.interpolation`）。

### 实测

`tools/range_test.py` 把 4 张猫图（切出猫，按真实大小）贴进 2 个房间画面，再走和摄像头画面一样的路径（传感器画面 → 缩放 → 网络），加了镜头模糊和噪声。表里是跟踪器能认出来（置信度 ≥ 0.3）的比例。

| 设置 | 一帧耗时 | 2 米 | 3 米 | 4 米 | 5 米 | 6 米 |
|---|---|---|---|---|---|---|
| 旧默认：640×480 画面（最近邻缩放）+ 384×512 引擎 | 40 ms | 50% | 29% | 0% | 0% | 4% |
| 同上，缩放换成高质量算法 | 40 ms | 46% | 38% | 8% | 0% | 4% |
| 768×576 画面 + 576×768 引擎 | 72 ms | 67% | 50% | 38% | 21% | 0% |
| 1024×768 画面 + 768×1024 引擎 | 122 ms | 75% | 50% | 54% | 46% | 13% |
| 只看一块区域（窗口宽约画面的 31%，原始分辨率）+ 384×512 引擎 | 约 40 ms | 100% | 79% | 54% | 58% | 42% |
| 只看一块区域（窗口宽约画面的 45%）+ 384×512 引擎 | 约 40 ms | 96% | 67% | 58% | 58% | 46% |

（35 厘米宽的猫；每格 24 次试验的平均，所以有几个百分点的抖动。耗时是板子上实测的整帧时间，包括缩放和后处理。）这是用猫的照片贴出来的，比真猫乐观（照片比真猫透过小镜头看到的更清楚），看各行之间的差别比看绝对数字更有意义。第一行就是旧默认：3 米处只有约 30% 的试验认得出，4 米以外几乎认不出，和实际使用时的反馈一致。

再比一组：大引擎放进"只看一块区域"的窗口里（窗口宽约画面的 45%，等于把窗口里的像素放大 1.4 倍给网络看），同一批猫图：

| 设置 | 2 米 | 3 米 | 4 米 | 5 米 | 6 米 | 7 米 |
|---|---|---|---|---|---|---|
| 整幅，1024×768 画面 + 768×1024 引擎 | 100% | 75% | 50% | 33% | 33% | 8% |
| 只看区域，原始分辨率 + 384×512 引擎 | 100% | 100% | 100% | 50% | 42% | 33% |
| 只看区域，放大 1.4 倍 + 768×1024 引擎 | 100% | 92% | 100% | 100% | 50% | 50% |

（这一组的猫图是用 768×1024 引擎切出来的，和上一张表的猫图不完全一样，所以不能直接拿数字对比，只看同一张表里各行的差别。每格只有 12 次试验，抖动在 15 个百分点左右。）区域窗口 + 大引擎最远，但每帧要 120 毫秒左右。

想在自己的板子、自己的房间画面上测，拍一张没有猫的房间照片当背景（摄像头 1640×1232 的原图最好），再跑：

```bash
python3 tools/range_test.py --degrade 房间.jpg ~/jetson-inference/data/images/cat_*.jpg \
    --pipe 640x480:models/yolov8n_384x512.fp16.engine \
    --pipe 1024x768:models/yolov8n_768x1024.fp16.engine \
    --pipe win@1.4:models/yolov8n_768x1024.fp16.engine
```

在板子上整套跑起来的资源占用（没有人看网页时，各测 60 秒）：

| 配置 | 一次检测 | CPU（一个核的百分比） | 过流告警 | 可用内存 | GPU 温度 |
|---|---|---|---|---|---|
| 旧：640×480 画面，384×512 引擎，每帧检测（约 15 次/秒） | 40 ms | 约 63% | 0 | 约 310 MB | 43 ℃ |
| 新：1640×1232 采集，768×1024 引擎，`detector.max_fps: 4` | 130～160 ms | 约 70% | 0 | 约 210 MB | 44 ℃ |

新配置下网页上的视频仍有 10 帧/秒左右。有区域窗口时一次检测比没有窗口时快 20～30 ms（裁一块再放大，比把整幅缩小便宜）。

## 猫在动、背对镜头时

静止的猫好办，动起来的猫是另一回事。实际用下来有两个现象：3～4 米处"认得出但不稳"，猫一跑就认不出来；猫背对镜头时也认不出。下面是查出来的原因和做的事。

### 运动模糊：快门慢了，猫一跑就糊

猫在快门打开的这几毫秒里挪动，画面上就拖出一条尾巴。`tools/range_test.py --blur` 把猫横向拖开若干像素（房间保持清晰，因为摄像头不动），看识别率怎么掉（768×1024 引擎，整幅，4 米，35 厘米的猫）：

| 猫被拖开的像素 | 0 | 8 | 16 | 32 |
|---|---|---|---|---|
| 认出来的比例 | 50% | 17% | 0% | 0% |

**拖开 8 像素就丢掉大半，16 像素几乎全丢。** 一只以 1 米/秒走过 4 米处的猫，快门 33 毫秒时被拖开约 11 像素，快门 66 毫秒（`rate: 15` 时自动曝光最长能到这么久）约 22 像素；跑起来（2.5 米/秒）更是 28 像素以上。所以：

- `camera.exposure_ms`：限制最长曝光时间（毫秒）。自动曝光会改用更高的增益来补亮度，代价是暗处画面噪点多一些。**8 毫秒**能让快跑的猫保持清晰；白天房间里自动曝光本来就很短，设了也没有区别（实测亮度不变），晚上才会起作用。默认 0（不限制）。
- `camera.tnr`：设成 `false` 关掉时域降噪。它把前后几帧混在一起，动的东西会拖出重影。
- `camera.gain_max`：增益上限（1～16），一般不用动。

### 找到之后贴着看

全图检测又慢（768×1024 要 150 毫秒）又看不清远处的猫。所以现在**分两步**（`catcam/finder.py`）：

1. **没找到猫时**：看整幅画面（或区域所在的那块），要求置信度达到 `min_conf`，每秒 `max_fps` 次。
2. **找到猫以后**：只看猫周围的一小块，按它的移动方向预判下一帧会在哪，用小引擎（`track_engine`，比如 384×512，约 40 毫秒）每秒看 `track_fps`（默认 10）次。小块里猫更大，所以更准；又因为就在刚才猫的位置附近，**置信度只要 `track_conf`（默认 0.15）就认**——背影、模糊的猫正是模型"不太确定"的那种。只靠勉强的检测撑了超过 3 秒、没有一次达到 `min_conf`，就放弃这条跟踪（可能已经跟到别的东西上了）。连续 `track_miss`（4）次没看到猫也放弃，回到第 1 步。

两次检测之间，画面上的框按猫的速度往前推，所以看到的框是贴着猫走的，而不是停在上一次检测的位置。

`tools/track_sim.py` 让猫图在房间画面里来回走，把真实的网络和这套逻辑逐帧跑一遍（网络耗时按板子上的值算，所以画面会像板子上一样漏掉一些帧）。表里是"画面上的框压在猫身上（重叠 ≥ 30%）"的比例，旧做法是 4 次/秒看整幅、框停在原地，新做法是上面这套；4 米、35 厘米的猫、两张能被找到的猫图：

| 猫的速度 | 快门 | 旧做法 | 新做法 |
|---|---|---|---|
| 0.3 米/秒（踱步） | 16 ms | 100% | 100%（框更准：重叠 0.80，旧 0.71） |
| 1 米/秒 | 33 ms（拖开 11 像素） | 20% | 83% |
| 1 米/秒 | 8 ms（拖开 3 像素） | 50% | 99% |
| 2.5 米/秒（跑） | 8 ms（拖开 7 像素） | 35% | 88% |
| 2.5 米/秒（跑） | 33 ms（拖开 28 像素） | 0% | 0% |
| 1 米/秒，5 米处 | 16 ms | 44% | 87% |
| 2.5 米/秒，5 米处 | 8 ms | 12% | 86% |

最后一行以上说明两件事：贴着看确实有用；但**快门太慢的话（第 5 行）谁也救不了**——模型在找到猫之前就要先看清它。另外有的猫在全图里 4 米处根本找不到（这个测试里的波斯猫和猞猁），既然没找到就谈不上跟，这类要靠更大的引擎、放大区域，或者训练出认得它的模型。

### 背对镜头的猫

背影常被认成别的动物：COCO 里的"狗""熊""泰迪熊"等，而不是"猫"。打开网页「设置」→「检测诊断」，品红色的框就是模型认成别的动物的地方。如果背对镜头的猫经常出现品红的"dog"，把 `detector.cat_like` 设成 `["dog"]`，狗就也算猫（家里没有狗时放心）。

要从根本上解决背影、模糊、远处这些"模型不太会认"的情况，得让模型见过你家的猫：用「设置」里的「连拍 20 秒」（猫在动的时候点，让它走近走远、背对、转身都来几次）把原始画面存下来；再打开 `samples.auto`，相机会自己把"模型没认出猫、却看到了可疑的东西"的画面攒起来，几天后翻一翻，里面多半就是猫的背影和跑动的猫。之后拿这些画面微调模型（这一步要在电脑上做，板子上不行）。

### 怎么选

- **区域圈得集中**（沙发、食盆在画面的一角或一侧）：保持 `zoom` 开着，画面用 1640×1232，引擎用 384×512（流畅，15 帧/秒）或 768×1024（更稳）。
- **区域满屏或分散**：用 768×1024 引擎，`detector.max_fps` 设成 4 左右。
- **供电**：GPU 重载时内核会打 `soctherm: OC ALARM`（过流告警，板子在给自己限流），重载太久还可能掉电复位。用 `bash tools/power_watch.sh` 看设置压板子压到什么程度；大引擎请把 `detector.max_fps` 设低，让 GPU 有空闲。
- 阈值 `min_conf`：打开网页「设置」里的「检测诊断」，灰框是"有点像猫但没到阈值"的，能看出该把阈值降到多少。降低阈值会让远处的猫更容易认出来，也会让靠垫、毛绒玩具更容易被当成猫。

## 使用 CSI 摄像头（Raspberry Pi Camera V2 / NoIR V2）

两者都是 IMX219，JetPack 4.6 自带驱动。`camera` 里写：

```json
"camera": {"source": "csi://0", "width": 640, "height": 480, "rate": 30, "rotate": 0,
           "sensor_mode": 3, "sensor_width": 1640, "sensor_height": 1232,
           "interpolation": 5, "display_width": 640}
```

- `width`/`height` 是送去检测的画面大小；传感器模式 3 是 1640×1232、30 帧/秒（全视野，2×2 合并像素，暗处更干净）。网页上的画面会缩到 `display_width` 宽（默认 640），所以检测用大画面不会拖慢手机上的视频。
- `exposure_ms`、`tnr`、`gain_max`：限制曝光时间、关时域降噪，让动起来的猫保持清晰，见"猫在动、背对镜头时"。例如 `"exposure_ms": 8, "tnr": false`。
- `interpolation`：传感器画面缩小时用的算法，对应 GStreamer `nvvidconv` 的 `interpolation-method`：0 最近邻、1 双线性、2 5 抽头、3 10 抽头、4 智能、5 最佳（默认 5）。**`nvvidconv` 自己的默认值是 0（最近邻），缩小时直接丢像素，远处小目标的细节会被毁掉**，所以这里默认用 5；这一项零成本（VIC 硬件做的）。
- `rotate`：画面方向，0 / 90 / 180 / 270（顺时针度数）。0 是传感器原方向。
- 2GB 版只有一个 CSI 口。排线的银色触点一面朝向散热片，蓝色加强片朝外（这是 Jetson Nano 4GB 资料里的插法，2GB 接口规格相同但没找到官方确认；务必断电后再插拔）。
- **CSI 采集不是用 jetson-utils 自带的 `csi://`，而是 OpenCV + GStreamer。** 原因：jetson-utils 在这套环境下，只要不转 180° 就会报 `nvbuf_utils: dmabuf_fd ... mapped entry NOT found` 然后进程直接退出，还会把摄像头服务（nvargus-daemon）带崩。
- NoIR 没有红外滤光片：白天画面偏紫红。实测对检测影响很小（置信度基本不变，自动白平衡也无益）。夜里配 850nm 红外补光灯可以看到猫，但画面是灰度，效果需要实测。
- 补光灯放在镜头旁边斜着打，别正对镜头，否则反光。
- V2 水平视角约 62°。

USB 摄像头：`"source": "/dev/video0"`，走 jetson-utils，`width`/`height` 是采集大小。

## 开机自启

```bash
sudo bash deploy/install-service.sh        # 装成 systemd 服务，开机自启，退出后自动重启
systemctl status catcam                     # 状态
journalctl -u catcam -f                     # 看日志
sudo bash deploy/install-service.sh --remove
```

程序在摄像头 20 秒没有新画面时会主动退出，服务会先重启摄像头服务（nvargus-daemon）再把它拉起来。在网页上改区域不用重启；手改了 `config.json` 的其他项后，`sudo systemctl restart catcam` 生效。

给板子起个好记的名字，局域网里就能用 `http://catcam.local:8080` 访问（电脑或手机开着代理时，`.local` 名字有时会被代理劫持，打不开就还是用 IP）：

```bash
sudo bash deploy/set-hostname.sh              # 改成 catcam
sudo bash deploy/set-hostname.sh living-room  # 或者别的名字（小写英文字母、数字和 -）
```

### 关掉桌面（推荐）

2GB 板子的内存很紧，不接显示器用的话把图形界面关掉：

```bash
sudo systemctl set-default multi-user.target   # 以后开机不起桌面
sudo systemctl isolate multi-user.target       # 立刻关掉当前桌面
# 想恢复：sudo systemctl set-default graphical.target && sudo reboot
```

实测关桌面后可用内存约增加 70 MB。内存仍然紧张时，还可以停掉用不到的服务（例如 docker）。

## 供电

Jetson Nano 2GB 只有一个 USB-C 供电口，要求 **5V/3A**。供电不够时，板子在 GPU 满载时会直接**掉电复位**（内核启动日志里是 `TEGRA_POWER_ON_RESET`，而且没有正常关机记录；手动拔插电源也会留下同样的记录，先排除人为断电），摄像头也可能随之报错。

- 用标称 15W 以上的 USB-C 充电头，不要用电脑 USB 口。
- 线要短而粗（1 米以内、能跑 3A）。有 USB 功率计的话看满载时的电压，低于 4.75V 就有问题。
- 板子上别再接耗电的 USB 设备。
- 供电条件一般时：用 384×512 的引擎并设置 `max_fps`（10～15）；用大引擎时把 `detector.max_fps` 设低（768×1024 设 4 左右），让 GPU 有一半以上的时间空闲。
- 想知道自己的设置把板子压到什么程度：`bash tools/power_watch.sh 120` 数内核的过流告警。上面两种配置各测 60 秒都是 0 次；换新配置前后各测一次最放心。

## 排错工具（`tools/`）

| 脚本 | 用途 |
|---|---|
| `smoke_detect.py` | 对图片跑检测，看结果和速度 |
| `camera_soak.py` | 摄像头长时间采集，统计掉帧 |
| `tint_test.py` | 模拟偏色，看对猫置信度的影响 |
| `size_test.py` | 猫图缩放贴进画面，测多小还能检到 |
| `range_test.py` | 把猫图按真实大小贴进你的房间画面，比较各种设置（画面大小、引擎、缩放算法、放大区域）在 2～7 米处的识别率（`--places` 加大每格的试验次数，表格更稳） |
| `setup_rknn_env.sh`、`convert_rknn.py`、`make_calib.py`、`rknn_sim.py` | Rockchip 路线（见 [docs/rockchip.md](docs/rockchip.md)）：建转换环境；把 ONNX 转成 NPU 用的 `.rknn`（FP16 / INT8）；生成 INT8 量化用的校准图片；在电脑上用 NPU 模拟器看 8 位量化损失了多少（`range_test.py` 的 `模型.onnx@int8=校准列表` 参数） |
| `track_sim.py` | 让猫图在房间画面里来回走（可调速度、距离、快门），把真实的网络和"找到后贴着看"逐帧跑一遍，比较新旧做法画面上的框压在猫身上的比例 |
| `bench_yolo.py` | 测一个引擎每一步花多少毫秒、占多少内存 |
| `power_watch.sh` | 数内核的过流告警（`OC ALARM`），看某种设置把板子的供电压到什么程度 |
| `export_yolo.sh`、`build_engine.sh` | 在电脑上导出 YOLOv8n（或你自己训练的权重）的 ONNX；在板子上把它编成引擎 |
| `make_dataset.py`、`make_demo_dataset.py` | 训练用的数据集：把图片和标签按时间成组分成训练集和验证集（同一段连拍不会被拆开）、写 `data.yaml`；或者用几张照片合成一个不用相机、不用标注的练习数据集 |
| `eval_model.py`、`label_sheet.py` | 评估：在验证集上并排比较几个模型（找到 / 漏掉 / 误报、召回、精确率、AP50、按猫的大小分档）；把标签和模型的框画成一张拼图，检查标注、看模型错在哪 |
| `seed_demo.py` | 给模拟相机（`--backend fake`）灌几周编造的历史，让"历史"页有东西可看 |
| `make_tutorial_gifs.py`、`record_ui.ps1` | 教程里的动图：画出讲原理的三个（跑的是项目自己的 `ZoneTracker` 和 `CatFinder`）；在 Windows 上用无界面 Chrome 录网页操作，再拼成 GIF（用法见脚本开头） |
| `make_icons.py` | 重画网页 App 的图标（需要 OpenCV，平时不用） |

## 已知限制

- 默认只追踪画面里置信度最高的一只猫。
- 板子没有电池时钟：断电重启后时间要靠联网校时。刚开机的几十秒里，或者网络没通时，时间可能不对，这期间记下的事件时间也会不对。
- 只有一个共用的访问口令，不分用户；页面和视频不加密（普通 HTTP）。
- 区域判定用检测框中心点，俯拍效果最好；平视时猫在远处会和近处的区域重叠。
- JetPack 4.6 是 Nano 的最后一个系统版本（Python 3.6），不会再更新。
- 2GB 板子内存很紧：应用约占 1 GB，带桌面系统时只剩约 100 MB 余量，产品化时建议关掉桌面（`sudo systemctl set-default multi-user.target`）。

## 路线图

1. 无线网络：USB 网卡、存多个 Wi-Fi、手机热点兜底，没有屏幕也能配网（现在要接网线）
2. 从外面看：走 VPN（如 Tailscale）；上 HTTPS 以后网页才能完整"安装"、才能收网页推送
3. 推送带上事件照片
4. 只读根文件系统，防 SD 卡损坏（数据放单独的可写分区）
5. 一键刷写的 SD 卡镜像
6. 3D 打印外壳（散热、摄像头支架、壁挂）

## 许可

本项目自己的代码是 MIT 许可（见 [LICENSE](LICENSE)），仓库里不带模型权重和引擎。
检测用的 YOLOv8n 来自 Ultralytics，采用 AGPL-3.0（另有商业许可）。**预装了引擎的套件版本**，本项目程序和模型作为一个整体按 AGPL-3.0 提供，
许可证和对应源码随 SD 卡附带，做法见 [母卡制作清单](docs/kit/master-card.md)。这不是法律意见。
