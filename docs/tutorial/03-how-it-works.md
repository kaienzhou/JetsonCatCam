# 第 3 章　它是怎么工作的

> **目标**：读懂整个程序——一帧画面从摄像头进来，怎样变成手机上的一条记录——并且知道每个设计为什么这样做。每一块都有一个能在电脑上跑的小实验。
> **需要**：第 1 章搭好的环境（项目目录、`. ~/catcam-venv/bin/activate`）。
> **时间**：1～1.5 小时。

## 3.1 全景

```mermaid
flowchart LR
    CAM["摄像头<br/>IMX219"] --> BACK["后端 backend.read()<br/>真：JetsonBackend<br/>模拟：FakeBackend"]
    subgraph PROC["一个进程"]
        BACK -->|"画面、猫的中心点、猫的框"| LOOP["主循环 app.run()"]
        LOOP --> TRK["ZoneTracker<br/>防抖状态机"]
        TRK -->|"事件：出现 进入 离开 丢失"| LOOP
        LOOP -->|"事件和照片"| DB[("SQLite<br/>data/catcam.db")]
        LOOP -->|"进入某区域时"| PUSH["notify 推送"]
        LOOP -->|"最新画面和状态"| SH["Shared<br/>线程之间的交接处"]
        SH --> WEB["Web 服务线程<br/>登录 JSON接口 视频流"]
        DB --> WEB
    end
    WEB --> PHONE["手机或电脑的浏览器"]
```

几个一眼能看出来的设计：

- **一个进程**，里面有三类线程：主循环（读画面 → 检测 → 判断 → 存），摄像头采集线程（一直读，只保留最新一帧），
  还有一堆处理网页请求的线程。它们之间**只通过 `Shared` 和数据库交换数据**，没有别的共享状态。
- **整个程序除了 OpenCV 和 numpy，不需要装任何 Python 包**：网页服务器是标准库的 `http.server`，不是 Flask。
  原因写在 `web.py` 开头：JetPack 4.6 自带的是 Python 3.6，我们想要"零 pip 安装"。

### 一帧的旅程

| 步骤 | 谁来做 | 板子上的耗时（实测） |
|---|---|---|
| 采集、缩放、转成 BGR | `nvarguscamerasrc` → `nvvidconv`（硬件）→ `videoconvert`（CPU） | 连续 15～30 帧/秒 |
| 检测：找猫 | `CatFinder` + `YoloTrt`（GPU，TensorRT FP16） | 整帧约 40 / 72 / 122 ms（384×512 / 576×768 / 768×1024 引擎） |
| 判断在哪个区域、要不要发事件 | `ZoneTracker`（纯 Python，微秒级） | 可以忽略 |
| 存数据库、存照片 | `Store`（只在有事件时） | 毫秒级 |
| 画框、缩小、压成 JPEG | OpenCV，**只在有人看网页、或需要事件照片时** | 多占约 8% 个核 |

最重的一步是检测，所以整个程序的大部分设计都围绕"怎么少做、做得巧"：每秒只检测几次（`max_fps`）、找到猫以后只看猫周围一小块、没人看的时候不画图。

## 3.2 文件地图

整个 `catcam/` 包大约 3000 行 Python，网页是一个 800 多行的 JavaScript 文件。每个文件做一件事：

| 文件 | 做什么 | 能在电脑上测吗 |
|---|---|---|
| `app.py` | 命令行入口、**主循环 `run()`** | 能（用 `FakeBackend`） |
| `backends.py` | "后端"：`JetsonBackend`（摄像头 + 检测）、`FakeBackend`（模拟）、`CsiCapture`（CSI 摄像头采集） | 模拟能；真后端用"假的 cv2"测了逻辑部分 |
| `yolo.py` | 网络的输入输出：缩放、解码、NMS；用 TensorRT / onnxruntime / RKNN 三种方式跑同一个网络 | 解码和 ONNX 能，TensorRT 只能在板子上 |
| `finder.py` | 找猫、找到后贴着看：`CatTrack`（纯几何）和 `CatFinder`（驱动网络） | 能 |
| `zones.py` | 区域几何、**防抖状态机 `ZoneTracker`**、检测窗口 | 能（只用标准库） |
| `store.py` | SQLite 历史库、事件照片、清理 | 能 |
| `web.py` | 标准库 Web 服务：登录、JSON 接口、视频流、静态文件 | 能 |
| `auth.py` | 访问口令、签名 cookie、防猜口令 | 能 |
| `config.py` | 读写 `config.json`（原子写） | 能 |
| `samples.py` | 保存样本（第 5 章用） | 能 |
| `notify.py` | 推送 | **没有测试**（第 7 章的题目） |
| `static/` | 网页 App | 浏览器里点 |

`tests/` 里大部分模块都有对应的测试文件，行数和被测的代码差不多一样多。

## 3.3 主循环

主循环在 `app.py` 的 `run()` 里。去掉细枝末节，它是这样的：

```python
while 没被要求停止:
    处理网页上刚保存的区域            # 热更新，不用重启
    每小时清理一次旧照片
    frame, point, box = backend.read() # 阻塞到来一帧（超时返回 None）
    if 没有画面:
        状态改成 no_camera; continue
    如果有人点了"存样本"或在连拍: 存下原始画面     # 在画任何东西之前
    events = tracker.update(now, point)           # 只有这一帧真的跑了检测才更新
    如果有人在看网页，或需要事件照片:
        缩小画面 → 画区域和框 → 压成 JPEG → 交给 Shared
    把事件写进数据库（带照片）；需要的话推送
    更新网页看的状态（现在在哪个区域、今天各区域停留……）
    如果设了 max_fps: 睡到下一帧该来的时候
```

值得注意的几处：

- **`tracker.update` 只在"这一帧真的检测过"时才调用**（`backend.fresh`）。检测每秒只跑几次，而视频每秒 15 帧：
  在两次检测之间，同一个旧结果被反复返回，如果每次都喂给状态机，一次"看到猫"会被当成连续好几帧。
- **存样本发生在画框之前**：样本要的是检测器看到的原始画面，不能带着我们画上去的框。
- **写数据库失败（磁盘满了、卡坏了）不会让摄像头停**：`_record` 里的 `try/except` 只打印一行日志。
  一个监控设备，"记录出了问题"和"眼睛瞎了"是两回事，前者不该造成后者。
- **没人看的时候不画图、不压 JPEG**，这一条在 2GB、7×24 小时跑的设备上是实打实的省电和降温。

## 3.4 防抖状态机：这个项目最值得细读的 270 行

`zones.py` 里的 `ZoneTracker` 把"每一帧里猫的位置"变成"稳定的事件"。为什么需要它？看一个实验。

### 实验 1：为什么不能直接用"猫的点在不在区域里"

一只猫一动不动地坐在沙发的右边缘上。检测框每次都会抖一点点（框的位置有随机的几个像素的误差——这是检测网络的常态，不是 bug），
于是猫的中心点一会儿落在区域里，一会儿落在区域外。60 秒、每秒 10 次检测，数一数会发出多少次"进入"：

![猫的中心点在区域右边缘抖动：不做防抖时不停地"进入"，做了防抖只记一次（动图）](images/debounce.gif)

*动图：下面这个实验的前 12 秒（同样的随机数、同一个 `ZoneTracker`），把区域右边缘放大了看。大圆点是猫这一帧的中心点（橙色 = 落在区域里），浅色小点是前几帧的。*

```bash
python3 - <<'EOF'
import random
from catcam.zones import Zone, ZoneTracker

sofa = Zone("沙发", [(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)])    # 右边缘在 x = 0.5

def count_events(enter_frames, leave_seconds):
    rng = random.Random(1)
    tracker = ZoneTracker([sofa], enter_frames=enter_frames, leave_seconds=leave_seconds)
    entered = 0
    for i in range(600):                   # 60 秒，每秒 10 次检测
        point = (0.49 + rng.gauss(0, 0.02), 0.3 + rng.gauss(0, 0.02))   # 猫一动不动，坐在沙发的右边缘上
        entered += sum(1 for ev in tracker.update(i / 10.0, point) if ev["type"] == "enter")
    return entered

for enter_frames, leave_seconds in ((1, 0.0), (5, 0.0), (1, 3.0), (5, 3.0)):
    print("enter_frames=%d  leave_seconds=%.1f  ->  %3d 次进入" % (enter_frames, leave_seconds, count_events(enter_frames, leave_seconds)))
EOF
```

```
enter_frames=1  leave_seconds=0.0  ->  134 次进入
enter_frames=5  leave_seconds=0.0  ->   25 次进入
enter_frames=1  leave_seconds=3.0  ->    1 次进入
enter_frames=5  leave_seconds=3.0  ->    1 次进入
```

**一只没动的猫，不防抖会产生 134 次"进入"——历史页会被刷爆，每次"进入"还会存一张照片。**
两个参数各管一种抖动：`enter_frames`（要连续看到几次才算进入）挡住"偶尔闪进区域"，`leave_seconds`（离开多久才算离开）挡住"在边界上进进出出"。
这一组里后者更管用，两个一起用是 1 次。生产环境里默认值是 `enter_frames=5`、`leave_seconds=3.0`。

> **想一想**：`enter_frames` 设大会让相机更"迟钝"：猫进入区域后要等 5 次检测才记录。检测每秒 4 次时，这就是 1 秒多的延迟。
> 你觉得对"记录猫停留多久"这个用途，1 秒多的延迟重要吗？对"猫进食盆就推送到手机"呢？

### 它的四个事件和三个时间

```mermaid
stateDiagram-v2
    [*] --> 不在画面
    不在画面 --> 在画面里: 看到猫，发出 appear
    在画面里 --> 在区域里: 连续 enter_frames 次落在同一区域，发出 enter
    在区域里 --> 在画面里: 在区域外超过 leave_seconds，发出 leave
    在画面里 --> 不在画面: 超过 lost_seconds 没看到，发出 lost
    在区域里 --> 不在画面: 超过 lost_seconds 没看到，先 leave 再 lost
```

| 事件 | 什么时候发 | 带什么 |
|---|---|---|
| `appear` | 画面里从没有猫变成有猫 | 照片 |
| `enter` | 连续 `enter_frames` 次检测都落在同一个区域里 | 区域名、照片 |
| `leave` | 猫在区域外超过 `leave_seconds`（或换到别的区域、或看不到了） | 区域名、**停留时长** |
| `lost` | 超过 `lost_seconds` 没有看到猫 | |

### 实验 2：看一次停留的全过程

```bash
python3 - <<'EOF'
from catcam.zones import Zone, ZoneTracker

sofa = Zone("沙发", [(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)])    # 画面左上的一块
IN, OUT = (0.3, 0.3), (0.8, 0.8)                                         # 区域里的一个点、区域外的一个点
tracker = ZoneTracker([sofa], enter_frames=5, leave_seconds=3.0, lost_seconds=5.0)

story = ([("区域里闪了 2 帧", IN)] * 2 + [("然后在别处", OUT)] * 3 +
         [("真的坐下了：连续 8 帧", IN)] * 8 + [("出去了 1 秒", OUT)] * 10 +
         [("又回来了", IN)] * 10 + [("走开了 4 秒", OUT)] * 40 + [("看不到了 6 秒", None)] * 60)
now, last = 0.0, None
for note, point in story:                  # 每一帧隔 0.1 秒
    if note != last:
        print("      --", note)
        last = note
    for ev in tracker.update(now, point):
        print("t=%5.1f 秒  %-6s %s" % (now, ev["type"], ev["zone"] or ""), "(待了 %.1f 秒)" % ev["duration"] if "duration" in ev else "")
    now += 0.1
EOF
```

```
      -- 区域里闪了 2 帧
t=  0.0 秒  appear
      -- 然后在别处
      -- 真的坐下了：连续 8 帧
t=  0.9 秒  enter  沙发
      -- 出去了 1 秒
      -- 又回来了
      -- 走开了 4 秒
t=  6.3 秒  leave  沙发 (待了 5.4 秒)
      -- 看不到了 6 秒
t= 12.3 秒  lost
```

对着输出看这几件事：

1. 开头区域里闪的 2 帧**没有**造成进入（后面"然后在别处"那几帧把计数清零了）；真正坐下后的第 5 次检测（t=0.9）才发出 `enter`。
2. 出去 1 秒又回来：**没有任何事件**，宽限期（3 秒）把它吞掉了。
3. 走开 4 秒：从最后一次在区域里（t=3.2）起过了 3 秒，t=6.3 发出 `leave`。
4. **留意"待了 5.4 秒"**：它是 `leave` 发出的时刻减去 `enter` 的时刻，所以**包含了那 3 秒宽限期**——猫实际在沙发上的时间大约是 2.4 秒。
   每次停留都会多算一个 `leave_seconds`，这是已知的简化。（怎么改？[第 7 章](07-exercises.md)的题目。）
5. 最后看不到 6 秒，超过 `lost_seconds`（5 秒）发出 `lost`。

> **一个藏得很深的细节**：看不到猫的那些帧（`point is None`）**不会清零**"连续在区域里"的计数，只有"猫在别的地方（区域外）"才会清零。
> 这是有意的：检测偶尔漏一帧不该让进入的判断从头来。代价是，如果误检每隔几秒闪一下，它们会被累加起来。
> 这到底是个好取舍还是个缺陷？你来判断（[第 7 章](07-exercises.md)有改它的题目）。

### 区域是怎么判断的：几何

```bash
python3 - <<'EOF'
from catcam.zones import Zone, watch_window

l_shape = Zone("L 形", [(0.1, 0.1), (0.6, 0.1), (0.6, 0.4), (0.3, 0.4), (0.3, 0.8), (0.1, 0.8)])
print(l_shape.contains(0.2, 0.7), l_shape.contains(0.5, 0.7))     # 竖杠里的点、L 缺口里的点

bowl = Zone("食盆", [(0.6, 0.6), (0.95, 0.6), (0.95, 0.95), (0.6, 0.95)])
print([round(v, 2) for v in watch_window([bowl])])               # 检测器只需要看的那一块：(左, 上, 右, 下)
print(watch_window([l_shape, bowl]))                             # 区域分散：窗口盖不住大部分画面，None 表示看全图
EOF
```

```
True False
[0.55, 0.55, 1.0, 1.0]
None
```

- `Zone.contains` 用的是**射线法**（`point_in_polygon`）：从点向右画一条射线，数它穿过多边形的边几次，奇数次就在里面。
  所以凹多边形（L 形）也对。
- `watch_window` 回答的是另一个问题：**检测器只需要看画面的哪一块？** 所有区域的外接矩形加一点余量，最小不小于画面的 30%
  （放大再多也没用），长宽比调成和网络输入一致。这就是第 2 章说的"区域圈得集中，识别距离更远"背后的函数。
  覆盖超过画面 72% 就不值得放大，返回 `None`。
- 用户在网页上画的区域还要过 `parse_zones` 的检查：名字、点数、范围（0～1）、面积太小、边交叉成"蝴蝶结"（`self_intersects`）。
  **凡是来自外面的输入都要检查**，哪怕"外面"只是你自己的手机。

### 实验 3：故意弄坏它，看测试能不能发现

测试是这个项目的说明书，也是安全网。试一试：**在一个临时副本里**改一个符号，看测试有没有反应：

```bash
export PYTHONDONTWRITEBYTECODE=1                         # 见本节末尾的提醒
SRC=$(pwd)                                               # 项目目录，下面还要用
mkdir /tmp/mutant && cp -r catcam tests /tmp/mutant/ && cd /tmp/mutant
grep -n "self._cand_count >= self.enter_frames" catcam/zones.py        # 找到判断"够不够 enter_frames 次"的那一行
sed -i 's/self._cand_count >= self.enter_frames/self._cand_count > self.enter_frames/' catcam/zones.py
python3 -m unittest tests.test_zones
```

`>=` 改成 `>`，等于"要多看一次才算进入"。我们实测，`test_zones` 里有 5 个测试失败：

```
FAIL: test_changing_the_zones_closes_the_stay_and_the_cat_enters_the_new_one (test_zones.SetZonesTest...)
FAIL: test_direct_switch (test_zones.TrackerTest...)
FAIL: test_enter_needs_consecutive_frames (test_zones.TrackerTest...)
FAIL: test_leave_to_open_floor_after_grace (test_zones.TrackerTest...)
FAIL: test_lost_closes_stay (test_zones.TrackerTest...)
```

**测试在保护你。** 换个地方再试一次——把 `now - self.last_in_current >= self.leave_seconds` 里的 `>=` 改成 `>`（"离开宽限期差一丁点"）：

```bash
cp $SRC/catcam/zones.py catcam/zones.py                # 先还原
sed -i 's/now - self.last_in_current >= self.leave_seconds/now - self.last_in_current > self.leave_seconds/' catcam/zones.py
python3 -m unittest tests.test_zones
```

结果是 `OK`：**27 个测试一个都没失败。** 这个改动没有被任何测试发现——因为没有测试恰好卡在"离开了整整 `leave_seconds` 秒"这个边界上。
这叫"存活的变异体"（mutant）：测试通过了，不代表它们真的守住了每一个边界。
写一个能把它抓出来的测试，是[第 7 章](07-exercises.md)的第一个题目。

> 提醒：Python 会缓存编译结果（`__pycache__`）。如果你在同一秒里连着改几个符号，缓存可能会让你测到的不是你刚改的版本。
> 做这类实验时加上 `PYTHONDONTWRITEBYTECODE=1`，或者每次删掉 `__pycache__`。我们第一次做这个实验时就被它骗过。

## 3.5 找猫：全图找，找到再跟

`finder.py` 解决的是检测器的核心矛盾：**看全图又慢（768×1024 要 120～150 ms）又看不清远处的猫。** 所以分两步：

```mermaid
flowchart TD
    A["没有在跟的猫"] -->|"看整幅画面（或区域所在的那块）<br/>要求置信度 ≥ min_conf"| B{"找到猫了吗"}
    B -->|"没有"| A
    B -->|"找到了"| C["在跟这只猫"]
    C -->|"只看猫周围一小块<br/>用小引擎，每秒 10 次<br/>置信度 ≥ track_conf 就认"| D{"这一次看到了吗"}
    D -->|"看到了"| C
    D -->|"连续 4 次没看到<br/>或 3 秒只靠勉强的检测"| A
```

![先看全图找猫，找到后只看猫周围一小块；猫躲到柜子后面就跟丢，出来后重新找到（动图）](images/follow.gif)

*动图：跑的是项目里真正的 `CatFinder`（`catcam/finder.py`），检测器是假的（猫被柜子挡住时什么也"看"不到），画面是画的。
白色虚线框是看全图，青色框是这一次只看的那一小块，橙色框是猫；底下每道竖线是一次检测。*

- 小块里猫更大，所以更准；又因为就在刚才猫的位置附近，**置信度只要 0.15 就认**——背影、模糊的猫正是模型"不太确定"的那种。
- 两次检测之间，画面上的框按猫的速度往前推（`CatTrack.predict`），所以看到的框是贴着猫走的，而不是停在上一次检测的位置。
- 如果只靠勉强的检测撑了超过 3 秒、没有一次达到 `min_conf`，就放弃这条跟踪：它可能已经跟到别的东西（一个靠垫）上了。

`CatTrack` 是**纯几何和时钟**，不碰网络，所以能在电脑上测。试一个：

```bash
python3 - <<'EOF'
from catcam.finder import CatTrack

track = CatTrack()
track.start(0.0, (0.40, 0.40, 0.50, 0.50))                          # t=0 时找到了猫
track.update(0.1, [("cat", 0.8, (0.43, 0.40, 0.53, 0.50))], 0.15, 0.3)   # 0.1 秒后它向右挪了 0.03
print([round(v, 3) for v in track.predict(0.3)])                    # 到 t=0.3 它大概在哪里
EOF
```

```
[0.46, 0.4, 0.56, 0.5]
```

猫在 0.1 秒里向右挪了 0.03，预测 0.2 秒后它又向右挪了约 0.03（速度做了平滑，所以不是翻倍）。
这套"找到后贴着看"在模拟里把"框压在猫身上"的比例从 20% 提到 83%（1 米/秒、快门 33 ms、4 米），数字和方法在项目 README 的"猫在动、背对镜头时"一节。

检测网络本身——输入输出是什么、为什么输入大小这么重要——是[第 4 章](04-how-the-model-sees.md)的内容。

## 3.6 摄像头采集

`backends.py` 里的 `CsiCapture` 用 OpenCV 打开一条 GStreamer 管道：

```
nvarguscamerasrc sensor-id=0 sensor-mode=3 !
  video/x-raw(memory:NVMM),width=1640,height=1232,framerate=15/1,format=NV12 !
  nvvidconv flip-method=0 interpolation-method=5 !
  video/x-raw,width=640,height=480,format=BGRx !
  videoconvert ! video/x-raw,format=BGR !
  appsink drop=true max-buffers=1 sync=false
```

一段一段看：

- `nvarguscamerasrc`：Jetson 自带的摄像头源，画面直接走板子上的 ISP（图像信号处理器，硬件做去马赛克、自动曝光、降噪）。
  `sensor-mode=3` 是 IMX219 的 1640×1232 模式：全视野、2×2 合并像素，暗处更干净。
- `nvvidconv`：硬件缩放和转格式。**它的缩放算法默认是最近邻**（`interpolation-method=0`），缩小时直接丢像素，会毁掉远处小目标的细节。
  我们把它改成 5（最好），这一项是 VIC 硬件做的，不花 CPU。（发现过程见 3.9。）
- `videoconvert`：BGRx → BGR，这一步在 CPU 上。
- `appsink drop=true max-buffers=1`：**永远不排队**。程序忙的时候，旧帧直接丢掉，下一次拿到的一定是最新的。
  对"盯猫"这个用途，延迟比不丢帧重要得多。

采集线程一直读，主循环调 `read()` 拿"还没取过的最新一帧"。这样如果摄像头卡住了，主循环能**发现**它卡住了（超时返回 `None`），而不是被它一起卡死。
再往上一层还有一道保险：**20 秒没有任何画面，程序会主动退出**（`os._exit(3)`），交给 systemd 重启。

## 3.7 存储和网页

**历史库**（`store.py`）：事件存在 SQLite 里，一张 `events` 表。几个为"扛断电"做的选择：
`PRAGMA journal_mode=WAL`（先写日志再合并，断电不会留下写了一半的页）、`synchronous=FULL`（每次写都真的落盘——事件很少，负担得起）、
启动时 `PRAGMA quick_check`（数据库坏了就改名保留、重新建一个，而不是让程序起不来）。
照片只存文件名，旧的按"保留多少天、总共多大"自动清理；事件行（很小）留着。

**配置和样本的写入**是另一种办法——"先写临时文件、`fsync`、再改名"（`config.py` 的 `_write`、`samples.py` 的 `_write`）：
改名在文件系统上是原子的，断电后你看到的要么是完整的旧文件，要么是完整的新文件，不会是半个。

**网页服务**（`web.py`）：标准库的 `ThreadingMixIn + HTTPServer`，每个请求一个线程。
主循环往 `Shared` 里放"最新的 JPEG"和"当前状态"，网页线程从里面取：
- `/stream.mjpg` 是 **MJPEG**——一个永远不结束的 HTTP 响应，里面是一张接一张的 JPEG，浏览器的 `<img>` 标签原生支持，不需要 JavaScript 解码。最多同时 6 路。
- `/api/*` 是 JSON 接口，网页 App（`static/app.js`，不依赖任何前端框架）和你的脚本用的是同一套。
- 区域保存时，网页线程不直接改状态机，而是把请求放进 `Shared`，**由主循环在两帧之间取走并应用**。这样状态机永远只被一个线程碰，没有锁的问题。

**访问口令**（`auth.py`）里有几处值得学的小设计：
- 口令的字母表里没有 `i l o 0 1`：它要在手机上敲。
- 登录成功后的 cookie 是 `随机数.HMAC(随机数)`，**没有时间戳**——板子没有电池时钟，刚开机时时间可能是错的，用时间戳做过期会出怪事。
  换口令会让所有 cookie 失效（HMAC 的密钥里含口令）。
- 比较口令用 `hmac.compare_digest`（耗时和内容无关，防计时攻击）；连错 5 次锁 1 分钟，失败时还故意 `sleep(0.4)`；记录失败的表有上限，7×24 小时跑也不会撑爆内存。
- HTML 页面的响应头里带严格的 CSP（内容安全策略），页面只能加载自己的脚本。

## 3.8 部署：systemd 守护

`deploy/catcam.service.in`（`install-service.sh` 会把其中的用户和目录填好装进 `/etc/systemd/system/`）：

```ini
[Service]
User=@USER@
WorkingDirectory=@DIR@
ExecStartPre=-+/bin/systemctl restart nvargus-daemon      # 每次启动前先把摄像头服务重启干净
ExecStartPre=/bin/sleep 2
ExecStart=/usr/bin/python3 -u -m catcam --backend jetson --config @DIR@/config.json
Restart=always                                            # 退出了就拉起来
RestartSec=3
KillSignal=SIGTERM                                        # 先礼后兵：让程序有机会关摄像头
TimeoutStopSec=15
```

- `ExecStartPre=-+...` 里的 `-` 表示"失败也没关系"，`+` 表示"用 root 身份执行"（程序本身以普通用户运行，没有权限重启系统服务）。
  为什么要重启摄像头服务？因为上一次程序如果是崩掉的，`nvargus-daemon` 可能卡在坏状态（"Failed to create CaptureSession"）。
- 程序**遇到摄像头断流会主动退出**，`Restart=always` 把它拉起来：**让它崩，而不是让它坏**——一个半死不活的进程比一个干净重启的进程难处理得多。
- 程序收到 `SIGTERM` 时抛 `SystemExit`，让 `finally` 块有机会关摄像头：被强杀的摄像头会话会让下一次打开失败。

## 3.9 踩过的坑：这个项目是怎么一步步变对的

下面每一条都是真实发生过的，每一条都在 README 里有更详细的数据。读它们比读任何"最佳实践"清单都管用。

| 坑 | 现象 | 原因 | 怎么解决的，学到什么 |
|---|---|---|---|
| 摄像头采集崩溃 | 进程退出，还带崩摄像头服务（`nvargus-daemon`），报 `nvbuf_utils: dmabuf_fd ... NOT found` | jetson-utils 自带的 `csi://` 在这套环境下，不转 180° 就必现 | 改用 OpenCV + GStreamer 自己拼管道。**别在不稳的库上硬撑，换成更标准的路径** |
| 3 米外的猫认不出 | 实测 3 米处只有约 30% 的试验认得出 | 算出来的：62° 视野下 3 米处画面宽 3.6 米，35 厘米的猫在 512 宽的网络输入里只有约 50 像素，YOLOv8n 小于 40 像素基本认不出 | 更大的输入、只看区域并放大。**先算，再改**（第 4 章） |
| 缩小画面毁掉小目标 | 同上的一个次要因素 | `nvvidconv` 默认最近邻缩放，直接丢像素 | 一个参数，零成本。**默认值不一定是你要的值** |
| 猫一跑就认不出 | 拖开 8 个像素，识别率从 50% 掉到 17%；16 个像素几乎全丢 | 运动模糊。自动曝光在暗处能把快门拉到 66 ms，1 米/秒的猫在 4 米处就拖开 22 个像素 | 限制最长曝光、关时域降噪、找到后贴着看。**用数据找到"断崖"，别凭感觉** |
| 退出时崩溃 | 同一个进程里有第二个 TensorRT 引擎时，进程退出会 BUS 错误 | TensorRT 记住第一个 logger，logger 被垃圾回收后继续用它 | 全局唯一的 logger（`yolo.trt_logger`）。**C++ 库的生命周期要求，Python 的垃圾回收不知道** |
| 板子抖动、服务重启 | 服务运行时再起一个 TensorRT 进程，整板抖动，20 秒没有画面，看门狗让服务退出重启 | 2GB 内存，可用只有约 150 MB | 要做重活先停服务。**资源紧的设备上，"能同时跑"不等于"该同时跑"** |
| 满载几分钟后掉电重启 | 640×480 满载约 3 分钟，板子硬复位，没有关机记录 | 疑似供电不够 | `max_fps` 让 GPU 有空闲；`dmesg \| grep "OC ALARM"` 数过流告警。**用能观测的指标，别靠猜** |
| 数据库放错地方 | 在 WSL 里放在 `/mnt/c` 上，SQLite 报错 | WAL 需要的共享内存映射，WSL 访问 Windows 磁盘的方式不支持 | 放在 Linux 自己的目录。**"文件系统"不是透明的** |
| `.local` 名字打不开 | 电脑上 `catcam.local` 解析成了 `198.18.x.x` | 电脑上的代理用了 fake-ip DNS，把 `.local` 劫持了 | 直接用 IP。**网络问题，先看 DNS 返回了什么** |

## 检查点

- [ ] 能不看文档，画出"摄像头 → 后端 → 主循环 → 状态机 → 数据库 / 网页"的数据流
- [ ] 跑了实验 1，看到 134 → 1 的差别；能解释 `enter_frames` 和 `leave_seconds` 各挡住了哪种抖动
- [ ] 跑了实验 3，看到了 5 个测试失败，以及那个"存活的变异体"
- [ ] 能说出"没人看时不压 JPEG"、"写数据库失败不停摄像头"、"让它崩而不是让它坏"各自对应代码里的哪一处

## 想一想

1. `ZoneTracker` 的状态机为什么要自己维护一个 `last_in_current`，而不是直接用"最后一次看到猫的时间"？（提示：猫在区域外活动时，"最后看到猫"一直在更新。）
2. 如果换成 `leave_seconds=0`、`enter_frames=1` 的"裸判断"，在什么场合反而是对的？（想想：一个每帧都准确、不抖的检测器，比如在俯拍的、猫离得很近的画面里。）
3. 把 `appsink` 的 `drop=true max-buffers=1` 改成排队不丢帧，在检测慢的时候会发生什么？为什么对"盯猫"来说是更糟的？
4. 主循环为什么不直接让网页线程去改区域，而要通过 `Shared` 排队？如果让两个线程同时改，可能出什么错？

下一章：[模型怎么看图](04-how-the-model-sees.md)。
