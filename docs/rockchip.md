# Rockchip RK3588（Orange Pi 5 Pro、Radxa Rock 5……）：走 NPU 的路线

状态：**模型这一侧已经做完，并在模拟器里验证过；还没有在真板子上跑过。**
没做的部分写在最后，拿到板子的第一个小时就不用再摸索了。

为什么要看它：Jetson Nano 2GB 已经停产停更（JetPack 4.6、Python 3.6、TensorRT 8.0，不会再有新软件），
供货也在萎缩。RK3588 的板子有 4～16 GB 内存、三核 6 TOPS 的 NPU、新的 Linux 和 Python，价格差不多。
代价是工具链不同：NPU 要用瑞芯微自己的转换器（RKNN）做出来的 8 位模型，不能用 TensorRT 引擎。

## 网络怎么切

```
摄像头画面 ──► 等比缩放(letterbox)、RGB uint8 ──► [ NPU：主干、颈部、检测头最后的 6 个 1x1 卷积 ]
                                                        │ 三个网格各一个"框"张量(64 通道)和一个"类别"张量(80 通道)
                                                        ▼
                                               [ CPU：catcam.yolo.decode_split ]
                                                 sigmoid、框距离的 softmax、锚点、步长、NMS
                                                        ▼
                                                  检测框（和以前一样）
```

- 网络在检测头每个分支的最后一个卷积后面切开（`tools/convert_rknn.py` 按名字找这 6 个张量）。
  后面的 sigmoid、对 16 个距离档做 softmax、锚点和步长，8 位数表示不了，在 NPU 上也慢，所以放到 CPU 上做。
- `decode_split` 只对"可能有想要的类别、且分数过线"的网格点做解码，开销很小。
  它和"整个网络的输出"逐格独立算出来的结果做过对照测试（`tests/test_yolo.py`）。
- 除以 255 写在模型里面：NPU 直接吃原图（uint8 RGB）。
- `detect()` 之后的一切（找猫、追踪、区域、网页）都不用改。

## 电脑这一侧：转换模型

需要 x86-64 的 Linux 电脑（WSL2 就行）。`tools/setup_rknn_env.sh` 建一个独立的环境
（约 1.5 GB：rknn-toolkit2 2.3.2、torch 2.4.0 CPU 版——工具包一启动就要 import 它——以及固定了版本的
numpy、protobuf、onnx、onnxruntime、scipy、opencv，脚本里写了每个为什么要固定）。

```sh
bash tools/setup_rknn_env.sh                       # 只做一次，装到 ~/rknn-env
export PY=~/rknn-env/bin/python

# 1. 8 位量化用的校准图片（更好的办法：用真摄像头拍的、有真猫的画面，白天和晚上都要有）
$PY tools/make_calib.py --size 768x1024 --count 120 --out calib/768x1024 \
    --backgrounds 画面1.jpg 画面2.jpg --cats 猫1.jpg 猫2.jpg --detector yolov8n_768x1024.onnx

# 2. 转换（.onnx 就是 tools/export_yolo.sh 导出的那些）
$PY tools/convert_rknn.py yolov8n_768x1024.onnx models/yolov8n_768x1024.fp16.rknn --quant fp16
$PY tools/convert_rknn.py yolov8n_768x1024.onnx models/yolov8n_768x1024.int8.rknn --quant int8 \
    --dataset calib/768x1024/list.txt

# 3. 8 位数损失了多少？同样的场景分别过浮点 ONNX 和 NPU 模拟器
$PY tools/range_test.py 房间.jpg 猫*.jpg --degrade --blur 0,8 --places 15 \
    --pipe 1024x768:yolov8n_768x1024.onnx \
    --pipe 1024x768:yolov8n_768x1024.onnx@fp16 \
    --pipe 1024x768:yolov8n_768x1024.onnx@int8=calib/768x1024/list.txt
```

模拟器打不开已经做好的 `.rknn`（报 "not support inference on the simulator"），只能在同一次运行里从 ONNX
现场构建模型，所以 `@int8=...` 这种参数每次都会重新量化一遍。

路上踩到的两个坑：这台电脑的 pip 配置里多挂了一个 PyTorch CUDA 源（脚本会忽略全局 pip 配置）；
工具包自己声明的依赖会把几个 GB 的 CUDA 版 torch 拉下来。

## 在模拟器里的结果

做法：`tools/range_test.py` 把 4 张猫照按真实大小（35 cm 宽）贴进一张**没出现在校准图片里**的房间画面
（`--degrade`：模拟镜头的软和噪点），同样的场景分别过浮点 ONNX 和 NPU 模拟器。每格是"最佳 cat 置信度的平均值
（置信度 ≥ 0.3 的试验占比）"。转换很快：FP16 约 1 秒，INT8 约 13 秒（384x512）到 50 秒（768x1024，120 张校准图）。

大网络 768x1024，画面 1024x768，每格 12 次试验：

| 距离（猫宽占画面） | 3 m (9.7%) | 4 m (7.3%) | 5 m (5.8%) | 6 m (4.8%) | 7 m (4.1%) |
|---|---|---|---|---|---|
| 浮点 ONNX（现在用的） | 0.52 (67%) | 0.42 (58%) | 0.38 (50%) | 0.28 (42%) | 0.16 (17%) |
| RKNN FP16 | 与浮点完全一样 | | | | |
| RKNN INT8 | 0.50 (67%) | 0.41 (50%) | 0.37 (50%) | 0.26 (42%) | 0.15 (8%) |
| RKNN INT8 + `--hybrid` | 0.50 (67%) | 0.40 (58%) | 0.36 (50%) | 0.25 (33%) | 0.14 (8%) |

小网络 384x512，画面 640x480，每格 60 次试验（`--places 15`）：

| 距离（猫宽占画面） | 2 m (14.5%) | 3 m (9.7%) | 4 m (7.3%) | 5 m (5.8%) | 6 m (4.8%) | 空房间最高分 |
|---|---|---|---|---|---|---|
| 浮点 ONNX | 0.47 (58%) | 0.26 (37%) | 0.13 (10%) | 0.09 (0%) | 0.09 (0%) | 0.11 |
| RKNN FP16 | 与浮点完全一样 | | | | | |
| RKNN INT8 | 0.48 (58%) | 0.29 (38%) | 0.16 (12%) | 0.13 (0%) | 0.13 (0%) | 0.17 |
| RKNN INT8 + `--hybrid` | 0.46 (55%) | 0.26 (37%) | 0.14 (10%) | 0.10 (0%) | 0.09 (0%) | 0.12 |

猫在动（糊 8 像素）时两个网络的 FP16 / INT8 也是一样的关系。读法：

- **FP16 和浮点逐格一样**：说明切法、CPU 解码、颜色顺序、缩放这一整条都是对的。
- **INT8 基本不伤识别**：命中率和浮点相差在一两次试验以内，平均分差 0.01～0.02（大网络略低，小网络略高）。
  小网络的 INT8 会把低分整体抬高约 0.03～0.04（空房间最高分 0.11 → 0.17）：不影响 0.3 的接受线，但追踪用的
  `track_conf`（0.15）和自动收集样本的门槛（0.15）会更容易被碰到，换成真猫校准后再看。
- **`--hybrid 0.999` 没用**：几乎所有层都被留在 FP16（文件大小和 FP16 一样），结果当然接近浮点，但没有 INT8 的速度。
  想用得把阈值降下来（没试过更低的）。
- 解码的 CPU 开销：只找猫约 0.1 ms，找猫加 7 种动物约 0.12 ms，80 类全要约 0.35 ms（这台电脑上；板子慢几倍也可以忽略）。

别过度解读：模拟器不等于真 NPU（最终要在板子上确认）；校准图片是替身；场景是 4 只猫贴进 1 个房间。
看的是浮点和 8 位之间的差别，不是绝对数字。**速度只有板子能告诉我们。**

## 板子上还没做的事

因为还没有板子跑起来，下面这些都没做。按这个顺序：

1. **驱动和运行库的版本。** 模型是用 2.3.2 版工具包做的；板子上的运行库（`librknnrt.so`）和
   `rknn-toolkit-lite2` 要是同一个版本，NPU 驱动也要够新。在板子上查：`dmesg | grep -i rknpu`、
   `sudo cat /sys/kernel/debug/rknpu/version`、`strings /usr/lib/librknnrt.so | grep "librknnrt version"`
   （厂商 6.1 内核带驱动；主线内核的镜像可能没有）。如果镜像里的运行库比 2.3.2 旧或新，就用对应版本的工具包
   重新转换（再建一个 venv，几分钟的事）。
   2.3.2 要用的文件，来自官方仓库（airockchip/rknn-toolkit2，标签 v2.3.2）：
   `rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so`（7,726,232 字节，git blob
   `e53a2b6ec332f2863df5c70cd9f6ebec9dbef397`），以及 PyPI 上的 `rknn-toolkit-lite2==2.3.2`
   （Ubuntu 22.04 用 cp310，Debian 12 用 cp311，约 0.5 MB）。
2. **速度。** 这里完全没法知道 NPU 有多快：公开数字是 YOLOv8n 在 640x640 INT8 下 17～26 ms，FP16 约慢三倍；
   768x1024 的像素是它的 1.9 倍。要在板子上量，单核和 `core_mask` 设成 `0_1_2`（三核）各量一次。
3. **摄像头。** `catcam/backends.py` 现在走的是 Jetson 的 `nvarguscamerasrc`。最稳的第一步是 USB 摄像头
   （OpenCV/V4L2）；MIPI 摄像头需要瑞芯微的 ISP 调校文件。
4. **用真摄像头校准。** 上面这套是贴图做的替身；8 位的数值范围最好来自真摄像头拍到的真猫
   （设置里的「存一张样本」「连拍」）。
5. **授权。** YOLOv8 是 AGPL-3.0（Ultralytics）。要卖之前必须先解决。
