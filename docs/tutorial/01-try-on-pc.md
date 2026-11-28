# 第 1 章　先在电脑上跑起来

> **目标**：不用开发板，让整套系统在你的电脑上跑起来——有网页、有一只会走动的"模拟猫"、有区域、有历史记录——并且跑通测试。
> **需要**：一台能装 Python 3 的电脑（Windows 请用 WSL2，Linux、macOS 直接用）。
> **时间**：约 20 分钟。

## 1.1 为什么先在电脑上跑

硬件项目最大的坑是：**每改一行代码都要上板子试**——复制文件、重启服务、等摄像头、等模型加载。板子上编一个检测引擎要 10 多分钟。

所以这个项目一开始就把"硬件"关在一个小盒子里：程序的其他部分（区域判断、防抖、数据库、网页）只通过一个很窄的接口和它说话——

```python
frame, point, box = backend.read()    # 一帧画面、猫的中心点、猫的框；这一帧没有猫就是 None
```

接口的一边是真实的 `JetsonBackend`（摄像头 + 检测网络，只能在 Jetson 上跑），另一边是 `FakeBackend`
（一间画出来的小房间，里面有沙发、食盆，一只沿着固定路线走动的"猫"）。**除了这一个接口，其余代码在电脑上和板子上一模一样。**
所以逻辑、界面、数据库的毛病都能在电脑上改完，到板子上只需要验证"真摄像头 + 真模型"这最后一步。

这种做法在嵌入式开发里很常见，值得记住：**把硬件隔离在接口后面，其余部分才能在没有硬件的地方开发和测试。**

## 1.2 准备环境

**Windows**：装 WSL2（带 Ubuntu）。在管理员 PowerShell 里：

```powershell
wsl --install -d Ubuntu
```

装完重启，打开"Ubuntu"，按提示设用户名和密码。下面的命令都在这个 Ubuntu 终端里执行。
（我们没有在原生 Windows 上测过，所以推荐 WSL2。）

**Linux / macOS**：直接用自带的终端。

确认有 Python 3 和 git（Ubuntu 上缺什么就装什么）：

```bash
python3 --version      # 3.6 以上都行；板子上是 3.6，我们的电脑是 3.12
git --version
sudo apt update && sudo apt install -y python3-venv python3-pip git     # Ubuntu / WSL 才需要
```

> **踩过的坑**：在 WSL 里，请把项目放在 Linux 自己的目录（`~` 下面），**不要放在 `/mnt/c`、`/mnt/d` 这些 Windows 磁盘上**。
> 程序用 SQLite 存历史记录，它的 WAL 模式在 WSL 访问 Windows 磁盘的方式（9p / DrvFs）上不能正常工作，数据库会报错。

建一个只属于这个项目的 Python 环境，装两个包（`numpy` 做数组计算，`opencv-python-headless` 画图和编码 JPEG；
有了它网页上才有画面）：

```bash
cd ~
python3 -m venv catcam-venv
. catcam-venv/bin/activate
pip install numpy opencv-python-headless
```

> 国内网络慢的话，在 `pip install` 后面加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。
> 以后每次开新终端，先 `. ~/catcam-venv/bin/activate` 再继续；提示符前出现 `(catcam-venv)` 就对了。

## 1.3 拿到代码，写配置

```bash
cd ~
git clone <仓库地址>
cd JetsonCatCam            # 进到有 catcam/ 文件夹的那一层（如果仓库里还有别的项目，它在其中一个子文件夹里）
cp config.example.json config.json
```

`config.json` 是整个程序的配置。我们现在只要让模拟的猫走得快一点，好在几十秒里看到事件：用任何编辑器打开它，
在 `"port": 8080,` 下面加一行 `"fake": {"speed": 0.3},`：

```json
{
  "port": 8080,
  "fake": {"speed": 0.3},
  "data_dir": "data",
  "auth": {"enabled": true, "code": ""},
  ...
}
```

（`fake.speed` 是"每秒走画面宽度的几分之几"，默认 0.05，要等很久才走到下一个区域。）

JSON 的格式很严格：每一项后面要有逗号（最后一项除外），引号要用英文的。改坏了，Python 的报错里会写出出错的行和列。

## 1.4（可选）先灌一段历史

模拟猫刚启动时没有历史，"历史"页是空的。想直接看到三周的记录，**在第一次启动之前**跑这个脚本：

```bash
python3 tools/seed_demo.py
```

```
632 made-up events in data/catcam.db
```

它用 `config.example.json` 里那两个区域（沙发、食盆）的名字编出三周的"用餐"和"午睡"，只用于演示。
如果数据库里已经有事件（比如你已经启动过一次），它会拒绝，免得把编造的数据混进真的记录：
这时按 `Ctrl+C` 停掉程序，删掉 `data/` 文件夹再来。

## 1.5 启动

```bash
python3 -m catcam --backend fake
```

`-m catcam` 的意思是"把 `catcam` 文件夹当一个 Python 包运行"，入口是 [`catcam/__main__.py`](../../catcam/__main__.py)；
`--backend fake` 选择模拟后端（真板子上用 `--backend jetson`）。

第一次启动你会看到：

```
catcam 0.4.0: web ui on port 8080
============================================================
第一次启动，已生成访问口令：k7m2x9qa4p
随时查看：python3 -m catcam code   （在项目目录里执行）
============================================================
18:11:37 出现
18:11:38 进入 沙发
18:11:41 离开 沙发
18:11:41 进入 食盆
```

- **访问口令**是第一次启动时随机生成的 10 位字母数字（上面是举例，你的不一样），存在 `data/access_code`。
  相机拍的是你的家，所以网页默认要口令才能看。
- 下面每一行是一个**事件**：猫"出现"在画面里、"进入"某个区域、"离开"某个区域。
  这些是下一章要讲的状态机的输出，后面它们会被存进数据库，并变成网页上的历史记录。

程序一直在前台跑，`Ctrl+C` 结束。

## 1.6 打开网页，逛一圈

在电脑浏览器（Windows 用户用 Windows 上的 Chrome 或 Edge 就行，WSL2 会自动把端口转过去）打开 `http://localhost:8080`，
输入口令登录：

![登录页](images/login.png)

登录后浏览器会记住 180 天。接下来按下面的清单逛一圈，每一项都能马上看到效果：

1. **实时**页：画面里那只橙色的猫在沙发和食盆之间走。顶部写着"猫在：沙发"和"已经 N 秒"，下面是"今天各区域停留"和"最近事件"
   （进入时还会留一张小照片）。

   ![实时页：模拟的猫在沙发和食盆之间走（动图）](images/live.gif)

   *动图：模拟模式下录的实时页（猫和房间是画出来的）。页面上的文字每秒刷新一次，所以会比画面慢一拍。*

2. 打开 **设置 → 检测诊断**，回到实时页：画面上多出了几种框。黄框是"模型认出的猫"（带置信度）；灰框带问号是
   "有点像猫，但没到阈值"（模拟后端故意放了一个，在沙发的角上）；白色细框是"检测范围"。
   真板子上调试"为什么没认出来"，第一步就是看这个。

   ![检测诊断打开后的实时页](images/live-debug.png)

3. 打开 **区域** 页，自己画一个区域：点"＋ 新区域"，在画面上依次点出几个角（比如包住地板正中那条路），
   给它起名"过道"，点"保存区域"。回到实时页：猫走过过道时会出现"进入 过道"。**保存后立刻生效，不用重启程序。**

   ![画一个叫"过道"的区域、保存、回到实时页看猫走进去（动图）](images/zone-draw.gif)

   *动图：整个操作过程（蓝色圆圈是点击的位置）。"猫在"那行字要等猫在新区域里待够几帧才会换，再加上页面每秒才刷新一次，
   所以会比画面慢一点，不是出错。*

4. 打开 **历史** 页（做了 1.4 的话）：每天各区域停留时间的柱状图，点某一天可以看按小时的分布和当天所有事件，
   右上角能导出 CSV。

   ![历史页](images/history.png)

5. 打开 **设置** 页看看：设备信息、存储用量、检测诊断、"存一张样本"和"连拍 20 秒"（第 5 章训练模型时要用）。

   ![设置页](images/settings.png)

## 1.7 用脚本和它说话

网页只是这个程序的一个客户端。所有数据都有 HTTP 接口，登录后（浏览器用 cookie，脚本用请求头）就能取。
**再开一个终端**（也要先 `. ~/catcam-venv/bin/activate`，然后 `cd ~/JetsonCatCam`）：

```bash
curl -s http://localhost:8080/api/hello                       # 不用口令：让客户端认出这是一台相机
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8080/api/state    # 没带口令：401
CODE=$(cat data/access_code)
curl -s -H "Authorization: Bearer $CODE" http://localhost:8080/api/state    # 带了口令：当前状态
```

```
{"app": "catcam", "api": 1, "version": "0.4.0", "name": "my-pc", "login": true}
401
{"now": 1795428704.42, "status": "ok", "fps": 9.9, "present": true, "zone": "食盆", "since": 1795428701.49,
 "totals": {"沙发": 3.3, "食盆": 2.9}, "visits": {"沙发": 1, "食盆": 1}, "events": [ ... ], "zones": ["沙发", "食盆"], ...}
```

完整的接口列表在项目 [README](../../README.md) 的"接口"一节。有了它，你可以用任何语言写自己的客户端：
画一张每天的图、猫进食盆时让家里的灯闪一下、把数据汇进别的系统……（[第 7 章](07-exercises.md)有几个题目。）

> **试试防猜口令的锁**：登录页背后是 `POST /api/login`，口令连错 5 次，这个地址就被锁 1 分钟（这一分钟里连对的口令也进不去，之后自动解开）：
>
> ```bash
> for i in 1 2 3 4 5 6; do curl -s -o /dev/null -w "%{http_code} " -X POST \
>   -H 'Content-Type: application/json' -d '{"code":"wrong"}' http://localhost:8080/api/login; done; echo
> # 401 401 401 401 401 429
> ```
>
> 第六次得到的是 429（试得太多了）。这是一个小而真实的安全设计，第 3 章会讲它。

## 1.8 跑测试

停掉程序（`Ctrl+C`）。项目目录下：

```bash
python3 -m unittest discover -s tests
```

最后一行应该是 `OK`，后面可能跟着 `(skipped=1)`：有一个测试要用你没装的包，被跳过了，不算失败。
（我们在只装了 `numpy` 和 `opencv-python-headless` 的全新环境里跑，是 `OK (skipped=1)`。）
中间会打印几行 `history database is damaged`、`could not save a snapshot` 之类的话，
那是测试**故意**制造的错误（测"数据库坏了会怎样"），不用管。

想只跑一个模块、看每个测试的名字：

```bash
python3 -m unittest -v tests.test_zones
```

测试的名字是用大白话写的（比如"猫在区域里闪一两帧不算进入"）：它们既是检查，也是这个程序行为的说明书。
如果装了 `numpy`/`opencv` 才能跑的那几组（检测网络的数值测试）没装，会被跳过并说明原因，不算失败。

## 检查点

- [ ] 浏览器里能登录，实时页上看到猫在走，顶部会变成"猫在：沙发/食盆"
- [ ] 画了一个新区域，保存后猫走过它时终端里打印了"进入 过道"
- [ ] `curl` 不带口令得到 401，带口令得到 JSON
- [ ] `python3 -m unittest discover -s tests` 以 `OK` 结束

## 想一想

1. 为什么 `zones.py`（区域和防抖）只用 Python 标准库，连 `numpy` 都不用？（提示：它在哪些地方要被测试和运行？）
2. 模拟后端的猫沿着固定路线走，没有一丝"检测抖动"。这样测出来的状态机，和真摄像头上会有什么不一样？
   （第 3 章的实验会专门造"抖动"。）
3. 页面和视频是普通 HTTP，没有加密，口令却要求登录。这样的安全够用吗？在什么前提下够用？（README 的"安全"一节有作者的答案。）

## 常见问题

| 现象 | 原因和办法 |
|---|---|
| `ModuleNotFoundError: No module named 'catcam'` | 没有在项目目录里运行。`cd` 到有 `catcam/` 文件夹的那一层 |
| `Address already in use` | 8080 端口被占用。改 `config.json` 里的 `"port"`，或者关掉另一个正在跑的 catcam |
| 网页打开了但没有画面，只有文字 | 没装 `opencv-python-headless`，或者没有在装了它的环境里运行（提示符前没有 `(catcam-venv)`） |
| 登录后又回到登录页 | 浏览器禁用了 cookie，或者口令输错了。`python3 -m catcam code` 重新看口令 |
| WSL 里启动了，Windows 浏览器打不开 `localhost:8080` | 很少见：先试 Windows 的 `http://127.0.0.1:8080`；还不行，在 WSL 里 `hostname -I` 拿到地址，用 `http://<那个地址>:8080` |
| 启动时报数据库错误 | 项目放在了 `/mnt/c` 或 `/mnt/d`（见 1.2 的"踩过的坑"），挪到 `~` 下 |
| `config.json` 报 JSON 错误 | 多了或少了逗号、用了中文引号。报错里有出错的行和列 |

下一章：[在板子上用起来](02-use-on-jetson.md)。
