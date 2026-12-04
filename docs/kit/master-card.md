# 套件母卡制作清单

给做套件的人用，不是给学员的。流程是：用一张新卡做出"母卡" → 复制到量产卡 → 每一套单独上板验收 → 装箱。

> **两条规矩**
> 1. 母卡从一张新卡做起。不要复制自己正在用的那张卡：上面有 SSH 公钥、网页口令和相机拍到的画面。
> 2. 第 4 节和第 6 节末尾的清理命令会删数据，只在母卡和待发货的套件上执行。

## 0. 开工前先定两件事

- [x] **检测模型：预装 YOLOv8n 引擎，随卡附 AGPL-3.0 许可证和对应源码**（第 2 节收集，第 7 节核对）。
  卡上的 JetsonCatCam 程序和模型作为整体按 AGPL-3.0 提供。注意 Ultralytics 的[许可说明页](https://www.ultralytics.com/license)的口径：
  它把"嵌入硬件"和"商业产品"列在企业授权那一栏；走 AGPL 的话，要公开整个衍生作品的完整源码，包括你自己的程序、脚本和配置。
  本清单按公开全部源码来做。以后想闭源，或者数量大了，先问律师或买企业授权。这里不是法律意见。
- [ ] 预装 NVIDIA 的系统镜像再出售，读一下 NVIDIA 的软件许可。
- [ ] **GitHub 上的版本就是要发出去的版本。** 母卡上的代码从 GitHub `git clone`，学员以后用 `git pull` 升级；
  公开的源码也靠它。本地没推送的提交要先推送，包括 `deploy/` 下的出厂配置、密钥服务和 `tools/collect_licenses.py`。

## 需要准备

- 一块确认能正常开机的板子和一个确认能用的摄像头
- 母卡用的新 SD 卡，和量产卡**同品牌、同型号、同容量**（标称一样的卡，实际容量可能略有差别）
- 显示器（HDMI）、键盘、网线、5V/3A 的 USB-C 电源
- 一台电脑（导出模型要用 Linux 或 WSL）和读卡器

## 1. 装系统

- [ ] 下载 JetPack 4.6 的 Jetson Nano 2GB 镜像，用 balenaEtcher 写卡。下载地址和为什么不用 4.6.1，见[附录 E](../tutorial/appendix.md) 第 1 步。
- [ ] 接显示器和键盘开机。向导里：用户名 `catcam`，设一个临时密码（发货前每套另设），计算机名 `catcam`；
  如果问要不要建 swap 文件，选建。
- [ ] 联网后检查版本和 swap：

  ```bash
  head -1 /etc/nv_tegra_release     # "R32 ... REVISION: 6.1" 就是 JetPack 4.6
  swapon --show                     # 除了几个 zram，还应该有一个 swap 文件
  ```

  没有 swap 文件的话补一个（编引擎时内存很紧）：

  ```bash
  sudo fallocate -l 4G /mnt/4GB.swap && sudo chmod 600 /mnt/4GB.swap && sudo mkswap /mnt/4GB.swap
  echo '/mnt/4GB.swap none swap sw 0 0' | sudo tee -a /etc/fstab && sudo swapon -a
  ```

- [ ] 关掉桌面（省内存），重启：`sudo systemctl set-default multi-user.target && sudo reboot`

## 2. 装软件

- [ ] 按[附录 E](../tutorial/appendix.md) 第 3 步装依赖和 jetson-inference。
- [ ] 装项目：

  ```bash
  git clone https://github.com/kaienzhou/JetsonCatCam ~/JetsonCatCam
  mkdir -p ~/JetsonCatCam/models
  ```

- [ ] 在**电脑**上导出两个 ONNX，再把许可证和对应源码收进一个文件夹，整个拷到板子：

  ```bash
  # 【电脑】在项目目录里
  SIZES="384x512 768x1024" bash tools/export_yolo.sh
  ~/yolo-export/.venv/bin/python tools/collect_licenses.py      # 生成 ~/yolo-export/licenses/
  scp -r ~/yolo-export/licenses catcam@<板子地址>:
  ```

  在一台电脑上第一次运行第二条命令时，它会停下来说缺 Ultralytics 的源码包，并给出下载页面：下载它说的那个版本的
  `.tar.gz`（不是 `.whl`），按它给的路径存好，再运行一次。它不会覆盖已有的 `licenses` 文件夹：想重新收集先删掉旧的，
  沿用旧的就跳过这条。

- [ ] 在**板子**上，用许可文件夹里的 ONNX 去编引擎（这样卡上的源码和引擎一定对得上）：

  ```bash
  (cd ~/licenses && sha256sum -c SHA256SUMS)      # 每一行都应该是 OK
  cp ~/licenses/yolov8n_384x512.onnx ~/licenses/yolov8n_768x1024.onnx ~/JetsonCatCam/models/
  ```

- [ ] 在**板子**上编两个引擎（这时服务还没装，板子是空闲的）：

  ```bash
  cd ~/JetsonCatCam
  bash tools/build_engine.sh 384x512      # 约 10 分钟
  bash tools/build_engine.sh 768x1024     # 约 13 分钟
  ```

- [ ] 写出厂配置、装服务、装"首次开机生成 SSH 密钥"：

  ```bash
  cd ~/JetsonCatCam
  cp deploy/config.kit.json config.json
  sudo bash deploy/install-service.sh
  sudo cp deploy/regen-ssh-keys.service /etc/systemd/system/
  sudo systemctl daemon-reload
  sudo systemctl enable regen-ssh-keys.service
  ```

## 3. 母卡验收（清理之前先确认它是好的）

- [ ] `systemctl is-active catcam` 显示 `active`；`journalctl -u catcam -n 60 --no-pager` 里没有报错
- [ ] 在项目目录里 `python3 -m catcam code` 拿到口令；网页有画面，对焦清楚
- [ ] 在镜头前用手机放一张猫的图片，打开"检测诊断"能看到黄框
- [ ] 画一个区域，让"猫"进去，历史页有记录
- [ ] `sudo reboot` 之后什么都不用做，服务自己起来
- [ ] 开着实时页跑 30 分钟，`uptime` 显示期间没有自己重启过
- [ ] 给[说明卡](quickstart-card.html)拍两张照片，放到本目录：`photo-ribbon.jpg`（排线插好的样子）、`photo-board.jpg`（整板接好线）。
  背景垫白纸，别拍进别的东西。顺手核对卡上写的排线方向和实物一致。

## 4. 清理母卡

按顺序执行。**执行完直接关机，这张卡不要再开机**：一开机它又会生成口令和密钥，复制出去大家就一样了。

停服务（不停的话它会重新生成数据），并确认密钥生成服务是开着的：

```bash
sudo systemctl stop catcam
systemctl is-enabled regen-ssh-keys      # 必须显示 enabled，否则复制出来的板子连不上 ssh
```

相机数据和配置：

```bash
cd ~/JetsonCatCam
rm -rf data /tmp/try-data ~/val-set      # 口令、密钥、历史、照片、样本
rm -f config.json.bak config.json.before-* config.try.json
cp deploy/config.kit.json config.json    # 区域清空，设置回到出厂
```

连过 Wi-Fi 的话，删掉保存的网络（只用过网线就跳过）：

```bash
nmcli -f NAME,TYPE connection show
sudo nmcli connection delete "<Wi-Fi 名字>"
```

账号痕迹和日志：

```bash
sudo ls /etc/sudoers.d/                  # 不该有自己加过的免密规则
rm -rf ~/.ssh ~/.gitconfig ~/.git-credentials ~/.cache ~/.python_history ~/.viminfo ~/.lesshst ~/.wget-hsts
sudo rm -f /root/.bash_history
sudo apt-get clean
sudo find /var/log -type f \( -name '*.gz' -o -name '*.[0-9]' \) -delete
sudo find /var/log -type f -exec truncate -s 0 {} +
```

每块板子必须不一样的东西（下次开机会重新生成）：

```bash
sudo truncate -s 0 /etc/machine-id
sudo rm -f /var/lib/dbus/machine-id && sudo ln -s /etc/machine-id /var/lib/dbus/machine-id
sudo rm -f /var/lib/systemd/random-seed /etc/ssh/ssh_host_*
```

核对：

```bash
ls -d ~/JetsonCatCam/data ~/.ssh /etc/ssh/ssh_host_* 2>&1    # 三行都应该是 No such file or directory
wc -c < /etc/machine-id                                      # 0
systemctl is-enabled catcam regen-ssh-keys                   # 两行 enabled
ls ~/licenses                                                # 许可证和源码要留在卡上
```

最后清命令历史并关机：

```bash
unset HISTFILE; rm -f ~/.bash_history
sudo shutdown -h now
```

等半分钟再断电，取出 SD 卡。

## 5. 做镜像、复制

- [ ] 母卡插进电脑的读卡器。**Windows 弹出"需要格式化磁盘"时一律点取消。**
- [ ] 把整张卡读成一个镜像文件。Windows 可以用 Win32 Disk Imager 的 Read；Linux 用
  `sudo dd if=/dev/sdX of=catcam-kit.img bs=4M status=progress`（先用 `lsblk` 认准 `/dev/sdX`；`if` 是卡、`of` 是文件，别写反）。
- [ ] 记下镜像的校验值（PowerShell：`Get-FileHash catcam-kit.img`），文件名带上日期。
- [ ] 用 balenaEtcher 把镜像写到量产卡（它写完会自动校验）。
- [ ] 母卡贴上标签收好。

## 6. 每一套：个性化和验收

新板子第一次开机时，系统可能会更新板载的引导固件并自己重启一次，**开机后头几分钟不要断电**。
写卡软件校验通过，也不代表这张卡能启动（写完后 Windows 改动分区表的情况，我们在另一款板子的镜像上遇到过），
所以每张卡都要上板。

- [ ] 断电接好摄像头，接网线和套件里的电源，开机；在路由器里找到它的 IP
- [ ] 电脑以前用这个 IP 连过别的板子的话，先 `ssh-keygen -R <IP>`
- [ ] `ssh catcam@<IP>`（临时密码）
- [ ] `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`，指纹和上一套不一样
- [ ] `passwd` 改成这一套独有的密码，手写到说明卡上
- [ ] 同一个班级用多套时，按编号改名：`sudo bash ~/JetsonCatCam/deploy/set-hostname.sh catcam-01`，说明卡上也写上
- [ ] `systemctl is-active catcam` 是 `active`；日志里没有错误，也没有 `different models of devices` 这条引擎警告
- [ ] 网页有画面、对焦清楚；手机放猫图能出黄框
- [ ] 开着实时页跑 30 分钟没有自己重启；`sudo reboot` 后自动恢复
- [ ] 删掉验收时拍到的东西，关机（SSH 密钥和机器号是这一套自己的，保留）：

  ```bash
  sudo systemctl stop catcam
  cd ~/JetsonCatCam && rm -rf data && rm -f config.json.bak && cp deploy/config.kit.json config.json
  sudo find /var/log -type f -exec truncate -s 0 {} +
  unset HISTFILE; rm -f ~/.bash_history
  sudo shutdown -h now
  ```

## 7. 装箱前

- [ ] 说明卡已打印：两张实拍照片在，编号、主机名、密码和机器一致
- [ ] 抽一套看 `~/licenses/`：`NOTICE.txt`、`AGPL-3.0.txt`、`SHA256SUMS`、权重、两个 ONNX、Ultralytics 源码包，一共 7 个文件
- [ ] GitHub 上的版本和卡上一致，说明卡上的网址打得开
- [ ] 第一批发货前，找一个没参与制作的人只拿说明卡走一遍，直到看见画面

## 这份清单验证过什么

- 装系统、装依赖的步骤来自附录 E，在我们的板子上做过；引擎编译时间是实测的。
- 在电脑上检查过：出厂配置的各项代码都认得、用它能启动程序（模拟摄像头）；密钥生成服务的语法和 `ssh-keygen -A`；日志清理命令。
- 收集许可的脚本有单元测试，并用真实的导出文件和 PyPI 上的源码包完整生成过一次（Ultralytics 8.4.213，
  源码包里的代码和导出时装的逐个文件一致）。生成的文件夹还没拷到板子上用它编过引擎。
- 清理母卡、首次开机生成密钥、做镜像和复制、逐套验收，**还没有在真板子上完整走过一遍**。
  第一次只复制一张，插到另一块板子上按第 6 节验收通过，再批量复制。
