#!/usr/bin/env python3
"""Gather what a kit card with the YOLOv8n engines on it has to carry (docs/kit/master-card.md).

The detector engines are made from Ultralytics' YOLOv8n, which is under AGPL-3.0, so the card
carries the licence text and the corresponding source next to them: the weights, the ONNX files
the engines are built from, and the source archive of the Ultralytics version that exported them.
Run on the PC where tools/export_yolo.sh made the ONNX files, with its virtualenv:

    ~/yolo-export/.venv/bin/python tools/collect_licenses.py        # -> ~/yolo-export/licenses/

It downloads nothing. The source archive is the .tar.gz of that version from PyPI, saved as
~/yolo-export/source/ultralytics-<version>.tar.gz; without it the tool says where to get it.
This is not legal advice.
"""
import argparse
import hashlib
import io
import os
import re
import shutil
import sys
import tarfile

NOTICE = u"""JetsonCatCam 套件 · 软件许可与源码说明

这张 SD 卡上有用 Ultralytics YOLOv8n 模型生成的猫检测引擎（~/JetsonCatCam/models/yolov8n_*.fp16.engine）。
Ultralytics YOLOv8（代码和预训练模型）采用 GNU Affero General Public License 第 3 版（AGPL-3.0）。
因此卡上的 JetsonCatCam 程序和检测模型作为一个整体按 AGPL-3.0 提供；JetsonCatCam 自己的代码另外也按
MIT 许可提供（~/JetsonCatCam/LICENSE）。你可以按 AGPL-3.0 的条件使用、修改和再分发。不提供任何担保。
系统软件（NVIDIA JetPack 等）按它们各自的许可提供，不在上面这段范围内。

The cat detection engines on this card are made from Ultralytics YOLOv8n (AGPL-3.0). JetsonCatCam
and the model are provided together as a whole under AGPL-3.0; JetsonCatCam's own code is also
available under the MIT License. The corresponding source is in this folder and in ~/JetsonCatCam.
There is no warranty. System software on the card keeps its own licences.

对应的源码和中间文件

  本目录（~/licenses/）
    AGPL-3.0.txt                    许可证全文
    yolov8n.pt                      预训练权重
{onnx_lines}
    ultralytics-{version}.tar.gz{pad}导出所用版本的 Ultralytics 源码包
    SHA256SUMS                      以上文件的校验值

  ~/JetsonCatCam/（程序源码，网上：https://github.com/kaienzhou/JetsonCatCam）
    tools/export_yolo.sh            权重 -> ONNX（在电脑上运行）
    tools/build_engine.sh           ONNX -> TensorRT 引擎（在板子上运行）
    deploy/config.kit.json          出厂配置

重新生成引擎

  1. 电脑上先装同一版本的 Ultralytics：
       python3 -m venv ~/yolo-export/.venv && ~/yolo-export/.venv/bin/pip install ultralytics=={version}
  2. 把 yolov8n.pt 拷到电脑，在项目目录里运行：
       WEIGHTS=<放它的位置>/yolov8n.pt SIZES="{sizes}" bash tools/export_yolo.sh
  3. 把 ONNX 拷到板子的 ~/JetsonCatCam/models/，停掉服务后逐个运行：
{build_lines}

导出环境：{tools}
上游：https://github.com/ultralytics/ultralytics

本说明不是法律意见。
"""

OURS = "ultralytics-%s.tar.gz"


class Problem(Exception):
    pass


def sdist_version(path):
    """The __version__ inside an Ultralytics source archive. Problem if it is not one."""
    try:
        with tarfile.open(path) as tar:
            names = tar.getnames()
            init = [n for n in names if n.count("/") == 2 and n.endswith("/ultralytics/__init__.py")]
            project = [n for n in names if n.count("/") == 1 and n.endswith("/pyproject.toml")]
            if not init or not project:
                raise Problem("%s is not an Ultralytics source archive (a .whl or a bare package "
                              "will not do: it needs pyproject.toml)" % path)
            text = tar.extractfile(init[0]).read().decode("utf-8")
    except (tarfile.TarError, EnvironmentError) as exc:
        raise Problem("cannot read %s: %s" % (path, exc))
    found = re.search(r"""^__version__\s*=\s*["']([^"']+)["']""", text, re.M)
    return found.group(1) if found else None


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def collect(work, out, sizes, version, sdist, license_file, onnx_version, tools=""):
    """Fill the new folder `out`. Returns the names of the files in it.

    onnx_version(path) tells which Ultralytics version made an ONNX file: it has to be the
    version whose source goes on the card. Nothing is written when something does not fit, and an
    existing, non-empty `out` is never touched.
    """
    onnx = ["yolov8n_%s.onnx" % size for size in sizes]
    missing = [n for n in ["yolov8n.pt"] + onnx if not os.path.isfile(os.path.join(work, n))]
    if missing:
        raise Problem("missing in %s: %s (make them with tools/export_yolo.sh)" % (work, ", ".join(missing)))
    for name in onnx:
        made_by = onnx_version(os.path.join(work, name))
        if made_by != version:
            raise Problem("%s was exported by Ultralytics %s but %s is installed: export it again, so "
                          "that the source on the card is the source that made it" % (name, made_by, version))
    if not os.path.isfile(sdist):
        raise Problem("no source archive %s\ndownload ultralytics-%s.tar.gz (the source, not the .whl) from\n"
                      "  https://pypi.org/project/ultralytics/%s/#files\nand save it under that name"
                      % (sdist, version, version))
    if sdist_version(sdist) != version:
        raise Problem("%s is not the source of version %s" % (sdist, version))
    if not license_file or not os.path.isfile(license_file):
        raise Problem("the licence file of the installed Ultralytics was not found")
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        raise Problem("%s already exists: delete it (or name another with --out) and run again" % out)

    if not os.path.isdir(out):
        os.makedirs(out)
    for name in ["yolov8n.pt"] + onnx:
        shutil.copyfile(os.path.join(work, name), os.path.join(out, name))
    shutil.copyfile(sdist, os.path.join(out, OURS % version))
    shutil.copyfile(license_file, os.path.join(out, "AGPL-3.0.txt"))
    text = NOTICE.format(
        version=version, sizes=" ".join(sizes), tools=tools or u"（未记录）",
        pad=" " * max(2, 32 - len(OURS % version)),
        onnx_lines="\n".join(u"    %-32s由权重导出（Ultralytics %s）" % (n, version) for n in onnx),
        build_lines="\n".join(u"       bash tools/build_engine.sh %s" % size for size in sizes))
    with io.open(os.path.join(out, "NOTICE.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    names = sorted(os.listdir(out))
    with io.open(os.path.join(out, "SHA256SUMS"), "w", encoding="ascii", newline="\n") as f:
        for name in names:
            f.write(u"%s  %s\n" % (sha256(os.path.join(out, name)), name))
    return names + ["SHA256SUMS"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", default=os.path.expanduser("~/yolo-export"), help="where export_yolo.sh works")
    ap.add_argument("--out", help="new folder to fill (default: WORK/licenses)")
    ap.add_argument("--sizes", default="384x512 768x1024", help="the engines on the card")
    ap.add_argument("--sdist", help="Ultralytics source archive (default: WORK/source/ultralytics-<version>.tar.gz)")
    args = ap.parse_args(argv)
    try:
        import importlib.metadata as metadata
        import onnx
        dist = metadata.distribution("ultralytics")
    except Exception as exc:
        sys.exit("run this with the virtualenv of tools/export_yolo.sh "
                 "(~/yolo-export/.venv/bin/python tools/collect_licenses.py): %s" % exc)

    version = dist.version
    license_file = next((str(dist.locate_file(f)) for f in dist.files or []
                         if f.name == "LICENSE" and ".dist-info" in str(f)), None)
    used = []
    for package in ("torch", "onnx", "onnxslim"):
        try:
            used.append("%s %s" % (package, metadata.version(package)))
        except metadata.PackageNotFoundError:
            pass

    def onnx_version(path):
        model = onnx.load(path, load_external_data=False)
        return {p.key: p.value for p in model.metadata_props}.get("version")

    out = args.out or os.path.join(args.work, "licenses")
    try:
        names = collect(args.work, out, args.sizes.split(), version,
                        args.sdist or os.path.join(args.work, "source", OURS % version),
                        license_file, onnx_version, ", ".join(used))
    except Problem as exc:
        sys.exit(str(exc))
    print("%s:" % out)
    for name in names:
        print("  " + name)
    print("copy the folder to the board:  scp -r %s catcam@<board>:" % out)


if __name__ == "__main__":
    main()
