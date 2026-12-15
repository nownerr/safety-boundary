# -*- coding: utf-8 -*-
"""可复现包 v3.0 —— 运行期路径重定向（不改动任何原始脚本）。

原理：
    原始脚本按项目结构写路径，形如
        os.path.join(HERE, "..", "..", "04_结果分析", ...)
        open(r"D:\\LabData\\p6_records.json")
    在包内（<pkg>/code/synthetic/）".." 上两级是 <pkg>，不存在 04_结果分析。

本模块在脚本运行前建立符号链接（Windows 用目录联接/junction，Unix 用 symlink）：
    <pkg>/04_结果分析  ->  <pkg>/data
这样原有相对路径无需改动即可解析；绝对路径 D:\\LabData 另行通过
环境变量与实际文件重定向处理（见 ensure_layout）。

用法：在包根执行
    python -c "import compat_paths; compat_paths.ensure_layout()"
或直接
    python compat_paths.py
"""
import os
import sys
import shutil

PKG = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(PKG, "data")
LEGACY_DIR = os.path.join(PKG, "04_结果分析")


def _make_link(src, dst):
    """建立 dst -> src 的链接；Windows 优先 junction，失败则复制。"""
    if os.path.exists(dst) or os.path.islink(dst):
        return "exists"
    try:
        if os.name == "nt":
            # junction 不需要管理员权限
            import subprocess
            r = subprocess.run(["cmd", "/c", "mklink", "/J", dst, src],
                               capture_output=True, text=True)
            if r.returncode == 0:
                return "junction"
        else:
            os.symlink(src, dst, target_is_directory=True)
            return "symlink"
    except Exception:
        pass
    # 兜底：复制（体积小，data 仅数 MB）
    try:
        shutil.copytree(src, dst)
        return "copied"
    except Exception as e:
        return "failed:%s" % e


def ensure_layout():
    """在包内建立脚本所需的兼容布局。

    本包只分发代码：data/ 不随包分发。两种情形：
    - 若 data/ 存在（完整复现包），建立指向链接，脚本按原路径读写；
    - 若 data/ 不存在（纯代码包），按项目目录结构创建空目录，
      由用户按 images/GET_IMAGES.md 或各管线脚本头部的说明自行获取公共数据
      并生成派生数据，脚本随后即可按原路径运行。
    """
    if os.path.isdir(DATA):
        r1 = _make_link(DATA, LEGACY_DIR)
        CODE = os.path.join(PKG, "code")
        LEGACY_CODE = os.path.join(PKG, "03_实验代码")
        r2 = _make_link(CODE, LEGACY_CODE)
        print("[compat] 04_结果分析 -> data : %s" % r1)
        print("[compat] 03_实验代码 -> code : %s" % r2)
        return True
    # 纯代码包：创建项目结构的空目录骨架
    created = []
    for d in (os.path.join(PKG, "04_结果分析", "synthetic"),
              os.path.join(PKG, "03_实验代码", "server_pipes")):
        if not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)
            created.append(os.path.relpath(d, PKG))
    print("[compat] code-only layout: created %s" % created)
    return True


def patch_labdata():
    """把 r'D:\\LabData\\X.json' 形式解析到包内 data/。

    通过注册一个 import hook 太复杂；改为提供 shim 函数并在需要时由
    runner 注入。此处仅做存在性检查与提示。
    """
    missing = []
    for name in ("p6_records.json", "r2c_summary.json", "r7_summary.json",
                 "p4_g0_summary.json", "p4_g1_summary.json"):
        if not _find(name):
            missing.append(name)
    if missing:
        print("[compat] WARNING: 以下输入文件不在 data/ 中：%s" % missing)
    return missing


def _find(name):
    for dirpath, _d, files in os.walk(DATA):
        if name in files:
            return os.path.join(dirpath, name)
    return None


def labdata_shim():
    """为硬编码 D:\\LabData 的脚本提供兼容：在 D:\\ 上建同名目录联接。

    仅在用户显式同意时调用（会写 D 盘根目录）。默认不执行。
    """
    if os.name != "nt":
        return "not-windows"
    target = "D:\\LabData"
    if os.path.isdir(target):
        return "exists"
    return _make_link(DATA, target)


NUTSTORE_ROOT = ("D:\\Nutstore\\8. 研究内容\\人工智能安全性分析\\安全边界确定")


def nutstore_shim():
    """为硬编码 D:\\Nutstore\\...\\安全边界确定\\<子目录> 的脚本提供兼容。

    原理：在 D 盘该位置建立指向包根的目录联接，使
        D:\\Nutstore\\...\\安全边界确定\\04_结果分析\\X.json
        D:\\Nutstore\\...\\安全边界确定\\03_实验代码\\synthetic\\...
    全部解析到包内 data/ 与 code/。联接依赖 ensure_layout() 已建立的
    包内 04_结果分析 与 03_实验代码 兼容名。
    在 Unix 上无法建 D:\\ 联接，请改用
        grep -rl 'D:\\\\Nutstore' code/ | xargs sed -i 's|D:\\\\Nutstore\\\\[^"]*安全边界确定|.|g'
    或手动替换脚本中的绝对路径前缀。
    """
    if os.name != "nt":
        return "not-windows"
    if os.path.isdir(NUTSTORE_ROOT):
        return "exists"
    return _make_link(PKG, NUTSTORE_ROOT)


if __name__ == "__main__":
    ok = ensure_layout()
    patch_labdata()
    print("[compat] nutstore shim : %s" % nutstore_shim())
    print("[compat] done, ok=%s" % ok)