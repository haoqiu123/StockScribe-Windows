"""Windows desktop entry point; GPU libraries stay inside the private venv."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8000/"


class GPUSetupError(RuntimeError):
    pass


def configure_profile(root: Path, environ=None) -> None:
    """A VPS .env must never force the desktop back onto its CPU/cloud policy."""
    environ = os.environ if environ is None else environ
    environ.update({
        "APP_ENV": "local",
        "HOST": "127.0.0.1", "PORT": "8000",
        "ACCESS_USERNAME": "owner", "ACCESS_PASSWORD": "",
        "DATA_DIR": str(root / "data"),
        "CUSTOM_GLOSSARY_FILE": str(root / "data" / "custom_glossary.json"),
        "GLOSSARY_FILE": str(root / "config" / "finance_glossary.json"),
        "HF_HOME": str(root / "model-cache"),
        "WHISPER_MODEL": "large-v3",
        "WHISPER_ENGINE": "faster-whisper",
        "WHISPER_DEVICE": "cuda",
        "WHISPER_COMPUTE_TYPE": "float16",
        "WHISPER_BEAM_SIZE": "5",
        "WHISPER_MULTILINGUAL": "false",
        "WHISPER_BATCH_SIZE": "14",
        "WHISPER_WORD_TIMESTAMPS": "true",
        "WHISPER_PRELOAD": "true",
        "WHISPER_KEEP_MODEL_LOADED": "true",
        "WHISPER_PARALLEL_CHUNKS": "1",
        "AUDIO_CHUNK_SECONDS": "0",
        "AUDIO_CHUNK_OVERLAP_SECONDS": "8",
        "MAX_UPLOAD_MB": "2048",
        "MAX_CONCURRENT_TASKS": "2",
        "MAX_QUEUED_TASKS": "8",
    })
    # A cloud login browser's Linux path is not a Windows browser session.
    environ.pop("YOUTUBE_BROWSER_PROFILE", None)


def load_nvidia_libraries(prefix: Path):
    root = prefix / "Lib" / "site-packages" / "nvidia"
    dlls = {name: next(iter(sorted(root.rglob(name))), None) for name in (
        "cublasLt64_12.dll", "cublas64_12.dll", "cudnn64_9.dll",
    )}
    if any(path is None for path in dlls.values()):
        raise GPUSetupError("缺少 CUDA 12 / cuDNN 9 运行库，请重新运行 1-Install-GPU.bat。")
    # New NVIDIA wheels can use nested bin directories. Register all of them
    # before loading any DLL, and retain handles for the entire server lifetime.
    directories = sorted({path.parent for path in root.rglob("*.dll")})
    os.environ["PATH"] = os.pathsep.join(map(str, directories)) + os.pathsep + os.environ.get("PATH", "")
    handles = [os.add_dll_directory(str(directory)) for directory in directories]
    try:
        handles.extend(ctypes.WinDLL(str(path)) for path in dlls.values())
    except OSError as exc:
        raise GPUSetupError(
            "无法加载 NVIDIA 运行库。请更新 NVIDIA 驱动，并安装 Microsoft Visual C++ x64 运行库：\n"
            "https://aka.ms/vs/17/release/vc_redist.x64.exe\n"
            f"原始错误：{exc}"
        ) from exc
    return handles


def check_gpu() -> None:
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() < 1:
            raise GPUSetupError("未检测到可用的 NVIDIA CUDA 显卡，请更新 NVIDIA 驱动后重试。")
        supported = ctranslate2.get_supported_compute_types("cuda")
        if "float16" not in supported:
            raise GPUSetupError("当前 CUDA 环境不支持 FP16，请检查显卡驱动和安装环境。")
    except GPUSetupError:
        raise
    except Exception as exc:
        raise GPUSetupError(f"GPU 环境检查失败，请重新运行安装脚本。原始错误：{exc}") from exc
    print("GPU 检测通过：CUDA / FP16；默认完整 large-v3，支持同时处理两个视频。", flush=True)
    executable = shutil.which("nvidia-smi")
    if executable:
        try:
            result = subprocess.run(
                [executable, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=15, check=False,
            )
            if result.returncode == 0:
                print(result.stdout.strip(), flush=True)
        except (OSError, subprocess.TimeoutExpired):
            pass


def node_available() -> bool:
    executable = shutil.which("node")
    if not executable:
        return False
    try:
        result = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=10, check=False)
        return result.returncode == 0 and int(result.stdout.strip().lstrip("v").split(".")[0]) >= 22
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False


def configure_node(root: Path) -> None:
    """Use the project's portable runtime, also when launched outside Codex."""
    directory = root / ".runtime" / "node"
    if (directory / "node.exe").is_file():
        os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")


def open_when_ready(stop: threading.Event) -> None:
    # Open only after our single-process HTTP service responds. No delay is
    # imposed on model loading; the page shows its independent preload state.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(60):
        if stop.wait(.5):
            return
        try:
            with opener.open(URL + "api/health", timeout=1) as response:
                if response.status == 200:
                    webbrowser.open(URL)
                    return
        except (OSError, urllib.error.URLError):
            pass


def existing_service() -> bool:
    # On Windows a connection to an unused loopback port can take seconds
    # to refuse. A bind succeeds immediately on the usual cold-start path.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            probe.bind(("127.0.0.1", 8000))
            return False
        except OSError:
            pass
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(URL + "api/health", timeout=2) as response:
            health = json.load(response)
        if isinstance(health, dict) and health.get("service") == "StockScribe CN" and health.get("status") == "ok":
            return True
    except (OSError, ValueError, urllib.error.URLError):
        pass
    raise GPUSetupError(f"8000 端口已被占用，请检查正在运行的应用。StockScribe 地址为 {URL}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="StockScribe Windows GPU launcher")
    parser.add_argument("--check", action="store_true", help="check CUDA libraries and GPU without starting the site")
    parser.add_argument("--no-browser", action="store_true", help="start without opening a browser")
    args = parser.parse_args(argv)
    if sys.platform != "win32" or struct.calcsize("P") != 8:
        raise GPUSetupError("这个启动器需要 Windows x64，请使用带 NVIDIA 显卡的 64 位 Windows 电脑。")
    if not args.check and existing_service():
        print(f"StockScribe is already running: {URL}", flush=True)
        if not args.no_browser:
            webbrowser.open(URL)
        return 0
    handles = load_nvidia_libraries(Path(sys.prefix))
    check_gpu()
    configure_node(ROOT)
    if not node_available():
        print("提示：YouTube 链接下载需要 Node.js 22 或更高版本。安装：https://nodejs.org/en/download\n"
              "本地文件上传识别不依赖 Node.js。", flush=True)
    if args.check:
        return 0
    if not (ROOT / "frontend" / "dist" / "index.html").is_file():
        raise GPUSetupError("缺少网页文件，请使用完整解压后的 Windows GPU 包。")
    if (ROOT / ".env").exists():
        raise GPUSetupError("本地包目录存在旧 .env。请使用新解压的文件夹，避免继承 VPS 配置；原数据先保留。")
    configure_profile(ROOT)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "backend"))
    print(f"网页：{URL}\n首次启动会下载 large-v3 模型，请保持联网。后续直接使用本地缓存。\n"
          "日常上传、编辑和导出方式与原网站相同；关闭此窗口会停止本地服务。", flush=True)
    import uvicorn

    stop = threading.Event()
    browser = threading.Thread(target=open_when_ready, args=(stop,), daemon=True)
    if not args.no_browser:
        browser.start()
    try:
        uvicorn.run("app.main:app", host="127.0.0.1", port=8000, workers=1)
    finally:
        stop.set()
        if browser.is_alive():
            browser.join(timeout=2)
        # Keep add_dll_directory / WinDLL references live through server exit.
        del handles
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GPUSetupError as error:
        print(f"\n{error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error
