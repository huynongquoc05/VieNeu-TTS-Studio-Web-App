"""
VieNeu-TTS Studio — Single-File Web UI (FastAPI + Tailwind SPA + Cloudflare Tunnel)
===================================================================================
Hỗ trợ 2 cách chạy linh hoạt:
1. Chạy từ CLI (Kaggle Notebook / Terminal / Local PC):
   !pip install -q vieneu fastapi uvicorn
   !python vieneu_studio.py --tunnel               # Tự động mở Cloudflare Quick Tunnel (GPU mặc định)
   !python vieneu_studio.py --backend onnx --no-tunnel  # Chạy offline trên CPU máy cá nhân

2. Gọi trực tiếp trong Cell Kaggle (tái sử dụng biến `tts` đã load sẵn để không tốn thời gian nạp lại model):
   import vieneu_studio
   vieneu_studio.launch(tts=tts, tunnel=True)
"""

from __future__ import annotations

import argparse
import atexit
import base64
import inspect
import io
import json
import os
import platform
import re
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.request
from urllib.parse import urlparse
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, Field

# ==============================================================================
# TUNNEL CÔNG KHAI (CLOUDFLARE HTTP2 / PINGGY / LOCALHOST.RUN / NGROK)
# ==============================================================================
_ACTIVE_TUNNEL_PROCS: List[subprocess.Popen] = []


def _cleanup_tunnels() -> None:
    """Dọn dẹp toàn bộ tiến trình tunnel đang chạy khi thoát hoặc khởi chạy lại."""
    while _ACTIVE_TUNNEL_PROCS:
        proc = _ACTIVE_TUNNEL_PROCS.pop()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except Exception:
                proc.kill()


atexit.register(_cleanup_tunnels)


def _wait_dns_ready(url: str, timeout: float = 15.0) -> bool:
    """Chờ bản ghi DNS của tunnel được tạo thực sự để tránh trình duyệt dính cache NXDOMAIN."""
    host = urlparse(url).hostname
    if not host:
        return False
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            socket.getaddrinfo(host, 443)
            return True
        except socket.gaierror:
            time.sleep(0.8)
    return False


def ensure_cloudflared() -> str:
    """Tìm binary cloudflared có sẵn hoặc tự tải bản chính thức vào /tmp."""
    existing = shutil.which("cloudflared")
    if existing:
        return existing

    local_bin = Path("/tmp/cloudflared")
    if local_bin.is_file():
        return str(local_bin)

    system = platform.system().lower()
    machine = platform.machine().lower()
    if system != "linux":
        raise RuntimeError(
            "Tự động tải cloudflared hỗ trợ Linux (Kaggle/Colab). "
            "Trên Windows/macOS vui lòng cài đặt cloudflared thủ công hoặc chạy với cờ --no-tunnel."
        )

    arch = "arm64" if ("arm" in machine or "aarch64" in machine) else "amd64"
    url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{arch}"
    print(f"⏳ Đang tải cloudflared ({arch}) để mở Cloudflare Tunnel...")
    urllib.request.urlretrieve(url, str(local_bin))
    local_bin.chmod(local_bin.stat().st_mode | stat.S_IEXEC)
    return str(local_bin)


def start_cloudflare_tunnel(port: int, timeout: float = 35.0) -> Optional[str]:
    """Khởi chạy Cloudflare Quick Tunnel qua HTTP/2 (ổn định hơn QUIC trên Kaggle) và chờ DNS sẵn sàng."""
    try:
        bin_path = ensure_cloudflared()
    except Exception as exc:
        print(f"⚠️ Không thể khởi động Cloudflare Tunnel: {exc}")
        return None

    proc = subprocess.Popen(
        [
            bin_path,
            "tunnel",
            "--url",
            f"http://127.0.0.1:{port}",
            "--protocol",
            "http2",
            "--no-autoupdate",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    _ACTIVE_TUNNEL_PROCS.append(proc)

    state_box: Dict[str, Any] = {"url": None, "registered": False, "logs": []}
    url_event = threading.Event()
    reg_event = threading.Event()
    pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")

    def _read_logs() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = line.strip()
            if clean:
                state_box["logs"].append(clean)
                if len(state_box["logs"]) > 25:
                    state_box["logs"].pop(0)
            match = pattern.search(clean)
            if match and not state_box["url"]:
                state_box["url"] = match.group(0)
                url_event.set()
            if "Registered tunnel connection" in clean:
                state_box["registered"] = True
                reg_event.set()

    threading.Thread(target=_read_logs, daemon=True).start()

    if not url_event.wait(timeout=timeout):
        print("⚠️ Quá thời gian chờ link Cloudflare. Log gần nhất:")
        for lg in state_box["logs"][-6:]:
            print("  ", lg)
        return None

    # Chờ thêm tối đa 12s để tunnel đăng ký xong kết nối & DNS sẵn sàng
    print("⏳ Đã nhận tên miền Cloudflare, đang chờ hoàn tất đăng ký kết nối & DNS...")
    reg_event.wait(timeout=12.0)
    _wait_dns_ready(state_box["url"], timeout=12.0)
    time.sleep(1.5)
    return state_box["url"]


def start_ssh_tunnel(provider: str, port: int, timeout: float = 25.0) -> Optional[str]:
    """
    Mở tunnel dự phòng bằng SSH (không cần tài khoản, tránh lỗi nhà mạng chặn trycloudflare.com).
    - pinggy       : chạy qua cổng 443 -> https://*.a.free.pinggy.link
    - localhost.run: chạy qua SSH      -> https://*.lhr.life
    """
    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        print("⚠️ Hệ thống chưa có lệnh `ssh` để mở tunnel dự phòng.")
        return None

    if provider == "pinggy":
        cmd = [
            ssh_bin, "-T", "-p", "443",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ServerAliveInterval=30",
            f"-R0:127.0.0.1:{port}",
            "a.pinggy.io",
        ]
        pattern = re.compile(r"https://[a-zA-Z0-9.-]+\.pinggy\.link")
    else:
        cmd = [
            ssh_bin, "-T",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ServerAliveInterval=30",
            "-R", f"80:127.0.0.1:{port}",
            "nokey@localhost.run",
        ]
        pattern = re.compile(r"https://[a-zA-Z0-9-]+\.lhr\.life")

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    _ACTIVE_TUNNEL_PROCS.append(proc)

    url_holder: Dict[str, Any] = {"url": None, "logs": []}
    found_event = threading.Event()

    def _read_logs() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = line.strip()
            if clean:
                url_holder["logs"].append(clean)
            match = pattern.search(clean)
            if match and not url_holder["url"]:
                url_holder["url"] = match.group(0)
                found_event.set()

    threading.Thread(target=_read_logs, daemon=True).start()
    if not found_event.wait(timeout=timeout):
        print(f"⚠️ Không lấy được URL từ {provider}. Log gần nhất:")
        for lg in url_holder["logs"][-6:]:
            print("  ", lg)
        return None
    return url_holder["url"]


def start_ngrok_tunnel(port: int, token: Optional[str] = None) -> Optional[str]:
    """Mở tunnel qua pyngrok (rất ổn định tại Việt Nam nếu bạn có sẵn authtoken miễn phí)."""
    try:
        from pyngrok import ngrok
    except ImportError:
        print("⚠️ Chưa cài pyngrok. Chạy `!pip install -q pyngrok` rồi thử lại.")
        return None

    auth = token or os.environ.get("NGROK_AUTHTOKEN")
    if auth:
        ngrok.set_auth_token(auth)
    tunnel = ngrok.connect(port, "http")
    return tunnel.public_url


def start_tunnel(
    provider: str,
    port: int,
    ngrok_token: Optional[str] = None,
) -> Optional[str]:
    """Điều phối khởi chạy tunnel theo nhà cung cấp đã chọn."""
    _cleanup_tunnels()
    p = (provider or "cloudflare").lower().strip()
    if p == "cloudflare":
        return start_cloudflare_tunnel(port)
    if p in ("pinggy", "localhost.run"):
        return start_ssh_tunnel(p, port)
    if p == "ngrok":
        return start_ngrok_tunnel(port, token=ngrok_token)
    print(f"⚠️ Nhà cung cấp tunnel không hợp lệ: {provider}")
    return None


# ==============================================================================
# CẤU HÌNH MẶC ĐỊNH & TIỆN ÍCH XỬ LÝ VĂN BẢN
# ==============================================================================
SAMPLE_RATE = 48000
DEFAULT_OUTPUT_DIR = (
    Path("/kaggle/working/vieneu_studio_outputs")
    if Path("/kaggle/working").exists()
    else Path("./vieneu_studio_outputs")
)

SAMPLE_SEGMENTS: List[Dict[str, Any]] = [
    {
        "name": "01_hook",
        "voice": "",
        "temp": 0.8,
        "pause": 0.8,
        "text": (
            "Khi nhắc đến những nhân vật sở hữu nội lực khủng khiếp nhất trong Thiên Long Bát Bộ... "
            "phần lớn độc giả sẽ nghĩ ngay đến Hư Trúc. Thế nhưng... có một nhân vật khác, "
            "mà nếu chỉ xét riêng về nội lực, liệu người đó có thực sự vượt qua cả Hư Trúc hay không? "
            "Không ai khác... đó chính là Đoàn Dự!"
        ),
    },
    {
        "name": "02_cao_trao",
        "voice": "",
        "temp": 0.85,
        "pause": 0.9,
        "text": (
            "Chính Tiêu Phong đã phải ngầm thừa nhận... nội lực của Đoàn Dự vượt qua cả mình! "
            "Nếu chỉ chạy mười mấy dặm, ông vẫn có thể thắng. Nhưng nếu kéo dài đến sáu mươi dặm... "
            "người thua, chắc chắn sẽ là Tiêu Phong!"
        ),
    },
    {
        "name": "03_outro",
        "voice": "",
        "temp": 0.8,
        "pause": 0.3,
        "text": (
            "Còn bạn, bạn nghĩ sao về màn so kè này? Hãy để lại quan điểm của bạn ở phần bình luận "
            "bên dưới để chúng ta cùng bàn luận nhé!"
        ),
    },
]


def clean_markdown_text(text: str) -> str:
    """Loại bỏ ký tự định dạng Markdown cơ bản để TTS không đọc vấp."""
    if not text:
        return ""
    cleaned = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", text)
    cleaned = re.sub(r"(?m)^\s*[-*+]\s+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*>\s?", "", cleaned)
    cleaned = re.sub(r"(\*\*|__|\*|`|~~)", "", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned.strip()


def slugify(name: str, fallback: str = "item") -> str:
    """Chuyển tên dự án / tên đoạn thành chuỗi tên file an toàn."""
    safe = re.sub(r"[^\w\-]+", "_", (name or "").strip(), flags=re.UNICODE).strip("_")
    return safe[:60] or fallback


def detect_region(label: str) -> str:
    """Phân loại vùng miền hiển thị trong danh sách chọn giọng."""
    low = label.lower()
    if "bắc" in low:
        return "Bắc"
    if "trung" in low:
        return "Trung"
    if "nam" in low:
        return "Nam"
    return "Khác"


SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".webm"}


def convert_audio_to_wav_if_needed(src_path: Path, dst_wav: Path) -> Path:
    """Chuyển đổi các định dạng không phải WAV (mp3/m4a/ogg...) sang WAV 48kHz mono nếu có ffmpeg."""
    if src_path.suffix.lower() == ".wav":
        return src_path
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return src_path
    try:
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(src_path),
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                str(dst_wav),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        if dst_wav.is_file() and dst_wav.stat().st_size > 0:
            src_path.unlink(missing_ok=True)
            return dst_wav
    except Exception:
        pass
    return src_path


# ==============================================================================
# ENGINE SUY LUẬN VIENEU-TTS (THREAD-SAFE)
# ==============================================================================
class VieNeuEngine:
    """Bọc SDK Vieneu để tái sử dụng model, bảo vệ luồng GPU, hỗ trợ nạp giọng mẫu nóng (live)."""

    def __init__(
        self,
        tts_instance: Any = None,
        backend: Optional[str] = None,
        custom_voices_dir: Optional[Path] = None,
    ) -> None:
        self._lock = threading.Lock()
        self.backend = backend or "auto"
        self.custom_voices_dir = (
            Path(custom_voices_dir).resolve()
            if custom_voices_dir
            else (DEFAULT_OUTPUT_DIR / "custom_voices").resolve()
        )
        self.custom_voices_dir.mkdir(parents=True, exist_ok=True)
        self.custom_voices: Dict[str, Dict[str, Any]] = {}

        if tts_instance is not None:
            self.tts = tts_instance
        else:
            from vieneu import Vieneu

            kwargs: Dict[str, Any] = {}
            if backend in ("pytorch", "onnx"):
                kwargs["backend"] = backend
            print(f"⏳ Đang nạp mô hình VieNeu-TTS (backend={self.backend})...")
            self.tts = Vieneu(**kwargs)

        self.sample_rate: int = int(getattr(self.tts, "sample_rate", SAMPLE_RATE) or SAMPLE_RATE)
        self._infer_params = set(inspect.signature(self.tts.infer).parameters.keys())
        self._add_voice_params: Optional[set] = (
            set(inspect.signature(self.tts.add_voice).parameters.keys())
            if hasattr(self.tts, "add_voice")
            else None
        )
        self.device_label = self._detect_device()
        self._preset_voices_list = self._load_preset_voices()
        self._load_existing_custom_voices()
        self.voices = self.get_all_voices()
        self.default_voice = self._pick_default_voice()

    def _detect_device(self) -> str:
        if self.backend == "onnx":
            return "CPU (ONNX)"
        try:
            import torch

            if torch.cuda.is_available():
                return f"GPU ({torch.cuda.get_device_name(0)})"
        except Exception:
            pass
        return "CPU"

    def _load_preset_voices(self) -> List[Dict[str, Any]]:
        """Lấy danh sách giọng preset gốc và tách đúng cặp (label, voice_id)."""
        voices: List[Dict[str, Any]] = []
        raw_list = []
        try:
            raw_list = self.tts.list_preset_voices() or []
        except Exception:
            raw_list = []

        preset_keys = set(getattr(self.tts, "_preset_voices", {}).keys())

        for item in raw_list:
            vid = ""
            label = ""
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                a, b = str(item[0]), str(item[1])
                if preset_keys:
                    if b in preset_keys:
                        label, vid = a, b
                    elif a in preset_keys:
                        vid, label = a, b
                    else:
                        label, vid = a, b
                else:
                    # Mặc định SDK VieNeu v3 trả về (label_dài, voice_id)
                    label, vid = (a, b) if len(a) >= len(b) else (b, a)
            elif isinstance(item, dict):
                vid = str(item.get("id") or item.get("name") or "")
                label = str(item.get("label") or item.get("description") or vid)
            else:
                vid = str(item)
                label = vid

            if vid:
                voices.append(
                    {
                        "id": vid,
                        "label": label,
                        "region": detect_region(label),
                        "is_custom": False,
                    }
                )

        if not voices and preset_keys:
            for vid in sorted(preset_keys):
                voices.append({"id": vid, "label": vid, "region": "Khác", "is_custom": False})

        return voices

    def _manifest_path(self) -> Path:
        return self.custom_voices_dir / "manifest.json"

    def _save_manifest(self) -> None:
        """Lưu danh sách giọng tự nạp ra manifest.json để dễ xuất/khôi phục."""
        serializable = [
            {
                "id": v["id"],
                "label": v["label"],
                "filename": v["filename"],
                "denoise": v["denoise"],
            }
            for v in self.custom_voices.values()
        ]
        self._manifest_path().write_text(
            json.dumps({"voices": serializable}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _register_voice_in_sdk(self, voice_id: str, audio_path: Path, denoise: bool) -> bool:
        """Đăng ký giọng trực tiếp vào SDK qua tts.add_voice() (không cần restart)."""
        if self._add_voice_params is None:
            return False
        kwargs: Dict[str, Any] = {}
        if "denoise" in self._add_voice_params:
            kwargs["denoise"] = bool(denoise)
        try:
            with self._lock:
                self.tts.add_voice(voice_id, str(audio_path), **kwargs)
                if hasattr(self.tts, "save_voices"):
                    try:
                        self.tts.save_voices()
                    except Exception:
                        pass
            return True
        except Exception as exc:
            print(f"⚠️ tts.add_voice('{voice_id}') thất bại, chuyển sang fallback ref_audio: {exc}")
            return False

    def _load_existing_custom_voices(self) -> None:
        """Tự động nạp lại các giọng mẫu đã lưu trong custom_voices_dir (hoặc --voices-dir)."""
        manifest = self._manifest_path()
        loaded_files = set()

        if manifest.is_file():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                for item in data.get("voices", []):
                    fname = str(item.get("filename") or "")
                    fpath = self.custom_voices_dir / fname
                    vid = str(item.get("id") or "").strip()
                    if not vid or not fpath.is_file():
                        continue
                    denoise = bool(item.get("denoise", False))
                    registered = self._register_voice_in_sdk(vid, fpath, denoise=denoise)
                    self.custom_voices[vid] = {
                        "id": vid,
                        "label": str(item.get("label") or f"{vid} (Custom)"),
                        "region": "Custom",
                        "is_custom": True,
                        "denoise": denoise,
                        "filename": fpath.name,
                        "path": str(fpath),
                        "registered_native": registered,
                        "ref_audio_url": f"/api/custom-voices/audio/{fpath.name}",
                    }
                    loaded_files.add(fpath.name)
            except Exception as exc:
                print(f"⚠️ Không thể đọc manifest giọng tự nạp: {exc}")

        # Tự quét thêm file âm thanh rời nếu người dùng trỏ --voices-dir vào Kaggle Dataset
        for fpath in sorted(self.custom_voices_dir.iterdir()):
            if (
                fpath.is_file()
                and fpath.suffix.lower() in SUPPORTED_AUDIO_EXTS
                and fpath.name not in loaded_files
            ):
                vid = fpath.stem
                if vid in self.custom_voices:
                    continue
                registered = self._register_voice_in_sdk(vid, fpath, denoise=False)
                self.custom_voices[vid] = {
                    "id": vid,
                    "label": f"{vid} (Custom)",
                    "region": "Custom",
                    "is_custom": True,
                    "denoise": False,
                    "filename": fpath.name,
                    "path": str(fpath),
                    "registered_native": registered,
                    "ref_audio_url": f"/api/custom-voices/audio/{fpath.name}",
                }

    def get_all_voices(self) -> List[Dict[str, Any]]:
        """Gộp danh sách giọng tự nạp (lên đầu) và giọng preset, loại bỏ trùng lặp."""
        custom_list = [
            {
                "id": v["id"],
                "label": v["label"],
                "region": "Custom",
                "is_custom": True,
                "denoise": v["denoise"],
                "registered_native": v["registered_native"],
                "ref_audio_url": v["ref_audio_url"],
            }
            for v in self.custom_voices.values()
        ]
        custom_ids = set(self.custom_voices.keys())
        preset_list = [v for v in self._preset_voices_list if v["id"] not in custom_ids]
        self.voices = custom_list + preset_list
        return self.voices

    def add_custom_voice(
        self,
        name: str,
        audio_bytes: bytes,
        filename: str,
        denoise: bool = False,
        label: str = "",
    ) -> Dict[str, Any]:
        """Lưu file giọng mẫu và đăng ký nóng vào engine đang chạy."""
        clean_id = re.sub(r"[/\\<>:\"|?*]+", " ", (name or "").strip())
        clean_id = re.sub(r"\s+", " ", clean_id).strip()[:60]
        if not clean_id:
            raise ValueError("Tên giọng không được để trống.")
        if not audio_bytes:
            raise ValueError("File âm thanh trống.")

        ext = Path(filename or "sample.wav").suffix.lower()
        if ext not in SUPPORTED_AUDIO_EXTS:
            ext = ".wav"

        safe_stem = slugify(clean_id, fallback="custom_voice")
        unique_prefix = f"{safe_stem}_{uuid.uuid4().hex[:6]}"
        raw_path = self.custom_voices_dir / f"{unique_prefix}{ext}"
        raw_path.write_bytes(audio_bytes)

        final_path = convert_audio_to_wav_if_needed(
            raw_path, self.custom_voices_dir / f"{unique_prefix}.wav"
        )

        # Nếu trùng tên giọng custom cũ thì dọn file cũ
        old_entry = self.custom_voices.get(clean_id)
        if old_entry and old_entry.get("path") and old_entry["path"] != str(final_path):
            try:
                old_p = Path(old_entry["path"])
                if old_p.is_file() and old_p.is_relative_to(self.custom_voices_dir):
                    old_p.unlink(missing_ok=True)
            except Exception:
                pass

        registered = self._register_voice_in_sdk(clean_id, final_path, denoise=denoise)
        display_label = (label or "").strip() or f"🎙️ {clean_id} — Giọng tự nạp"

        entry = {
            "id": clean_id,
            "label": display_label,
            "region": "Custom",
            "is_custom": True,
            "denoise": bool(denoise),
            "filename": final_path.name,
            "path": str(final_path),
            "registered_native": registered,
            "ref_audio_url": f"/api/custom-voices/audio/{final_path.name}",
        }
        self.custom_voices[clean_id] = entry
        self._save_manifest()
        self.get_all_voices()
        return entry

    def remove_custom_voice(self, voice_id: str) -> bool:
        """Xóa một giọng tự nạp khỏi RAM và thư mục custom_voices."""
        entry = self.custom_voices.pop(voice_id, None)
        if not entry:
            return False

        if hasattr(self.tts, "remove_voice"):
            try:
                with self._lock:
                    self.tts.remove_voice(voice_id)
                    if hasattr(self.tts, "save_voices"):
                        try:
                            self.tts.save_voices()
                        except Exception:
                            pass
            except Exception:
                pass

        try:
            fpath = Path(entry["path"])
            if fpath.is_file() and fpath.is_relative_to(self.custom_voices_dir):
                fpath.unlink(missing_ok=True)
        except Exception:
            pass

        self._save_manifest()
        self.get_all_voices()
        return True

    def _pick_default_voice(self) -> str:
        ids = [v["id"] for v in self.voices]
        for preferred in ("Hải Đăng", "Quốc Tuấn", "Minh Quân", "Thiện Minh"):
            if preferred in ids:
                return preferred
        return ids[0] if ids else ""

    def synthesize(
        self,
        text: str,
        voice: str,
        temperature: float = 0.8,
        silence_p: float = 0.25,
        crossfade_p: float = 0.05,
        top_p: float = 0.95,
        repetition_penalty: float = 1.1,
    ) -> np.ndarray:
        """Gọi tts.infer an toàn luồng, tự dùng giọng đã đăng ký hoặc fallback ref_audio."""
        target_voice = voice or self.default_voice
        custom_entry = self.custom_voices.get(target_voice)

        candidate_kwargs: Dict[str, Any] = {
            "text": text,
            "temperature": float(temperature),
            "silence_p": float(silence_p),
            "crossfade_p": float(crossfade_p),
            "top_p": float(top_p),
            "repetition_penalty": float(repetition_penalty),
        }

        if custom_entry and not custom_entry.get("registered_native"):
            candidate_kwargs["ref_audio"] = custom_entry["path"]
            candidate_kwargs["denoise"] = bool(custom_entry.get("denoise", False))
        else:
            candidate_kwargs["voice"] = target_voice

        call_kwargs = {
            k: v for k, v in candidate_kwargs.items() if k in self._infer_params
        }
        with self._lock:
            wav = self.tts.infer(**call_kwargs)
        return np.asarray(wav, dtype=np.float32)

    def save_wav(self, wav: np.ndarray, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tts.save(wav, str(path))


# ==============================================================================
# PYDANTIC SCHEMAS & FASTAPI BACKEND
# ==============================================================================
class AddVoiceRequest(BaseModel):
    name: str
    filename: str = "sample.wav"
    audio_b64: str
    denoise: bool = False
    label: str = ""


class RemoveVoiceRequest(BaseModel):
    voice_id: str


class ImportVoicePackRequest(BaseModel):
    zip_b64: str


class SegmentItem(BaseModel):
    id: Optional[str] = None
    name: str = "doan"
    text: str = ""
    voice: Optional[str] = ""
    temp: float = Field(default=0.8, ge=0.05, le=2.0)
    pause: float = Field(default=0.7, ge=0.0, le=15.0)


class PreviewRequest(BaseModel):
    text: str
    voice: Optional[str] = ""
    temperature: float = Field(default=0.8, ge=0.05, le=2.0)
    silence_p: float = Field(default=0.25, ge=0.0, le=5.0)
    crossfade_p: float = Field(default=0.05, ge=0.0, le=1.0)
    top_p: float = Field(default=0.95, ge=0.05, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=1.0, le=2.5)
    clean_markdown: bool = True


class RenderRequest(BaseModel):
    mode: str = "full"
    project_name: str = "vieneu_project"
    default_voice: Optional[str] = ""
    silence_p: float = Field(default=0.25, ge=0.0, le=5.0)
    crossfade_p: float = Field(default=0.05, ge=0.0, le=1.0)
    top_p: float = Field(default=0.95, ge=0.05, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=1.0, le=2.5)
    clean_markdown: bool = True
    full_text: str = ""
    full_temp: float = Field(default=0.8, ge=0.05, le=2.0)
    auto_split_paragraphs: bool = True
    paragraph_pause: float = Field(default=0.7, ge=0.0, le=15.0)
    segments: List[SegmentItem] = Field(default_factory=list)


def create_app(engine: VieNeuEngine, output_dir: Path) -> FastAPI:
    """Khởi tạo ứng dụng FastAPI phục vụ SPA, preview từng đoạn và render job nền."""
    app = FastAPI(title="VieNeu-TTS Studio")
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = output_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    jobs: Dict[str, Dict[str, Any]] = {}
    jobs_lock = threading.Lock()

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=HTML_TEMPLATE)

    @app.get("/api/info")
    async def get_info() -> Dict[str, Any]:
        return {
            "device": engine.device_label,
            "sample_rate": engine.sample_rate,
            "voices": engine.get_all_voices(),
            "default_voice": engine.default_voice,
            "sample_segments": SAMPLE_SEGMENTS,
            "supports_native_add_voice": engine._add_voice_params is not None,
        }

    @app.post("/api/voices/add")
    def add_custom_voice_api(req: AddVoiceRequest) -> Dict[str, Any]:
        raw_b64 = req.audio_b64.split(",", 1)[-1].strip()
        try:
            audio_bytes = base64.b64decode(raw_b64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Dữ liệu âm thanh Base64 không hợp lệ.") from exc

        if len(audio_bytes) > 25 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File giọng mẫu quá lớn (tối đa 25 MB).")

        t0 = time.time()
        try:
            entry = engine.add_custom_voice(
                name=req.name,
                audio_bytes=audio_bytes,
                filename=req.filename,
                denoise=req.denoise,
                label=req.label,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Không thể nạp giọng mẫu: {exc}") from exc

        return {
            "voice": {
                "id": entry["id"],
                "label": entry["label"],
                "region": "Custom",
                "is_custom": True,
                "denoise": entry["denoise"],
                "registered_native": entry["registered_native"],
                "ref_audio_url": entry["ref_audio_url"],
            },
            "voices": engine.get_all_voices(),
            "elapsed": round(time.time() - t0, 2),
        }

    @app.post("/api/voices/remove")
    def remove_custom_voice_api(req: RemoveVoiceRequest) -> Dict[str, Any]:
        ok = engine.remove_custom_voice(req.voice_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Không tìm thấy giọng tự nạp này.")
        return {"removed": req.voice_id, "voices": engine.get_all_voices()}

    @app.get("/api/custom-voices/audio/{filename}")
    async def serve_custom_voice_audio(filename: str) -> FileResponse:
        if any(sep in filename for sep in ("/", "\\", "..")):
            raise HTTPException(status_code=400, detail="Tên file không hợp lệ.")
        target = (engine.custom_voices_dir / filename).resolve()
        if not target.is_file() or not target.is_relative_to(engine.custom_voices_dir):
            raise HTTPException(status_code=404, detail="Không tìm thấy file giọng mẫu.")
        media = "audio/wav" if target.suffix.lower() == ".wav" else "application/octet-stream"
        return FileResponse(path=str(target), media_type=media, filename=target.name)

    @app.get("/api/voices/export-pack")
    def export_voice_pack() -> Response:
        if not engine.custom_voices:
            raise HTTPException(status_code=400, detail="Chưa có giọng tự nạp nào để xuất gói.")
        buf = io.BytesIO()
        manifest_items = []
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for v in engine.custom_voices.values():
                fpath = Path(v["path"])
                if not fpath.is_file():
                    continue
                zf.write(fpath, arcname=fpath.name)
                manifest_items.append(
                    {
                        "id": v["id"],
                        "label": v["label"],
                        "filename": fpath.name,
                        "denoise": v["denoise"],
                    }
                )
            zf.writestr(
                "manifest.json",
                json.dumps({"voices": manifest_items}, ensure_ascii=False, indent=2),
            )
        return Response(
            content=buf.getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="vieneu_custom_voices.zip"'},
        )

    @app.post("/api/voices/import-pack")
    def import_voice_pack(req: ImportVoicePackRequest) -> Dict[str, Any]:
        raw_b64 = req.zip_b64.split(",", 1)[-1].strip()
        try:
            zip_bytes = base64.b64decode(raw_b64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="File ZIP không hợp lệ.") from exc

        if len(zip_bytes) > 80 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Gói ZIP quá lớn (tối đa 80 MB).")

        imported: List[str] = []
        try:
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                manifest_map: Dict[str, Dict[str, Any]] = {}
                if "manifest.json" in zf.namelist():
                    try:
                        mdata = json.loads(zf.read("manifest.json").decode("utf-8"))
                        for item in mdata.get("voices", []):
                            if item.get("filename"):
                                manifest_map[item["filename"]] = item
                    except Exception:
                        pass

                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    base_name = Path(info.filename).name
                    if not base_name or base_name.startswith("."):
                        continue
                    ext = Path(base_name).suffix.lower()
                    if ext not in SUPPORTED_AUDIO_EXTS:
                        continue

                    meta = manifest_map.get(base_name, {})
                    v_name = str(meta.get("id") or Path(base_name).stem)
                    v_label = str(meta.get("label") or "")
                    v_denoise = bool(meta.get("denoise", False))
                    entry = engine.add_custom_voice(
                        name=v_name,
                        audio_bytes=zf.read(info.filename),
                        filename=base_name,
                        denoise=v_denoise,
                        label=v_label,
                    )
                    imported.append(entry["id"])
        except zipfile.BadZipFile as exc:
            raise HTTPException(status_code=400, detail="File tải lên không phải định dạng .zip hợp lệ.") from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Lỗi khi nhập gói giọng: {exc}") from exc

        if not imported:
            raise HTTPException(status_code=400, detail="Không tìm thấy file âm thanh hợp lệ (.wav/.mp3...) trong gói ZIP.")

        return {"imported": imported, "count": len(imported), "voices": engine.get_all_voices()}

    @app.post("/api/preview-segment")
    def preview_segment(req: PreviewRequest) -> Dict[str, Any]:
        text = clean_markdown_text(req.text) if req.clean_markdown else req.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Văn bản nghe thử đang trống.")

        voice = req.voice or engine.default_voice
        t0 = time.time()
        try:
            wav = engine.synthesize(
                text=text,
                voice=voice,
                temperature=req.temperature,
                silence_p=req.silence_p,
                crossfade_p=req.crossfade_p,
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Lỗi sinh giọng: {exc}") from exc

        elapsed = round(time.time() - t0, 2)
        duration = round(len(wav) / float(engine.sample_rate), 1)
        filename = f"preview_{uuid.uuid4().hex[:10]}.wav"
        engine.save_wav(wav, preview_dir / filename)

        return {
            "audio_url": f"/api/files/previews/{filename}",
            "duration": duration,
            "elapsed": elapsed,
            "voice": voice,
        }

    @app.post("/api/render")
    async def start_render(req: RenderRequest) -> Dict[str, str]:
        tasks: List[Dict[str, Any]] = []
        default_voice = req.default_voice or engine.default_voice

        if req.mode == "segments":
            for idx, seg in enumerate(req.segments, start=1):
                txt = clean_markdown_text(seg.text) if req.clean_markdown else seg.text.strip()
                if not txt:
                    continue
                tasks.append(
                    {
                        "name": seg.name.strip() or f"{idx:02d}_doan_{idx}",
                        "text": txt,
                        "voice": seg.voice or default_voice,
                        "temp": seg.temp,
                        "pause": seg.pause,
                    }
                )
        else:
            raw = req.full_text.strip()
            if req.auto_split_paragraphs:
                blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
            else:
                blocks = [raw] if raw else []
            for idx, blk in enumerate(blocks, start=1):
                txt = clean_markdown_text(blk) if req.clean_markdown else blk.strip()
                if not txt:
                    continue
                tasks.append(
                    {
                        "name": f"{idx:02d}_doan_{idx}",
                        "text": txt,
                        "voice": default_voice,
                        "temp": req.full_temp,
                        "pause": 0.3 if idx == len(blocks) else req.paragraph_pause,
                    }
                )

        if not tasks:
            raise HTTPException(status_code=400, detail="Không có đoạn văn bản hợp lệ nào để đọc.")

        job_id = f"job_{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
        project_slug = slugify(req.project_name, fallback="vieneu_project")
        job_dir = output_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        job_state: Dict[str, Any] = {
            "job_id": job_id,
            "status": "running",
            "total": len(tasks),
            "completed": 0,
            "current_name": tasks[0]["name"],
            "started_at": time.time(),
            "elapsed": 0.0,
            "error": None,
            "total_audio_duration": 0.0,
            "full_audio_url": None,
            "full_filename": None,
            "zip_url": None,
            "zip_filename": None,
            "segments": [],
        }
        with jobs_lock:
            jobs[job_id] = job_state

        def _worker() -> None:
            try:
                all_chunks: List[np.ndarray] = []
                seg_results: List[Dict[str, Any]] = []
                saved_files: List[Path] = []

                for idx, item in enumerate(tasks, start=1):
                    with jobs_lock:
                        job_state["current_name"] = item["name"]
                        job_state["elapsed"] = round(time.time() - job_state["started_at"], 2)

                    wav = engine.synthesize(
                        text=item["text"],
                        voice=item["voice"],
                        temperature=item["temp"],
                        silence_p=req.silence_p,
                        crossfade_p=req.crossfade_p,
                        top_p=req.top_p,
                        repetition_penalty=req.repetition_penalty,
                    )
                    seg_slug = slugify(item["name"], fallback=f"doan_{idx:02d}")
                    seg_filename = f"{idx:02d}_{seg_slug}.wav"
                    seg_path = job_dir / seg_filename
                    engine.save_wav(wav, seg_path)
                    saved_files.append(seg_path)

                    all_chunks.append(wav)
                    if item["pause"] > 0:
                        pause_samples = int(engine.sample_rate * float(item["pause"]))
                        if pause_samples > 0:
                            all_chunks.append(np.zeros(pause_samples, dtype=wav.dtype))

                    seg_results.append(
                        {
                            "name": item["name"],
                            "filename": seg_filename,
                            "voice": item["voice"],
                            "temp": item["temp"],
                            "duration": round(len(wav) / float(engine.sample_rate), 1),
                            "audio_url": f"/api/files/{job_id}/{seg_filename}",
                        }
                    )
                    with jobs_lock:
                        job_state["completed"] = idx
                        job_state["elapsed"] = round(time.time() - job_state["started_at"], 2)
                        job_state["segments"] = list(seg_results)

                full_wav = np.concatenate(all_chunks)
                full_filename = f"{project_slug}_full.wav"
                full_path = job_dir / full_filename
                engine.save_wav(full_wav, full_path)

                # Lưu kèm bản sao kịch bản JSON và nén toàn bộ file lẻ vào gói ZIP
                script_backup_path = job_dir / f"{project_slug}_script.json"
                script_backup_path.write_text(
                    json.dumps(
                        {
                            "project_name": req.project_name,
                            "default_voice": default_voice,
                            "segments": tasks,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                zip_filename = f"{project_slug}_segments.zip"
                zip_path = job_dir / zip_filename
                with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for fp in saved_files:
                        zf.write(fp, arcname=fp.name)
                    zf.write(full_path, arcname=full_path.name)
                    zf.write(script_backup_path, arcname=script_backup_path.name)

                with jobs_lock:
                    job_state["status"] = "done"
                    job_state["elapsed"] = round(time.time() - job_state["started_at"], 2)
                    job_state["total_audio_duration"] = round(
                        len(full_wav) / float(engine.sample_rate), 1
                    )
                    job_state["full_audio_url"] = f"/api/files/{job_id}/{full_filename}"
                    job_state["full_filename"] = full_filename
                    job_state["zip_url"] = f"/api/files/{job_id}/{zip_filename}"
                    job_state["zip_filename"] = zip_filename
            except Exception as exc:
                with jobs_lock:
                    job_state["status"] = "error"
                    job_state["error"] = str(exc)
                    job_state["elapsed"] = round(time.time() - job_state["started_at"], 2)

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id}

    @app.get("/api/jobs/{job_id}")
    async def get_job_status(job_id: str) -> Dict[str, Any]:
        with jobs_lock:
            job = jobs.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình render.")
            snapshot = dict(job)
            if snapshot["status"] == "running":
                snapshot["elapsed"] = round(time.time() - snapshot["started_at"], 2)
            return snapshot

    @app.get("/api/files/{folder}/{filename}")
    async def serve_file(folder: str, filename: str) -> FileResponse:
        if any(sep in part for part in (folder, filename) for sep in ("/", "\\", "..")):
            raise HTTPException(status_code=400, detail="Đường dẫn không hợp lệ.")
        target = (output_dir / folder / filename).resolve()
        if not target.is_file() or not target.is_relative_to(output_dir):
            raise HTTPException(status_code=404, detail="Không tìm thấy file âm thanh.")
        media = "application/zip" if target.suffix.lower() == ".zip" else "audio/wav"
        return FileResponse(path=str(target), media_type=media, filename=target.name)

    return app


# ==============================================================================
# GIAO DIỆN WEB SPA (HTML5 + TAILWIND CSS + VANILLA JS)
# ==============================================================================
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VieNeu-TTS Studio — Tạo Giọng Đọc AI 48kHz</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet" />
  <script>
    tailwind.config = {
      darkMode: 'class',
      theme: {
        extend: {
          fontFamily: { sans: ['Inter', 'system-ui', 'sans-serif'] },
        }
      }
    };
  </script>
  <style>
    body { font-family: 'Inter', system-ui, sans-serif; }
    /* Thanh cuộn tinh gọn */
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.35); border-radius: 9999px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(148, 163, 184, 0.55); }
    audio { height: 38px; border-radius: 0.75rem; }
  </style>
</head>
<body class="bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100 min-h-screen transition-colors duration-200">

  <!-- Toast Notification Container -->
  <div id="toast-container" class="fixed top-4 right-4 z-50 flex flex-col gap-2 max-w-sm w-[calc(100%-2rem)] pointer-events-none"></div>

  <!-- Custom Confirm Modal (không dùng alert/confirm trình duyệt) -->
  <div id="confirm-modal" class="fixed inset-0 z-50 hidden items-center justify-center bg-slate-950/70 backdrop-blur-sm p-4">
    <div class="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl shadow-2xl max-w-md w-full p-6">
      <h3 id="confirm-title" class="text-lg font-semibold text-slate-900 dark:text-white">Xác nhận thao tác</h3>
      <p id="confirm-message" class="mt-2 text-sm text-slate-600 dark:text-slate-300"></p>
      <div class="mt-6 flex justify-end gap-3">
        <button id="confirm-cancel" class="px-4 py-2.5 rounded-xl text-sm font-medium bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 transition">Hủy bỏ</button>
        <button id="confirm-ok" class="px-4 py-2.5 rounded-xl text-sm font-medium bg-rose-600 hover:bg-rose-500 text-white shadow-sm transition">Xác nhận</button>
      </div>
    </div>
  </div>

  <!-- Hidden file input cho chức năng Nhập JSON -->
  <input id="json-file-input" type="file" accept=".json" class="hidden" />
  <input id="voice-pack-input" type="file" accept=".zip" class="hidden" />

  <!-- Modal Quản Lý & Nạp Giọng Mẫu (Live Voice Clone - Không cần restart Kaggle) -->
  <div id="voice-modal" class="fixed inset-0 z-50 hidden items-center justify-center bg-slate-950/75 backdrop-blur-sm p-4">
    <div class="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl shadow-2xl max-w-2xl w-full max-h-[90vh] flex flex-col overflow-hidden">
      <!-- Header modal -->
      <div class="px-5 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-3">
        <div>
          <h3 class="text-base font-bold text-slate-900 dark:text-white flex items-center gap-2">
            <span>Nạp giọng mẫu trực tiếp (Zero-shot / Clone)</span>
            <span class="px-2 py-0.5 text-[10px] font-semibold rounded-full bg-indigo-500/15 text-indigo-600 dark:text-indigo-300">Không cần restart</span>
          </h3>
          <p class="text-xs text-slate-500 dark:text-slate-400 mt-0.5">Đăng ký 1 lần bằng <code>tts.add_voice()</code>, dùng ngay cho mọi đoạn kịch bản.</p>
        </div>
        <button id="btn-close-voice-modal" class="p-2 rounded-xl hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-500 transition" title="Đóng">
          <svg class="w-5 h-5" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M6 18L18 6M6 6l12 12" /></svg>
        </button>
      </div>

      <!-- Body modal -->
      <div class="p-5 overflow-y-auto space-y-5">
        <!-- Form nạp giọng mới -->
        <div class="p-4 rounded-2xl bg-slate-50 dark:bg-slate-950/60 border border-slate-200 dark:border-slate-800 space-y-3.5">
          <div class="grid grid-cols-1 sm:grid-cols-12 gap-3">
            <div class="sm:col-span-6">
              <label class="block text-xs font-semibold text-slate-600 dark:text-slate-300 mb-1">Tên giọng (ID gọi trong danh sách)</label>
              <input id="new-voice-name" type="text" placeholder="vd: Gemini_KiemHiep" class="w-full rounded-xl bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500" />
            </div>
            <div class="sm:col-span-6">
              <label class="block text-xs font-semibold text-slate-600 dark:text-slate-300 mb-1">Mô tả ngắn (tùy chọn)</label>
              <input id="new-voice-label" type="text" placeholder="vd: Nam trầm · Kể chuyện kiếm hiệp" class="w-full rounded-xl bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500" />
            </div>
          </div>

          <div>
            <label class="block text-xs font-semibold text-slate-600 dark:text-slate-300 mb-1">File âm thanh mẫu (khuyến nghị 3–10 giây rõ tiếng, .wav / .mp3 / .m4a / .ogg)</label>
            <input id="new-voice-file" type="file" accept="audio/*,.wav,.mp3,.m4a,.ogg,.flac" class="block w-full text-xs text-slate-500 dark:text-slate-400 file:mr-3 file:py-2 file:px-3.5 file:rounded-xl file:border-0 file:text-xs file:font-semibold file:bg-indigo-50 file:text-indigo-700 hover:file:bg-indigo-100 dark:file:bg-indigo-500/20 dark:file:text-indigo-300 cursor-pointer" />
            <div id="new-voice-preview-wrap" class="hidden mt-2.5">
              <audio id="new-voice-preview-audio" controls class="w-full"></audio>
            </div>
          </div>

          <div class="flex flex-wrap items-center justify-between gap-3 pt-1">
            <label class="inline-flex items-start gap-2 text-xs cursor-pointer select-none max-w-md">
              <input id="new-voice-denoise" type="checkbox" class="mt-0.5 w-4 h-4 rounded text-indigo-600 focus:ring-indigo-500" />
              <span class="text-slate-600 dark:text-slate-300">
                <b>Bật lọc ồn (denoise)</b> — <i>Nên tắt nếu mẫu lấy từ Gemini TTS / thu âm sạch; bật nếu cắt từ video có tiếng quạt/nhiễu nền.</i>
              </span>
            </label>

            <button id="btn-submit-new-voice" class="px-4 py-2.5 rounded-xl text-xs sm:text-sm font-semibold bg-indigo-600 hover:bg-indigo-500 text-white shadow-sm transition flex items-center gap-1.5 disabled:opacity-50">
              <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M12 4.5v15m7.5-7.5h-15" /></svg>
              <span id="btn-submit-voice-text">Nạp giọng ngay</span>
            </button>
          </div>
        </div>

        <!-- Danh sách giọng đã tự nạp + Xuất/Nhập gói ZIP mang qua phiên Kaggle mới -->
        <div class="space-y-3">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <h4 class="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">Giọng tự nạp đang có (<span id="modal-custom-count">0</span>)</h4>
            <div class="flex items-center gap-2">
              <button id="btn-import-voice-pack" class="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 border border-slate-200 dark:border-slate-700 transition" title="Khôi phục nhanh nhiều giọng từ file .zip (hoặc zip chứa các file .wav)">
                Nhập gói .ZIP
              </button>
              <button id="btn-export-voice-pack" class="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 border border-slate-200 dark:border-slate-700 transition" title="Tải toàn bộ giọng tự nạp về máy để tái sử dụng cho phiên Kaggle sau">
                Tải gói .ZIP
              </button>
            </div>
          </div>

          <div id="custom-voices-list" class="space-y-2.5"></div>
        </div>
      </div>
    </div>
  </div>

  <!-- Top Navigation Bar -->
  <header class="sticky top-0 z-30 border-b border-slate-200/80 dark:border-slate-800/80 bg-white/85 dark:bg-slate-950/85 backdrop-blur-md">
    <div class="max-w-7xl mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
      <div class="flex items-center gap-3">
        <div class="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center text-white shadow-md shadow-indigo-500/20 shrink-0">
          <svg class="w-5 h-5" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
            <path stroke-linecap="round" stroke-linejoin="round" d="M12 18.75a6 6 0 006-6v-1.5m-6 7.5a6 6 0 01-6-6v-1.5m6 7.5v3.75m-3.75 0h7.5M12 15.75a3 3 0 01-3-3V4.5a3 3 0 116 0v8.25a3 3 0 01-3 3z" />
          </svg>
        </div>
        <div>
          <div class="flex items-center gap-2">
            <h1 class="text-base sm:text-lg font-bold tracking-tight">VieNeu-TTS Studio</h1>
            <span class="px-2 py-0.5 text-[11px] font-semibold rounded-full bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 border border-emerald-500/25">48 kHz · Apache 2.0</span>
          </div>
          <p id="device-badge" class="text-xs text-slate-500 dark:text-slate-400">Đang kết nối engine...</p>
        </div>
      </div>

      <div class="flex items-center gap-2">
        <button id="btn-open-voice-modal" class="px-3 py-2 rounded-xl text-xs sm:text-sm font-semibold bg-indigo-600 hover:bg-indigo-500 text-white shadow-sm transition flex items-center gap-1.5" title="Nạp thêm giọng mẫu (Gemini TTS / WAV / MP3) trực tiếp không cần restart">
          <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M12 4.5v15m7.5-7.5h-15" /></svg>
          <span>Nạp giọng mẫu</span>
          <span id="custom-voice-count" class="hidden px-1.5 py-0.5 text-[10px] font-bold rounded-full bg-white/20 text-white">0</span>
        </button>
        <button id="btn-import-json" class="px-3 py-2 rounded-xl text-xs sm:text-sm font-medium bg-slate-100 hover:bg-slate-200 dark:bg-slate-800/90 dark:hover:bg-slate-700 border border-slate-200 dark:border-slate-700 transition flex items-center gap-1.5" title="Nhập kịch bản từ file JSON">
          <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" /></svg>
          <span class="hidden sm:inline">Nhập JSON</span>
        </button>
        <button id="btn-export-json" class="px-3 py-2 rounded-xl text-xs sm:text-sm font-medium bg-slate-100 hover:bg-slate-200 dark:bg-slate-800/90 dark:hover:bg-slate-700 border border-slate-200 dark:border-slate-700 transition flex items-center gap-1.5" title="Xuất kịch bản ra file JSON">
          <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5M16.5 12L12 16.5m0 0L7.5 12m4.5 4.5V3" /></svg>
          <span class="hidden sm:inline">Xuất JSON</span>
        </button>
        <button id="btn-theme" class="p-2.5 rounded-xl bg-slate-100 hover:bg-slate-200 dark:bg-slate-800/90 dark:hover:bg-slate-700 border border-slate-200 dark:border-slate-700 transition" title="Chuyển giao diện Sáng / Tối">
          <svg id="icon-sun" class="w-4 h-4 hidden dark:block text-amber-400" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M12 3v2.25m6.364.386l-1.591 1.591M21 12h-2.25m-.386 6.364l-1.591-1.591M12 18.75V21m-4.773-4.227l-1.591 1.591M5.25 12H3m4.227-4.773L5.636 5.636M15.75 12a3.75 3.75 0 11-7.5 0 3.75 3.75 0 017.5 0z" /></svg>
          <svg id="icon-moon" class="w-4 h-4 block dark:hidden text-indigo-600" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M21.752 15.002A9.718 9.718 0 0118 15.75c-5.385 0-9.75-4.365-9.75-9.75 0-1.33.266-2.597.748-3.752A9.753 9.753 0 003 11.25C3 16.635 7.365 21 12.75 21a9.753 9.753 0 009.002-5.998z" /></svg>
        </button>
      </div>
    </div>
  </header>

  <!-- Main Workspace -->
  <main class="max-w-7xl mx-auto px-4 sm:px-6 py-6">
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">

      <!-- LEFT COLUMN: Editor (8 cols) -->
      <div class="lg:col-span-8 space-y-5">

        <!-- Thanh cấu hình giọng & thông số chung -->
        <section class="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 sm:p-5 shadow-sm">
          <div class="grid grid-cols-1 sm:grid-cols-12 gap-4">
            <div class="sm:col-span-7">
              <div class="flex items-center justify-between mb-1.5">
                <label class="block text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">Giọng đọc mặc định (Preset &amp; Tự nạp)</label>
                <button id="btn-quick-add-voice" type="button" class="text-xs font-semibold text-indigo-600 dark:text-indigo-400 hover:underline">+ Thêm giọng mới</button>
              </div>
              <select id="global-voice" class="w-full rounded-xl bg-slate-50 dark:bg-slate-800/90 border border-slate-300 dark:border-slate-700 px-3.5 py-2.5 text-sm font-medium focus:outline-none focus:ring-2 focus:ring-indigo-500"></select>
            </div>
            <div class="sm:col-span-5">
              <label class="block text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-1.5">Tên dự án (đặt tên file tải về)</label>
              <input id="project-name" type="text" value="doan_du_youtube" placeholder="vd: ban_tin_hom_nay" class="w-full rounded-xl bg-slate-50 dark:bg-slate-800/90 border border-slate-300 dark:border-slate-700 px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500" />
            </div>
          </div>

          <!-- Thông số nâng cao (có thể thu gọn) -->
          <div class="mt-4 pt-4 border-t border-slate-100 dark:border-slate-800">
            <div class="flex flex-wrap items-center justify-between gap-3">
              <label class="inline-flex items-center gap-2 text-sm cursor-pointer select-none">
                <input id="clean-markdown" type="checkbox" checked class="w-4 h-4 rounded text-indigo-600 focus:ring-indigo-500 bg-slate-100 dark:bg-slate-800 border-slate-300 dark:border-slate-600" />
                <span class="text-slate-700 dark:text-slate-300">Tự lọc ký tự Markdown (<code class="text-xs px-1 py-0.5 rounded bg-slate-100 dark:bg-slate-800">#</code>, <code class="text-xs px-1 py-0.5 rounded bg-slate-100 dark:bg-slate-800">**</code>)</span>
              </label>

              <button id="toggle-advanced" class="text-xs font-medium text-indigo-600 dark:text-indigo-400 hover:underline flex items-center gap-1">
                <span>Thông số kỹ thuật (silence_p, crossfade, top_p)</span>
                <svg id="adv-chevron" class="w-3.5 h-3.5 transition-transform" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M19.5 8.25l-7.5 7.5-7.5-7.5" /></svg>
              </button>
            </div>

            <div id="advanced-panel" class="hidden mt-4 grid grid-cols-2 sm:grid-cols-4 gap-3 bg-slate-50 dark:bg-slate-950/60 p-3.5 rounded-xl border border-slate-200/70 dark:border-slate-800">
              <div>
                <label class="block text-xs text-slate-500 dark:text-slate-400 mb-1">Nghỉ giữa câu (silence_p)</label>
                <div class="flex items-center gap-1.5">
                  <input id="silence-p" type="number" step="0.05" min="0" max="2" value="0.25" class="w-full rounded-lg bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 px-2.5 py-1.5 text-sm" />
                  <span class="text-xs text-slate-400">s</span>
                </div>
              </div>
              <div>
                <label class="block text-xs text-slate-500 dark:text-slate-400 mb-1">Nối mượt (crossfade_p)</label>
                <div class="flex items-center gap-1.5">
                  <input id="crossfade-p" type="number" step="0.01" min="0" max="0.5" value="0.05" class="w-full rounded-lg bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 px-2.5 py-1.5 text-sm" />
                  <span class="text-xs text-slate-400">s</span>
                </div>
              </div>
              <div>
                <label class="block text-xs text-slate-500 dark:text-slate-400 mb-1">Top-P</label>
                <input id="top-p" type="number" step="0.05" min="0.1" max="1.0" value="0.95" class="w-full rounded-lg bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 px-2.5 py-1.5 text-sm" />
              </div>
              <div>
                <label class="block text-xs text-slate-500 dark:text-slate-400 mb-1">Repetition Penalty</label>
                <input id="rep-penalty" type="number" step="0.05" min="1.0" max="2.0" value="1.1" class="w-full rounded-lg bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 px-2.5 py-1.5 text-sm" />
              </div>
            </div>
          </div>
        </section>

        <!-- Chuyển đổi 2 chế độ nhập liệu -->
        <div class="flex p-1.5 rounded-2xl bg-slate-200/70 dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
          <button id="tab-full" class="flex-1 py-2.5 px-4 rounded-xl text-sm font-semibold transition flex items-center justify-center gap-2 bg-white dark:bg-indigo-600 text-indigo-700 dark:text-white shadow-sm">
            <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 00-3.375-3.375h-1.5A1.125 1.125 0 0113.5 7.125v-1.5a3.375 3.375 0 00-3.375-3.375H8.25m0 12.75h7.5m-7.5 3H12M10.5 2.25H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 00-9-9z" /></svg>
            Dán toàn bộ (Nhanh)
          </button>
          <button id="tab-segments" class="flex-1 py-2.5 px-4 rounded-xl text-sm font-semibold transition flex items-center justify-center gap-2 text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white">
            <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M3.75 12h16.5m-16.5 3.75h16.5M3.75 19.5h16.5M5.625 4.5h12.75a1.875 1.875 0 010 3.75H5.625a1.875 1.875 0 010-3.75z" /></svg>
            Chia đoạn chi tiết
            <span id="seg-count-badge" class="px-1.5 py-0.5 text-[11px] rounded-full bg-indigo-500/20 text-indigo-600 dark:text-indigo-300">0</span>
          </button>
        </div>

        <!-- PANEL 1: DÁN TOÀN BỘ -->
        <section id="panel-full" class="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 sm:p-5 shadow-sm space-y-4">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 class="text-sm font-semibold">Dán nguyên văn kịch bản</h2>
              <p class="text-xs text-slate-500 dark:text-slate-400">Ngăn cách các đoạn bằng 1 dòng trống để tự thêm khoảng nghỉ hoặc tách nhanh sang chế độ Chia đoạn.</p>
            </div>
            <div class="flex items-center gap-2">
              <button id="btn-split-to-segments" class="px-3 py-1.5 rounded-xl text-xs font-semibold bg-indigo-50 hover:bg-indigo-100 text-indigo-700 dark:bg-indigo-500/15 dark:hover:bg-indigo-500/25 dark:text-indigo-300 border border-indigo-200 dark:border-indigo-500/30 transition">
                Tách sang Chia đoạn →
              </button>
              <button id="btn-clear-full" class="px-2.5 py-1.5 rounded-xl text-xs font-medium text-slate-500 hover:text-rose-600 hover:bg-rose-50 dark:hover:bg-rose-500/10 transition">
                Xóa chữ
              </button>
            </div>
          </div>

          <textarea id="full-textarea" rows="12" placeholder="Dán toàn bộ nội dung bài viết, kịch bản YouTube hoặc sách nói vào đây...&#10;&#10;Mỗi đoạn cách nhau 1 dòng trống sẽ được tự động chèn khoảng nghỉ (Pause) hợp lý." class="w-full rounded-xl bg-slate-50 dark:bg-slate-950/70 border border-slate-300 dark:border-slate-700 p-4 text-sm leading-relaxed focus:outline-none focus:ring-2 focus:ring-indigo-500 resize-y"></textarea>

          <!-- Thanh công cụ nhanh dưới ô Dán toàn bộ -->
          <div class="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-1">
            <div class="bg-slate-50 dark:bg-slate-950/60 p-3 rounded-xl border border-slate-200/70 dark:border-slate-800">
              <div class="flex justify-between text-xs font-medium mb-1.5">
                <span class="text-slate-600 dark:text-slate-300">Temperature (biểu cảm)</span>
                <span id="full-temp-val" class="font-bold text-indigo-600 dark:text-indigo-400">0.80</span>
              </div>
              <input id="full-temp" type="range" min="0.2" max="1.3" step="0.05" value="0.8" class="w-full accent-indigo-600" />
              <div class="flex justify-between text-[10px] text-slate-400 mt-0.5">
                <span>Đều giọng (0.5)</span><span>Ổn định (0.8)</span><span>Phiêu (1.1+)</span>
              </div>
            </div>

            <div class="bg-slate-50 dark:bg-slate-950/60 p-3 rounded-xl border border-slate-200/70 dark:border-slate-800">
              <div class="flex justify-between text-xs font-medium mb-1.5">
                <span class="text-slate-600 dark:text-slate-300">Nghỉ giữa các đoạn (Pause)</span>
                <span id="full-pause-val" class="font-bold text-indigo-600 dark:text-indigo-400">0.70s</span>
              </div>
              <input id="full-pause" type="range" min="0" max="3.0" step="0.1" value="0.7" class="w-full accent-indigo-600" />
              <label class="mt-1.5 flex items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400 cursor-pointer">
                <input id="auto-split-para" type="checkbox" checked class="rounded text-indigo-600" />
                Tự cắt file theo dòng trống
              </label>
            </div>

            <div class="bg-slate-50 dark:bg-slate-950/60 p-3 rounded-xl border border-slate-200/70 dark:border-slate-800 flex flex-col justify-between">
              <div class="text-xs text-slate-500 dark:text-slate-400">Thống kê nhanh</div>
              <div class="mt-1 space-y-0.5">
                <div class="text-sm font-semibold"><span id="full-char-count">0</span> ký tự · <span id="full-para-count">0</span> đoạn</div>
                <div class="text-xs text-slate-500 dark:text-slate-400">Ước lượng: <span id="full-est-dur" class="font-medium text-emerald-600 dark:text-emerald-400">~0 giây</span></div>
              </div>
            </div>
          </div>
        </section>

        <!-- PANEL 2: CHIA ĐOẠN CHI TIẾT -->
        <section id="panel-segments" class="hidden space-y-4">
          <div class="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-sm flex flex-wrap items-center justify-between gap-2">
            <div class="flex flex-wrap items-center gap-2">
              <button id="btn-add-segment" class="px-3.5 py-2 rounded-xl text-xs sm:text-sm font-semibold bg-indigo-600 hover:bg-indigo-500 text-white shadow-sm transition flex items-center gap-1.5">
                <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M12 4.5v15m7.5-7.5h-15" /></svg>
                Thêm đoạn
              </button>
              <button id="btn-load-sample" class="px-3 py-2 rounded-xl text-xs sm:text-sm font-medium bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 transition">
                Tải kịch bản mẫu
              </button>
              <button id="btn-sync-voice" class="px-3 py-2 rounded-xl text-xs sm:text-sm font-medium bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 transition" title="Đặt lại toàn bộ đoạn về giọng mặc định">
                Đồng bộ giọng chung
              </button>
            </div>
            <button id="btn-clear-segments" class="px-3 py-2 rounded-xl text-xs font-medium text-rose-600 hover:bg-rose-50 dark:hover:bg-rose-500/10 transition">
              Xóa tất cả
            </button>
          </div>

          <div id="segments-list" class="space-y-3.5"></div>
        </section>

        <!-- Nút Render chính -->
        <div class="flex flex-col sm:flex-row gap-3">
          <button id="btn-render-all" class="flex-1 py-3.5 px-6 rounded-2xl text-base font-bold text-white bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 shadow-lg shadow-indigo-500/25 active:scale-[0.99] transition flex items-center justify-center gap-2.5 disabled:opacity-50 disabled:cursor-not-allowed">
            <svg class="w-5 h-5" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M5.25 5.653c0-.856.917-1.398 1.667-.986l11.54 6.348a1.125 1.125 0 010 1.971l-11.54 6.347a1.125 1.125 0 01-1.667-.985V5.653z" /></svg>
            <span id="btn-render-label">Tạo giọng đọc & Ghép file (.wav)</span>
          </button>
        </div>

      </div>

      <!-- RIGHT COLUMN: Progress & Output Panel (4 cols) -->
      <aside class="lg:col-span-4 space-y-5 lg:sticky lg:top-20">

        <!-- Khung trạng thái & Kết quả -->
        <section class="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 shadow-sm space-y-4">
          <div class="flex items-center justify-between">
            <h2 class="text-sm font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">Kết quả Audio</h2>
            <span id="job-status-pill" class="px-2.5 py-0.5 text-xs font-semibold rounded-full bg-slate-100 dark:bg-slate-800 text-slate-500 dark:text-slate-400">Sẵn sàng</span>
          </div>

          <!-- Progress Bar khi đang render -->
          <div id="progress-box" class="hidden space-y-2.5 p-3.5 rounded-xl bg-indigo-50/70 dark:bg-indigo-950/40 border border-indigo-200/70 dark:border-indigo-800/60">
            <div class="flex justify-between text-xs font-medium">
              <span id="progress-text" class="text-indigo-700 dark:text-indigo-300 truncate pr-2">Đang khởi chạy...</span>
              <span id="progress-pct" class="font-bold text-indigo-700 dark:text-indigo-300 shrink-0">0%</span>
            </div>
            <div class="w-full h-2.5 rounded-full bg-indigo-200/70 dark:bg-slate-800 overflow-hidden">
              <div id="progress-bar" class="h-full rounded-full bg-gradient-to-r from-indigo-500 to-violet-500 transition-all duration-300" style="width: 0%"></div>
            </div>
            <div class="flex justify-between text-[11px] text-slate-500 dark:text-slate-400">
              <span id="progress-step">0 / 0 đoạn</span>
              <span id="progress-elapsed">0.0s</span>
            </div>
          </div>

          <!-- Trạng thái rỗng -->
          <div id="empty-result" class="py-10 text-center space-y-2 border-2 border-dashed border-slate-200 dark:border-slate-800 rounded-2xl">
            <div class="w-12 h-12 mx-auto rounded-2xl bg-slate-100 dark:bg-slate-800/80 flex items-center justify-center text-slate-400">
              <svg class="w-6 h-6" fill="none" stroke="currentColor" stroke-width="1.75" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M9 9l10.5-3m0 6.553v3.75a2.25 2.25 0 01-1.632 2.163l-1.32.377a1.803 1.803 0 11-.99-3.467l2.31-.66a2.25 2.25 0 001.632-2.163zm0 0V2.25L9 5.25v10.303m0 0v3.75a2.25 2.25 0 01-1.632 2.163l-1.32.377a1.803 1.803 0 01-.99-3.467l2.31-.66A2.25 2.25 0 009 15.553z" /></svg>
            </div>
            <p class="text-sm font-medium text-slate-600 dark:text-slate-300">Chưa có bản thu nào</p>
            <p class="text-xs text-slate-400 px-4">Dán kịch bản bên trái rồi bấm Tạo giọng đọc để nghe và tải file 48 kHz.</p>
          </div>

          <!-- Kết quả hoàn tất -->
          <div id="result-box" class="hidden space-y-4">
            <div class="p-3.5 rounded-xl bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-800 space-y-3">
              <div class="flex items-center justify-between text-xs">
                <span class="font-semibold text-emerald-600 dark:text-emerald-400">Bản ghép hoàn chỉnh (48 kHz)</span>
                <span id="result-stats" class="text-slate-500 dark:text-slate-400"></span>
              </div>
              <audio id="full-audio-player" controls class="w-full"></audio>
              <div class="grid grid-cols-2 gap-2">
                <a id="btn-download-wav" href="#" download class="py-2.5 px-3 rounded-xl text-xs font-semibold text-center bg-indigo-600 hover:bg-indigo-500 text-white transition flex items-center justify-center gap-1.5">
                  <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5M16.5 12L12 16.5m0 0L7.5 12m4.5 4.5V3" /></svg>
                  Tải .WAV ghép
                </a>
                <a id="btn-download-zip" href="#" download class="py-2.5 px-3 rounded-xl text-xs font-semibold text-center bg-slate-200 hover:bg-slate-300 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-800 dark:text-slate-100 transition flex items-center justify-center gap-1.5">
                  <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M20.25 7.5l-.625 10.632a2.25 2.25 0 01-2.247 2.118H6.622a2.25 2.25 0 01-2.247-2.118L3.75 7.5M10 11.25h4M3.375 7.5h17.25c.621 0 1.125-.504 1.125-1.125v-1.5c0-.621-.504-1.125-1.125-1.125H3.375c-.621 0-1.125.504-1.125 1.125v1.5c0 .621.504 1.125 1.125 1.125z" /></svg>
                  Tải .ZIP lẻ
                </a>
              </div>
            </div>

            <!-- Danh sách từng đoạn lẻ -->
            <div class="space-y-2">
              <div class="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">Các đoạn rời đã xuất</div>
              <div id="segment-results-list" class="space-y-2 max-h-80 overflow-y-auto pr-1"></div>
            </div>
          </div>
        </section>

        <!-- Mẹo nhanh để giọng đọc hay hơn -->
        <section class="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-sm text-xs text-slate-600 dark:text-slate-400 space-y-2">
          <div class="font-semibold text-slate-800 dark:text-slate-200">Mẹo chỉnh mạch cảm xúc VieNeu v3</div>
          <ul class="space-y-1.5 list-disc pl-4">
            <li>Dùng dấu <code class="px-1 rounded bg-slate-100 dark:bg-slate-800">...</code> để tạo nhịp ngừng nhấn nhá tự nhiên giữa câu.</li>
            <li><b>Temp = 0.80</b> là mốc ổn định nhất; tăng lên <b>0.85</b> ở đoạn cao trào để giọng có lực hơn.</li>
            <li>Chế độ <b>Chia đoạn</b> cho phép đổi giọng từng thẻ — tiện làm podcast 2 người (vd: Hải Đăng + Quốc Tuấn).</li>
            <li>Thẻ thử nghiệm: <code class="px-1 rounded bg-slate-100 dark:bg-slate-800">[cười]</code>, <code class="px-1 rounded bg-slate-100 dark:bg-slate-800">[thở dài]</code>, <code class="px-1 rounded bg-slate-100 dark:bg-slate-800">[hắng giọng]</code>.</li>
          </ul>
        </section>

      </aside>
    </div>
  </main>

  <script>
    // =========================================================================
    // TRẠNG THÁI ỨNG DỤNG
    // =========================================================================
    const state = {
      mode: 'full', // 'full' | 'segments'
      voices: [],
      defaultVoice: '',
      sampleSegments: [],
      segments: [],
      activeJobId: null,
      pollTimer: null,
      isRendering: false,
    };

    const $ = (id) => document.getElementById(id);

    // =========================================================================
    // TOAST & CONFIRM MODAL (THAY THẾ ALERT/CONFIRM)
    // =========================================================================
    function showToast(message, type = 'info') {
      const colors = {
        info: 'bg-slate-900 text-white dark:bg-slate-800 border-slate-700',
        success: 'bg-emerald-600 text-white border-emerald-500',
        error: 'bg-rose-600 text-white border-rose-500',
        warning: 'bg-amber-600 text-white border-amber-500',
      };
      const el = document.createElement('div');
      el.className = `pointer-events-auto px-4 py-3 rounded-xl border shadow-lg text-sm font-medium transition-all duration-300 opacity-0 translate-y-2 ${colors[type] || colors.info}`;
      el.textContent = message;
      $('toast-container').appendChild(el);
      requestAnimationFrame(() => {
        el.classList.remove('opacity-0', 'translate-y-2');
      });
      setTimeout(() => {
        el.classList.add('opacity-0', 'translate-y-2');
        setTimeout(() => el.remove(), 300);
      }, 3600);
    }

    function showConfirm(title, message) {
      return new Promise((resolve) => {
        const modal = $('confirm-modal');
        $('confirm-title').textContent = title;
        $('confirm-message').textContent = message;
        modal.classList.remove('hidden');
        modal.classList.add('flex');

        const cleanup = (val) => {
          modal.classList.add('hidden');
          modal.classList.remove('flex');
          $('confirm-ok').onclick = null;
          $('confirm-cancel').onclick = null;
          resolve(val);
        };
        $('confirm-ok').onclick = () => cleanup(true);
        $('confirm-cancel').onclick = () => cleanup(false);
      });
    }

    // =========================================================================
    // TIỆN ÍCH CHUNG
    // =========================================================================
    function uid() {
      return 'seg_' + Math.random().toString(36).slice(2, 9);
    }

    function formatDuration(sec) {
      sec = Math.max(0, Math.round(sec));
      const m = Math.floor(sec / 60);
      const s = sec % 60;
      return m > 0 ? `${m}p ${s}s` : `${s}s`;
    }

    function estimateSeconds(text) {
      const clean = (text || '').trim();
      if (!clean) return 0;
      // Trung bình tiếng Việt đọc truyền cảm ~15.5 ký tự/giây
      return Math.max(1, Math.round(clean.length / 15.5));
    }

    function buildVoiceOptionsHtml(selectedId, includeInherit = false) {
      let html = '';
      if (includeInherit) {
        html += `<option value="" ${!selectedId ? 'selected' : ''}>— Dùng giọng mặc định —</option>`;
      }
      const customVoices = state.voices.filter((v) => v.is_custom || v.region === 'Custom');
      if (customVoices.length) {
        html += `<optgroup label="⭐ Giọng tự nạp (Custom Clone)">`;
        for (const v of customVoices) {
          const sel = v.id === selectedId ? 'selected' : '';
          html += `<option value="${escapeHtml(v.id)}" ${sel}>${escapeHtml(v.label)}</option>`;
        }
        html += `</optgroup>`;
      }
      const groups = { 'Bắc': [], 'Trung': [], 'Nam': [], 'Khác': [] };
      for (const v of state.voices) {
        if (v.is_custom || v.region === 'Custom') continue;
        (groups[v.region] || groups['Khác']).push(v);
      }
      for (const [region, list] of Object.entries(groups)) {
        if (!list.length) continue;
        html += `<optgroup label="Miền ${region}">`;
        for (const v of list) {
          const sel = v.id === selectedId ? 'selected' : '';
          html += `<option value="${escapeHtml(v.id)}" ${sel}>${escapeHtml(v.label)}</option>`;
        }
        html += `</optgroup>`;
      }
      return html;
    }

    // =========================================================================
    // QUẢN LÝ GIỌNG TỰ NẠP (LIVE VOICE CLONE MODAL)
    // =========================================================================
    function refreshVoiceDropdowns(selectNewVoiceId = null) {
      const currentGlobal = selectNewVoiceId || $('global-voice').value || state.defaultVoice;
      const validGlobal = state.voices.some((v) => v.id === currentGlobal)
        ? currentGlobal
        : (state.voices[0]?.id || '');

      $('global-voice').innerHTML = buildVoiceOptionsHtml(validGlobal, false);
      $('global-voice').value = validGlobal;

      // Dọn các đoạn đang trỏ tới giọng đã bị xóa
      state.segments.forEach((seg) => {
        if (seg.voice && !state.voices.some((v) => v.id === seg.voice)) {
          seg.voice = '';
        }
      });
      renderSegmentCards();
      renderCustomVoicesModalList();
      updateCustomVoiceBadge();
      saveDraftToLocal();
    }

    function updateCustomVoiceBadge() {
      const count = state.voices.filter((v) => v.is_custom || v.region === 'Custom').length;
      $('modal-custom-count').textContent = count;
      const badge = $('custom-voice-count');
      badge.textContent = count;
      badge.classList.toggle('hidden', count === 0);
    }

    function renderCustomVoicesModalList() {
      const listEl = $('custom-voices-list');
      const customVoices = state.voices.filter((v) => v.is_custom || v.region === 'Custom');
      updateCustomVoiceBadge();

      if (!customVoices.length) {
        listEl.innerHTML = `
          <div class="p-6 text-center rounded-xl border-2 border-dashed border-slate-200 dark:border-slate-800 text-xs text-slate-400">
            Chưa có giọng tự nạp nào. Chọn file mẫu (3–10 giây) ở trên rồi bấm <b>Nạp giọng ngay</b>, hoặc bấm <b>Nhập gói .ZIP</b> để khôi phục nhanh.
          </div>`;
        return;
      }

      listEl.innerHTML = '';
      customVoices.forEach((v) => {
        const row = document.createElement('div');
        row.className = 'p-3.5 rounded-xl bg-slate-50 dark:bg-slate-950/60 border border-slate-200 dark:border-slate-800 space-y-2.5';
        const modeTag = v.registered_native
          ? '<span class="px-1.5 py-0.5 text-[10px] rounded bg-emerald-500/15 text-emerald-600 dark:text-emerald-400">Đã cache add_voice</span>'
          : '<span class="px-1.5 py-0.5 text-[10px] rounded bg-amber-500/15 text-amber-600 dark:text-amber-400">Fallback ref_audio</span>';

        row.innerHTML = `
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div class="min-w-0">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="text-sm font-semibold text-slate-900 dark:text-white">${escapeHtml(v.id)}</span>
                ${modeTag}
                <span class="text-[11px] text-slate-400">${v.denoise ? 'denoise=ON' : 'denoise=OFF'}</span>
              </div>
              <div class="text-xs text-slate-500 dark:text-slate-400 truncate">${escapeHtml(v.label)}</div>
            </div>
            <div class="flex items-center gap-1.5 shrink-0">
              <button data-vaction="use" class="px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-indigo-50 hover:bg-indigo-100 text-indigo-700 dark:bg-indigo-500/15 dark:hover:bg-indigo-500/25 dark:text-indigo-300 transition">Dùng ngay</button>
              <button data-vaction="test" class="px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-700 dark:text-emerald-300 transition">Thử giọng AI</button>
              <button data-vaction="delete" class="px-2 py-1.5 rounded-lg text-xs font-medium text-rose-500 hover:bg-rose-50 dark:hover:bg-rose-500/10 transition">Xóa</button>
            </div>
          </div>
          <div class="grid grid-cols-1 sm:grid-cols-2 gap-2 items-center">
            <div>
              <div class="text-[10px] uppercase tracking-wider text-slate-400 mb-1">Âm thanh mẫu gốc</div>
              <audio controls src="${escapeHtml(v.ref_audio_url || '')}" class="w-full"></audio>
            </div>
            <div data-test-slot class="hidden">
              <div class="text-[10px] uppercase tracking-wider text-emerald-500 mb-1">Kết quả VieNeu đọc thử</div>
              <audio controls class="w-full"></audio>
            </div>
          </div>
        `;

        row.querySelector('[data-vaction="use"]').addEventListener('click', () => {
          $('global-voice').value = v.id;
          saveDraftToLocal();
          closeVoiceModal();
          showToast(`Đã chọn "${v.id}" làm giọng mặc định!`, 'success');
        });

        const testBtn = row.querySelector('[data-vaction="test"]');
        testBtn.addEventListener('click', async () => {
          const origText = testBtn.textContent;
          testBtn.disabled = true;
          testBtn.textContent = 'Đang đọc...';
          try {
            const res = await fetch('/api/preview-segment', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                text: 'Xin chào, đây là giọng đọc thử nghiệm vừa được nạp trực tiếp vào VieNeu Studio mà không cần khởi động lại hệ thống.',
                voice: v.id,
                temperature: 0.8,
                silence_p: 0.25,
                crossfade_p: 0.05,
                clean_markdown: true,
              }),
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || 'Lỗi thử giọng');
            const slot = row.querySelector('[data-test-slot]');
            slot.classList.remove('hidden');
            const player = slot.querySelector('audio');
            player.src = data.audio_url;
            player.play().catch(() => {});
            showToast(`Đã đọc thử giọng "${v.id}" (${data.elapsed}s)`, 'success');
          } catch (err) {
            showToast(err.message, 'error');
          } finally {
            testBtn.disabled = false;
            testBtn.textContent = origText;
          }
        });

        row.querySelector('[data-vaction="delete"]').addEventListener('click', async () => {
          const ok = await showConfirm(`Xóa giọng "${v.id}"?`, 'Giọng này sẽ bị gỡ khỏi danh sách và xóa file mẫu trong phiên hiện tại.');
          if (!ok) return;
          try {
            const res = await fetch('/api/voices/remove', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ voice_id: v.id }),
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || 'Không thể xóa giọng');
            state.voices = data.voices || [];
            refreshVoiceDropdowns();
            showToast(`Đã xóa giọng "${v.id}".`, 'info');
          } catch (err) {
            showToast(err.message, 'error');
          }
        });

        listEl.appendChild(row);
      });
    }

    function openVoiceModal() {
      renderCustomVoicesModalList();
      $('voice-modal').classList.remove('hidden');
      $('voice-modal').classList.add('flex');
    }

    function closeVoiceModal() {
      $('voice-modal').classList.add('hidden');
      $('voice-modal').classList.remove('flex');
    }

    function readFileAsBase64(file) {
      return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || ''));
        reader.onerror = () => reject(new Error('Không thể đọc file từ máy tính.'));
        reader.readAsDataURL(file);
      });
    }

    function escapeHtml(str) {
      return String(str || '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
    }

    function saveDraftToLocal() {
      try {
        localStorage.setItem('vieneu_studio_draft_v1', JSON.stringify({
          mode: state.mode,
          project_name: $('project-name').value,
          default_voice: $('global-voice').value,
          full_text: $('full-textarea').value,
          full_temp: $('full-temp').value,
          full_pause: $('full-pause').value,
          segments: state.segments.map(({ previewUrl, previewMeta, ...rest }) => rest),
        }));
      } catch (_) {}
    }

    // =========================================================================
    // QUẢN LÝ CHẾ ĐỘ & THẺ CHIA ĐOẠN
    // =========================================================================
    function setMode(mode) {
      state.mode = mode;
      const isFull = mode === 'full';
      $('panel-full').classList.toggle('hidden', !isFull);
      $('panel-segments').classList.toggle('hidden', isFull);

      const activeCls = ['bg-white', 'dark:bg-indigo-600', 'text-indigo-700', 'dark:text-white', 'shadow-sm'];
      const idleCls = ['text-slate-600', 'dark:text-slate-400', 'hover:text-slate-900', 'dark:hover:text-white'];

      for (const c of activeCls) {
        $('tab-full').classList.toggle(c, isFull);
        $('tab-segments').classList.toggle(c, !isFull);
      }
      for (const c of idleCls) {
        $('tab-full').classList.toggle(c, !isFull);
        $('tab-segments').classList.toggle(c, isFull);
      }
      $('btn-render-label').textContent = isFull
        ? 'Tạo giọng đọc & Ghép file (.wav)'
        : `Render ${state.segments.length} đoạn & Ghép file (.wav)`;
      saveDraftToLocal();
    }

    function updateFullStats() {
      const txt = $('full-textarea').value;
      const paras = txt.trim() ? txt.trim().split(/\n\s*\n/).filter((x) => x.trim()).length : 0;
      $('full-char-count').textContent = txt.length.toLocaleString('vi-VN');
      $('full-para-count').textContent = paras;
      $('full-est-dur').textContent = '~' + formatDuration(estimateSeconds(txt));
      saveDraftToLocal();
    }

    function updateSegmentCountBadge() {
      $('seg-count-badge').textContent = state.segments.length;
      if (state.mode === 'segments') {
        $('btn-render-label').textContent = `Render ${state.segments.length} đoạn & Ghép file (.wav)`;
      }
    }

    function renderSegmentCards() {
      const container = $('segments-list');
      container.innerHTML = '';
      updateSegmentCountBadge();

      if (!state.segments.length) {
        container.innerHTML = `
          <div class="bg-white dark:bg-slate-900 border-2 border-dashed border-slate-200 dark:border-slate-800 rounded-2xl p-8 text-center">
            <p class="text-sm text-slate-500 dark:text-slate-400">Chưa có đoạn nào. Bấm <b>Thêm đoạn</b> hoặc <b>Tải kịch bản mẫu</b> ở trên.</p>
          </div>`;
        return;
      }

      state.segments.forEach((seg, idx) => {
        const card = document.createElement('div');
        card.className = 'bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-4 shadow-sm space-y-3 transition hover:border-indigo-400/50';
        card.innerHTML = `
          <!-- Header của đoạn -->
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div class="flex items-center gap-2 flex-1 min-w-[180px]">
              <span class="w-7 h-7 rounded-lg bg-indigo-500/15 text-indigo-600 dark:text-indigo-400 text-xs font-bold flex items-center justify-center shrink-0">${idx + 1}</span>
              <input data-field="name" type="text" value="${escapeHtml(seg.name)}" placeholder="Tên đoạn..." class="w-full max-w-[220px] rounded-lg bg-slate-50 dark:bg-slate-800/80 border border-slate-200 dark:border-slate-700 px-2.5 py-1 text-xs font-semibold focus:outline-none focus:ring-2 focus:ring-indigo-500" />
              <span class="text-[11px] text-slate-400 hidden sm:inline">${seg.text.length} ký tự (~${formatDuration(estimateSeconds(seg.text))})</span>
            </div>
            <div class="flex items-center gap-1">
              <button data-action="up" ${idx === 0 ? 'disabled' : ''} class="p-1.5 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-30 transition" title="Chuyển lên">
                <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M4.5 15.75l7.5-7.5 7.5 7.5" /></svg>
              </button>
              <button data-action="down" ${idx === state.segments.length - 1 ? 'disabled' : ''} class="p-1.5 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-30 transition" title="Chuyển xuống">
                <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M19.5 8.25l-7.5 7.5-7.5-7.5" /></svg>
              </button>
              <button data-action="dup" class="p-1.5 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800 transition" title="Nhân bản đoạn">
                <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M15.75 17.25v3.375c0 .621-.504 1.125-1.125 1.125h-9.75a1.125 1.125 0 01-1.125-1.125V7.875c0-.621.504-1.125 1.125-1.125H6.75a9.06 9.06 0 011.5.124m7.5 10.376h3.375c.621 0 1.125-.504 1.125-1.125V11.25c0-4.46-3.243-8.161-7.5-8.876a9.06 9.06 0 00-1.5-.124H9.375c-.621 0-1.125.504-1.125 1.125v3.5m7.5 10.375H9.375a1.125 1.125 0 01-1.125-1.125v-9.25m12 6.625v-1.875a3.375 3.375 0 00-3.375-3.375h-1.5a1.125 1.125 0 01-1.125-1.125v-1.5a3.375 3.375 0 00-3.375-3.375H9.75" /></svg>
              </button>
              <button data-action="delete" class="p-1.5 rounded-lg text-rose-500 hover:bg-rose-50 dark:hover:bg-rose-500/10 transition" title="Xóa đoạn">
                <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M14.74 9l-.346 9m-4.788 0L9.26 9m9.968-3.21c.342.052.682.107 1.022.166m-1.022-.165L18.16 19.673a2.25 2.25 0 01-2.244 2.077H8.084a2.25 2.25 0 01-2.244-2.077L4.772 5.79m14.456 0a48.108 48.108 0 00-3.478-.397m-12 .562c.34-.059.68-.114 1.022-.165m0 0a48.11 48.11 0 013.478-.397m7.5 0v-.916c0-1.18-.91-2.164-2.09-2.201a51.964 51.964 0 00-3.32 0c-1.18.037-2.09 1.022-2.09 2.201v.916m7.5 0a48.667 48.667 0 00-7.5 0" /></svg>
              </button>
            </div>
          </div>

          <!-- Thông số riêng của từng đoạn -->
          <div class="grid grid-cols-1 sm:grid-cols-12 gap-2.5 bg-slate-50 dark:bg-slate-950/60 p-2.5 rounded-xl border border-slate-200/60 dark:border-slate-800/80">
            <div class="sm:col-span-6">
              <label class="block text-[11px] text-slate-500 dark:text-slate-400 mb-1">Giọng riêng cho đoạn này</label>
              <select data-field="voice" class="w-full rounded-lg bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 px-2.5 py-1.5 text-xs focus:outline-none focus:ring-2 focus:ring-indigo-500">
                ${buildVoiceOptionsHtml(seg.voice, true)}
              </select>
            </div>
            <div class="sm:col-span-3">
              <label class="block text-[11px] text-slate-500 dark:text-slate-400 mb-1">Temp (0.1–1.5)</label>
              <input data-field="temp" type="number" step="0.05" min="0.1" max="1.5" value="${seg.temp}" class="w-full rounded-lg bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 px-2.5 py-1.5 text-xs focus:outline-none focus:ring-2 focus:ring-indigo-500" />
            </div>
            <div class="sm:col-span-3">
              <label class="block text-[11px] text-slate-500 dark:text-slate-400 mb-1">Nghỉ cuối (giây)</label>
              <input data-field="pause" type="number" step="0.1" min="0" max="10" value="${seg.pause}" class="w-full rounded-lg bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 px-2.5 py-1.5 text-xs focus:outline-none focus:ring-2 focus:ring-indigo-500" />
            </div>
          </div>

          <!-- Ô nhập text của đoạn -->
          <textarea data-field="text" rows="4" placeholder="Nhập lời thoại cho đoạn này..." class="w-full rounded-xl bg-slate-50 dark:bg-slate-950/70 border border-slate-300 dark:border-slate-700 p-3 text-sm leading-relaxed focus:outline-none focus:ring-2 focus:ring-indigo-500 resize-y">${escapeHtml(seg.text)}</textarea>

          <!-- Chèn thẻ nhanh + Nút Nghe thử riêng đoạn này -->
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div class="flex flex-wrap items-center gap-1.5">
              <span class="text-[11px] text-slate-400 mr-0.5">Chèn nhanh:</span>
              ${['... ', '[cười] ', '[thở dài] ', '[hắng giọng] '].map(tag =>
                `<button data-insert="${tag}" class="px-2 py-1 rounded-lg text-[11px] font-medium bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-600 dark:text-slate-300 transition">${tag.trim()}</button>`
              ).join('')}
            </div>

            <button data-action="preview" class="px-3 py-1.5 rounded-xl text-xs font-semibold bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30 transition flex items-center gap-1.5">
              <svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M5.25 5.653c0-.856.917-1.398 1.667-.986l11.54 6.348a1.125 1.125 0 010 1.971l-11.54 6.347a1.125 1.125 0 01-1.667-.985V5.653z" /></svg>
              <span>Nghe thử đoạn này</span>
            </button>
          </div>

          <!-- Trình phát preview riêng của đoạn (nếu đã test) -->
          ${seg.previewUrl ? `
            <div class="pt-2 border-t border-slate-100 dark:border-slate-800 flex flex-col sm:flex-row sm:items-center gap-2">
              <audio controls src="${seg.previewUrl}" class="w-full sm:flex-1"></audio>
              <span class="text-[11px] text-slate-500 dark:text-slate-400 shrink-0">${escapeHtml(seg.previewMeta || '')}</span>
            </div>` : ''}
        `;

        // Gán sự kiện thay đổi dữ liệu trong thẻ
        const textarea = card.querySelector('textarea[data-field="text"]');
        card.querySelectorAll('[data-field]').forEach((el) => {
          el.addEventListener('input', (e) => {
            const field = e.target.dataset.field;
            if (field === 'temp' || field === 'pause') {
              seg[field] = parseFloat(e.target.value) || 0;
            } else {
              seg[field] = e.target.value;
            }
            saveDraftToLocal();
          });
        });

        // Chèn tag ngay vị trí con trỏ
        card.querySelectorAll('[data-insert]').forEach((btn) => {
          btn.addEventListener('click', () => {
            const tag = btn.dataset.insert;
            const start = textarea.selectionStart ?? textarea.value.length;
            const end = textarea.selectionEnd ?? textarea.value.length;
            textarea.value = textarea.value.slice(0, start) + tag + textarea.value.slice(end);
            seg.text = textarea.value;
            textarea.focus();
            textarea.selectionStart = textarea.selectionEnd = start + tag.length;
            saveDraftToLocal();
          });
        });

        // Các nút hành động trên thẻ
        card.querySelector('[data-action="up"]').addEventListener('click', () => {
          if (idx > 0) {
            [state.segments[idx - 1], state.segments[idx]] = [state.segments[idx], state.segments[idx - 1]];
            renderSegmentCards();
            saveDraftToLocal();
          }
        });
        card.querySelector('[data-action="down"]').addEventListener('click', () => {
          if (idx < state.segments.length - 1) {
            [state.segments[idx], state.segments[idx + 1]] = [state.segments[idx + 1], state.segments[idx]];
            renderSegmentCards();
            saveDraftToLocal();
          }
        });
        card.querySelector('[data-action="dup"]').addEventListener('click', () => {
          const clone = { ...seg, id: uid(), name: seg.name + '_copy', previewUrl: null, previewMeta: null };
          state.segments.splice(idx + 1, 0, clone);
          renderSegmentCards();
          saveDraftToLocal();
        });
        card.querySelector('[data-action="delete"]').addEventListener('click', () => {
          state.segments.splice(idx, 1);
          renderSegmentCards();
          saveDraftToLocal();
        });

        // Nghe thử riêng 1 đoạn
        const previewBtn = card.querySelector('[data-action="preview"]');
        previewBtn.addEventListener('click', async () => {
          if (!seg.text.trim()) {
            showToast('Đoạn này chưa có văn bản để đọc thử.', 'warning');
            return;
          }
          const origHtml = previewBtn.innerHTML;
          previewBtn.disabled = true;
          previewBtn.innerHTML = `<span class="animate-pulse">Đang sinh giọng...</span>`;
          try {
            const res = await fetch('/api/preview-segment', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                text: seg.text,
                voice: seg.voice || $('global-voice').value,
                temperature: seg.temp,
                silence_p: parseFloat($('silence-p').value) || 0.25,
                crossfade_p: parseFloat($('crossfade-p').value) || 0.05,
                top_p: parseFloat($('top-p').value) || 0.95,
                repetition_penalty: parseFloat($('rep-penalty').value) || 1.1,
                clean_markdown: $('clean-markdown').checked,
              }),
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || 'Lỗi không xác định');
            seg.previewUrl = data.audio_url;
            seg.previewMeta = `${data.duration}s audio · sinh trong ${data.elapsed}s`;
            renderSegmentCards();
            showToast(`Đã xong bản nghe thử đoạn #${idx + 1} (${data.elapsed}s)`, 'success');
          } catch (err) {
            showToast(err.message, 'error');
            previewBtn.disabled = false;
            previewBtn.innerHTML = origHtml;
          }
        });

        container.appendChild(card);
      });
    }

    // =========================================================================
    // RENDER TOÀN BỘ & THEO DÕI TIẾN ĐỘ (ASYNC JOB POLLING)
    // =========================================================================
    async function triggerRenderAll() {
      if (state.isRendering) return;

      const payload = {
        mode: state.mode,
        project_name: $('project-name').value.trim() || 'vieneu_project',
        default_voice: $('global-voice').value,
        silence_p: parseFloat($('silence-p').value) || 0.25,
        crossfade_p: parseFloat($('crossfade-p').value) || 0.05,
        top_p: parseFloat($('top-p').value) || 0.95,
        repetition_penalty: parseFloat($('rep-penalty').value) || 1.1,
        clean_markdown: $('clean-markdown').checked,
        full_text: $('full-textarea').value,
        full_temp: parseFloat($('full-temp').value) || 0.8,
        auto_split_paragraphs: $('auto-split-para').checked,
        paragraph_pause: parseFloat($('full-pause').value) || 0.7,
        segments: state.segments.map((s) => ({
          id: s.id,
          name: s.name,
          text: s.text,
          voice: s.voice,
          temp: s.temp,
          pause: s.pause,
        })),
      };

      state.isRendering = true;
      $('btn-render-all').disabled = true;
      $('progress-box').classList.remove('hidden');
      $('empty-result').classList.add('hidden');
      $('job-status-pill').textContent = 'Đang xử lý...';
      $('job-status-pill').className = 'px-2.5 py-0.5 text-xs font-semibold rounded-full bg-indigo-500/20 text-indigo-600 dark:text-indigo-300 animate-pulse';

      try {
        const res = await fetch('/api/render', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Không thể khởi chạy render.');

        state.activeJobId = data.job_id;
        pollJobStatus(data.job_id);
      } catch (err) {
        showToast(err.message, 'error');
        resetRenderUI(false);
      }
    }

    function pollJobStatus(jobId) {
      if (state.pollTimer) clearInterval(state.pollTimer);

      const check = async () => {
        try {
          const res = await fetch(`/api/jobs/${jobId}`);
          if (!res.ok) throw new Error('Mất kết nối trạng thái render.');
          const job = await res.json();

          const pct = job.total > 0 ? Math.round((job.completed / job.total) * 100) : 0;
          $('progress-bar').style.width = `${Math.max(pct, job.status === 'running' ? 6 : 100)}%`;
          $('progress-pct').textContent = `${pct}%`;
          $('progress-step').textContent = `${job.completed} / ${job.total} đoạn`;
          $('progress-elapsed').textContent = `${job.elapsed.toFixed(1)}s`;
          $('progress-text').textContent = job.status === 'done'
            ? 'Hoàn tất ghép file!'
            : `Đang đọc: ${job.current_name}`;

          if (job.status === 'done') {
            clearInterval(state.pollTimer);
            renderFinalResults(job);
            resetRenderUI(true);
            showToast(`Hoàn tất ${job.total_audio_duration}s audio chỉ trong ${job.elapsed}s!`, 'success');
          } else if (job.status === 'error') {
            clearInterval(state.pollTimer);
            showToast(`Lỗi render: ${job.error}`, 'error');
            resetRenderUI(false);
          }
        } catch (err) {
          clearInterval(state.pollTimer);
          showToast(err.message, 'error');
          resetRenderUI(false);
        }
      };

      check();
      state.pollTimer = setInterval(check, 700);
    }

    function resetRenderUI(success) {
      state.isRendering = false;
      $('btn-render-all').disabled = false;
      if (success) {
        $('job-status-pill').textContent = 'Hoàn tất';
        $('job-status-pill').className = 'px-2.5 py-0.5 text-xs font-semibold rounded-full bg-emerald-500/20 text-emerald-600 dark:text-emerald-400';
      } else {
        $('progress-box').classList.add('hidden');
        $('job-status-pill').textContent = 'Lỗi';
        $('job-status-pill').className = 'px-2.5 py-0.5 text-xs font-semibold rounded-full bg-rose-500/20 text-rose-600 dark:text-rose-400';
      }
    }

    function renderFinalResults(job) {
      $('result-box').classList.remove('hidden');
      $('empty-result').classList.add('hidden');

      const speed = job.elapsed > 0 ? (job.total_audio_duration / job.elapsed).toFixed(1) : '—';
      $('result-stats').textContent = `${formatDuration(job.total_audio_duration)} · xử lý ${job.elapsed}s (${speed}x)`;

      $('full-audio-player').src = job.full_audio_url;
      $('btn-download-wav').href = job.full_audio_url;
      $('btn-download-wav').setAttribute('download', job.full_filename);
      $('btn-download-zip').href = job.zip_url;
      $('btn-download-zip').setAttribute('download', job.zip_filename);

      const list = $('segment-results-list');
      list.innerHTML = '';
      (job.segments || []).forEach((s) => {
        const row = document.createElement('div');
        row.className = 'p-3 rounded-xl bg-slate-50 dark:bg-slate-950/60 border border-slate-200/80 dark:border-slate-800 space-y-2';
        row.innerHTML = `
          <div class="flex items-center justify-between gap-2 text-xs">
            <div class="truncate">
              <span class="font-semibold text-slate-800 dark:text-slate-200">${escapeHtml(s.name)}</span>
              <span class="text-slate-400 ml-1">· ${escapeHtml(s.voice)} · T=${s.temp}</span>
            </div>
            <div class="flex items-center gap-2 shrink-0">
              <span class="text-[11px] text-slate-400">${s.duration}s</span>
              <a href="${s.audio_url}" download="${escapeHtml(s.filename)}" class="text-indigo-600 dark:text-indigo-400 hover:underline font-medium">Tải</a>
            </div>
          </div>
          <audio controls src="${s.audio_url}" class="w-full"></audio>
        `;
        list.appendChild(row);
      });
    }

    // =========================================================================
    // KHỞI TẠO & GÁN SỰ KIỆN
    // =========================================================================
    async function init() {
      // Khôi phục theme
      if (localStorage.getItem('vieneu_theme') === 'light') {
        document.documentElement.classList.remove('dark');
      }

      try {
        const res = await fetch('/api/info');
        const info = await res.json();
        state.voices = info.voices || [];
        state.defaultVoice = info.default_voice || '';
        state.sampleSegments = info.sample_segments || [];

        $('device-badge').textContent = `Thiết bị: ${info.device} · ${state.voices.length} giọng preset`;
        $('global-voice').innerHTML = buildVoiceOptionsHtml(state.defaultVoice, false);
        updateCustomVoiceBadge();

        // Khôi phục bản nháp lưu gần nhất (nếu có)
        const savedRaw = localStorage.getItem('vieneu_studio_draft_v1');
        if (savedRaw) {
          const saved = JSON.parse(savedRaw);
          if (saved.project_name) $('project-name').value = saved.project_name;
          if (saved.default_voice && state.voices.some(v => v.id === saved.default_voice)) {
            $('global-voice').value = saved.default_voice;
          }
          if (saved.full_text) $('full-textarea').value = saved.full_text;
          if (saved.full_temp) {
            $('full-temp').value = saved.full_temp;
            $('full-temp-val').textContent = Number(saved.full_temp).toFixed(2);
          }
          if (saved.full_pause) {
            $('full-pause').value = saved.full_pause;
            $('full-pause-val').textContent = Number(saved.full_pause).toFixed(2) + 's';
          }
          if (Array.isArray(saved.segments) && saved.segments.length) {
            state.segments = saved.segments;
          } else {
            state.segments = state.sampleSegments.map((s) => ({ ...s, id: uid() }));
          }
          renderSegmentCards();
          updateFullStats();
          setMode(saved.mode === 'segments' ? 'segments' : 'full');
        } else {
          state.segments = state.sampleSegments.map((s) => ({ ...s, id: uid() }));
          renderSegmentCards();
          updateFullStats();
          setMode('full');
        }
      } catch (err) {
        $('device-badge').textContent = 'Không thể kết nối Backend';
        showToast('Lỗi tải danh sách giọng từ server.', 'error');
      }
    }

    // Các nút giao diện
    $('btn-theme').addEventListener('click', () => {
      const isDark = document.documentElement.classList.toggle('dark');
      localStorage.setItem('vieneu_theme', isDark ? 'dark' : 'light');
    });

    // Sự kiện Modal nạp giọng mẫu trực tiếp
    $('btn-open-voice-modal').addEventListener('click', openVoiceModal);
    $('btn-quick-add-voice').addEventListener('click', openVoiceModal);
    $('btn-close-voice-modal').addEventListener('click', closeVoiceModal);
    $('voice-modal').addEventListener('click', (e) => {
      if (e.target === $('voice-modal')) closeVoiceModal();
    });

    let _localPreviewObjUrl = null;
    $('new-voice-file').addEventListener('change', (e) => {
      const file = e.target.files?.[0];
      if (!file) {
        $('new-voice-preview-wrap').classList.add('hidden');
        return;
      }
      if (!$('new-voice-name').value.trim()) {
        $('new-voice-name').value = file.name.replace(/\.[^/.]+$/, '').slice(0, 40);
      }
      if (_localPreviewObjUrl) URL.revokeObjectURL(_localPreviewObjUrl);
      _localPreviewObjUrl = URL.createObjectURL(file);
      $('new-voice-preview-audio').src = _localPreviewObjUrl;
      $('new-voice-preview-wrap').classList.remove('hidden');
    });

    $('btn-submit-new-voice').addEventListener('click', async () => {
      const file = $('new-voice-file').files?.[0];
      const name = $('new-voice-name').value.trim();
      const label = $('new-voice-label').value.trim();
      const denoise = $('new-voice-denoise').checked;

      if (!name) {
        showToast('Hãy đặt tên cho giọng mẫu trước khi nạp.', 'warning');
        return;
      }
      if (!file) {
        showToast('Hãy chọn 1 file âm thanh mẫu (.wav / .mp3 / .m4a...).', 'warning');
        return;
      }

      const btn = $('btn-submit-new-voice');
      btn.disabled = true;
      $('btn-submit-voice-text').textContent = 'Đang trích xuất giọng...';

      try {
        const audio_b64 = await readFileAsBase64(file);
        const res = await fetch('/api/voices/add', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            name,
            filename: file.name,
            audio_b64,
            denoise,
            label,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Lỗi khi nạp giọng mẫu.');

        state.voices = data.voices || [];
        refreshVoiceDropdowns(data.voice?.id);

        // Xóa trắng form để tiện nạp tiếp giọng khác
        $('new-voice-name').value = '';
        $('new-voice-label').value = '';
        $('new-voice-file').value = '';
        $('new-voice-preview-wrap').classList.add('hidden');
        showToast(`Đã nạp giọng "${data.voice.id}" thành công trong ${data.elapsed}s!`, 'success');
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        btn.disabled = false;
        $('btn-submit-voice-text').textContent = 'Nạp giọng ngay';
      }
    });

    $('btn-export-voice-pack').addEventListener('click', () => {
      const count = state.voices.filter((v) => v.is_custom || v.region === 'Custom').length;
      if (!count) {
        showToast('Chưa có giọng tự nạp nào để tải gói ZIP.', 'warning');
        return;
      }
      window.location.href = '/api/voices/export-pack';
    });

    $('btn-import-voice-pack').addEventListener('click', () => $('voice-pack-input').click());
    $('voice-pack-input').addEventListener('change', async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      showToast('Đang giải nén & nạp toàn bộ giọng từ gói ZIP...', 'info');
      try {
        const zip_b64 = await readFileAsBase64(file);
        const res = await fetch('/api/voices/import-pack', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ zip_b64 }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Không thể nhập gói giọng.');
        state.voices = data.voices || [];
        refreshVoiceDropdowns(data.imported?.[0] || null);
        showToast(`Đã khôi phục ${data.count} giọng từ gói ZIP!`, 'success');
      } catch (err) {
        showToast(err.message, 'error');
      }
      e.target.value = '';
    });

    $('toggle-advanced').addEventListener('click', () => {
      $('advanced-panel').classList.toggle('hidden');
      $('adv-chevron').classList.toggle('rotate-180');
    });

    $('tab-full').addEventListener('click', () => setMode('full'));
    $('tab-segments').addEventListener('click', () => setMode('segments'));

    $('full-textarea').addEventListener('input', updateFullStats);
    $('global-voice').addEventListener('change', saveDraftToLocal);
    $('project-name').addEventListener('input', saveDraftToLocal);

    $('full-temp').addEventListener('input', (e) => {
      $('full-temp-val').textContent = Number(e.target.value).toFixed(2);
      saveDraftToLocal();
    });
    $('full-pause').addEventListener('input', (e) => {
      $('full-pause-val').textContent = Number(e.target.value).toFixed(2) + 's';
      saveDraftToLocal();
    });

    $('btn-clear-full').addEventListener('click', async () => {
      if (!$('full-textarea').value.trim()) return;
      const ok = await showConfirm('Xóa toàn bộ văn bản?', 'Nội dung trong ô Dán toàn bộ sẽ bị xóa trống.');
      if (ok) {
        $('full-textarea').value = '';
        updateFullStats();
      }
    });

    // Tách nhanh từ Dán toàn bộ -> Chia đoạn chi tiết
    $('btn-split-to-segments').addEventListener('click', async () => {
      const raw = $('full-textarea').value.trim();
      if (!raw) {
        showToast('Hãy dán văn bản vào ô trước khi tách đoạn.', 'warning');
        return;
      }
      let blocks = raw.split(/\n\s*\n/).map((b) => b.trim()).filter(Boolean);
      if (blocks.length <= 1) {
        blocks = raw.split(/\n/).map((b) => b.trim()).filter(Boolean);
      }
      if (state.segments.length > 0) {
        const ok = await showConfirm(
          `Tách thành ${blocks.length} đoạn mới?`,
          'Danh sách các đoạn hiện tại trong tab Chia đoạn sẽ được thay thế bằng văn bản vừa tách.'
        );
        if (!ok) return;
      }
      const baseTemp = parseFloat($('full-temp').value) || 0.8;
      const basePause = parseFloat($('full-pause').value) || 0.7;
      state.segments = blocks.map((txt, i) => ({
        id: uid(),
        name: `${String(i + 1).padStart(2, '0')}_doan_${i + 1}`,
        voice: '',
        temp: baseTemp,
        pause: i === blocks.length - 1 ? 0.3 : basePause,
        text: txt,
      }));
      renderSegmentCards();
      setMode('segments');
      showToast(`Đã tách thành ${blocks.length} đoạn để tinh chỉnh chi tiết!`, 'success');
    });

    // Các nút trong tab Chia đoạn
    $('btn-add-segment').addEventListener('click', () => {
      const nextIdx = state.segments.length + 1;
      state.segments.push({
        id: uid(),
        name: `${String(nextIdx).padStart(2, '0')}_doan_${nextIdx}`,
        voice: '',
        temp: 0.8,
        pause: 0.7,
        text: '',
      });
      renderSegmentCards();
      saveDraftToLocal();
    });

    $('btn-load-sample').addEventListener('click', async () => {
      const ok = await showConfirm('Nạp kịch bản mẫu?', 'Thao tác này sẽ thay thế danh sách đoạn hiện tại bằng 3 đoạn mẫu.');
      if (!ok) return;
      state.segments = state.sampleSegments.map((s) => ({ ...s, id: uid() }));
      renderSegmentCards();
      saveDraftToLocal();
      showToast('Đã nạp kịch bản mẫu!', 'success');
    });

    $('btn-sync-voice').addEventListener('click', () => {
      state.segments.forEach((s) => { s.voice = ''; });
      renderSegmentCards();
      saveDraftToLocal();
      showToast('Đã đồng bộ tất cả đoạn về giọng mặc định.', 'info');
    });

    $('btn-clear-segments').addEventListener('click', async () => {
      if (!state.segments.length) return;
      const ok = await showConfirm('Xóa toàn bộ các đoạn?', 'Hành động này không thể hoàn tác nếu bạn chưa xuất file JSON.');
      if (ok) {
        state.segments = [];
        renderSegmentCards();
        saveDraftToLocal();
      }
    });

    // Xuất / Nhập dự án JSON
    $('btn-export-json').addEventListener('click', () => {
      const data = {
        project_name: $('project-name').value.trim() || 'vieneu_project',
        default_voice: $('global-voice').value,
        silence_p: parseFloat($('silence-p').value) || 0.25,
        crossfade_p: parseFloat($('crossfade-p').value) || 0.05,
        mode: state.mode,
        full_text: $('full-textarea').value,
        segments: state.segments.map(({ previewUrl, previewMeta, ...rest }) => rest),
      };
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${data.project_name}_script.json`;
      a.click();
      URL.revokeObjectURL(url);
      showToast('Đã tải xuống file kịch bản JSON.', 'success');
    });

    $('btn-import-json').addEventListener('click', () => $('json-file-input').click());
    $('json-file-input').addEventListener('change', (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const parsed = JSON.parse(reader.result);
          if (parsed.project_name) $('project-name').value = parsed.project_name;
          if (parsed.default_voice && state.voices.some(v => v.id === parsed.default_voice)) {
            $('global-voice').value = parsed.default_voice;
          }
          if (parsed.silence_p !== undefined) $('silence-p').value = parsed.silence_p;
          if (parsed.crossfade_p !== undefined) $('crossfade-p').value = parsed.crossfade_p;
          if (parsed.full_text) $('full-textarea').value = parsed.full_text;
          if (Array.isArray(parsed.segments)) {
            state.segments = parsed.segments.map((s, i) => ({
              id: s.id || uid(),
              name: s.name || `${String(i + 1).padStart(2, '0')}_doan_${i + 1}`,
              voice: s.voice || '',
              temp: Number(s.temp ?? 0.8),
              pause: Number(s.pause ?? 0.7),
              text: String(s.text || ''),
            }));
          }
          renderSegmentCards();
          updateFullStats();
          if (parsed.mode === 'segments' || (Array.isArray(parsed.segments) && parsed.segments.length)) {
            setMode('segments');
          }
          showToast('Đã nhập kịch bản JSON thành công!', 'success');
        } catch (err) {
          showToast('File JSON không đúng định dạng.', 'error');
        }
      };
      reader.readAsText(file, 'utf-8');
      e.target.value = '';
    });

    $('btn-render-all').addEventListener('click', triggerRenderAll);

    init();
  </script>
</body>
</html>
"""


# ==============================================================================
# KHỞI CHẠY SERVER (HỖ TRỢ CẢ CLI LẪN GỌI TRỰC TIẾP TRONG NOTEBOOK)
# ==============================================================================
def _print_banner(port: int, tunnel_url: Optional[str], provider: str = "cloudflare") -> None:
    print("\n" + "=" * 68)
    print("🎙️  VIENEU-TTS STUDIO ĐÃ SẴN SÀNG!")
    print(f"🏠  Local URL : http://127.0.0.1:{port}")
    if tunnel_url:
        print(f"🌍  Public URL: {tunnel_url}  (via {provider})")
        if "trycloudflare.com" in tunnel_url:
            print("💡  Mẹo nếu báo NXDOMAIN tại VN: bật Secure DNS (1.1.1.1) trên Chrome/Edge")
            print("    hoặc chạy lại với tunnel_provider='pinggy' / 'localhost.run'.")
    print("=" * 68 + "\n", flush=True)

    # Hiển thị nút bấm trực tiếp nếu đang chạy trong Kaggle / Jupyter Notebook
    try:
        from IPython.display import HTML, display
        if tunnel_url:
            display(
                HTML(
                    f'<div style="padding:14px 18px;border-radius:12px;background:#1e1b4b;color:#fff;'
                    f'border:1px solid #4f46e5;font-family:sans-serif;margin:8px 0;">'
                    f'<div style="font-size:13px;opacity:0.85;">VieNeu-TTS Studio đang chạy ({provider}):</div>'
                    f'<a href="{tunnel_url}" target="_blank" style="display:inline-block;margin-top:6px;'
                    f'font-size:16px;font-weight:700;color:#34d399;text-decoration:underline;">{tunnel_url}</a>'
                    f'</div>'
                )
            )
    except Exception:
        pass


def launch(
    tts: Any = None,
    backend: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = 7860,
    tunnel: bool = True,
    tunnel_provider: str = "cloudflare",
    ngrok_token: Optional[str] = None,
    output_dir: Optional[str] = None,
    voices_dir: Optional[str] = None,
    blocking: bool = False,
) -> Dict[str, Any]:
    """
    Khởi động server từ bên trong Kaggle/Jupyter Notebook mà không bị xung đột event loop.
    Truyền biến `tts` đã load sẵn (nếu có) để bỏ qua bước tải lại model.
    tunnel_provider: "cloudflare" | "pinggy" | "localhost.run" | "ngrok"
    voices_dir: thư mục chứa sẵn các file giọng mẫu (.wav/.mp3...) để tự động nạp khi khởi động.
    """
    import uvicorn

    out_path = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    custom_voices_path = Path(voices_dir) if voices_dir else (out_path / "custom_voices")
    engine = VieNeuEngine(
        tts_instance=tts,
        backend=backend,
        custom_voices_dir=custom_voices_path,
    )
    app = create_app(engine=engine, output_dir=out_path)

    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    time.sleep(1.5)

    tunnel_url = (
        start_tunnel(tunnel_provider, port, ngrok_token=ngrok_token)
        if tunnel
        else None
    )
    _print_banner(port, tunnel_url, provider=tunnel_provider)

    if blocking:
        try:
            while thread.is_alive():
                time.sleep(1.0)
        except KeyboardInterrupt:
            server.should_exit = True
            _cleanup_tunnels()

    return {
        "local_url": f"http://127.0.0.1:{port}",
        "public_url": tunnel_url,
        "provider": tunnel_provider,
        "server": server,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="VieNeu-TTS Studio Web UI + Public Tunnel")
    parser.add_argument("--host", default="127.0.0.1", help="Host lắng nghe (mặc định: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Cổng web (mặc định: 7860)")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "pytorch", "onnx"],
        help="Chọn backend suy luận (auto / pytorch / onnx)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Thư mục lưu file âm thanh đầu ra",
    )
    parser.add_argument(
        "--voices-dir",
        default=None,
        help="Thư mục chứa sẵn file giọng mẫu (.wav/.mp3...) hoặc manifest.json để tự động nạp lúc khởi động",
    )
    parser.add_argument(
        "--tunnel",
        dest="tunnel",
        action="store_true",
        default=True,
        help="Mở tunnel công khai (mặc định bật)",
    )
    parser.add_argument(
        "--no-tunnel",
        dest="tunnel",
        action="store_false",
        help="Tắt tunnel (dùng khi chạy nội bộ trên máy cá nhân)",
    )
    parser.add_argument(
        "--tunnel-provider",
        default="cloudflare",
        choices=["cloudflare", "pinggy", "localhost.run", "ngrok"],
        help="Chọn kênh tunnel: cloudflare (mặc định), pinggy, localhost.run hoặc ngrok",
    )
    parser.add_argument(
        "--ngrok-token",
        default=None,
        help="Authtoken của ngrok (nếu chọn --tunnel-provider ngrok)",
    )
    args = parser.parse_args()

    launch(
        backend=None if args.backend == "auto" else args.backend,
        host=args.host,
        port=args.port,
        tunnel=args.tunnel,
        tunnel_provider=args.tunnel_provider,
        ngrok_token=args.ngrok_token,
        output_dir=args.output_dir,
        voices_dir=args.voices_dir,
        blocking=True,
    )


if __name__ == "__main__":
    main()