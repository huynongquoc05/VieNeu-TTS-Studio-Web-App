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
import inspect
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

# ==============================================================================
# CẤU HÌNH MẶC ĐỊNH
# ==============================================================================
SAMPLE_RATE = 48000
DEFAULT_OUTPUT_DIR = Path(
    "/kaggle/working/vieneu_studio_outputs"
    if os.path.exists("/kaggle/working")
    else "./vieneu_studio_outputs"
)

# Kịch bản mẫu sẵn (để test nhanh giao diện Chia đoạn ngay sau khi bật web)
SAMPLE_SEGMENTS = [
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
        "name": "02_cao_trao_tieu_phong",
        "voice": "",
        "temp": 0.85,
        "pause": 0.9,
        "text": (
            "Bằng chứng thuyết phục nhất mà Kim Dung để lại... chính Tiêu Phong đã phải ngầm thừa nhận "
            "nội lực của Đoàn Dự vượt qua cả mình! Ông tự nhẩm tính: chạy mười mấy dặm thì ông thắng, "
            "ba bốn mươi dặm thì khó nói, còn kéo dài đến sáu mươi dặm... người thua chắc chắn là Tiêu Phong!"
        ),
    },
    {
        "name": "03_ket_outro",
        "voice": "",
        "temp": 0.8,
        "pause": 0.3,
        "text": (
            "Còn bạn, bạn nghĩ sao về màn so kè này? Hãy để lại quan điểm ở phần bình luận bên dưới "
            "để chúng ta cùng bàn luận nhé!"
        ),
    },
]


# ==============================================================================
# XỬ LÝ VĂN BẢN & ENGINE VIENEU-TTS
# ==============================================================================
def clean_markdown_text(text: str) -> str:
    """Loại bỏ ký tự định dạng Markdown phổ biến mà vẫn giữ nguyên thẻ cảm xúc [cười], [thở dài]..."""
    lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        # Bỏ dòng kẻ ngang Markdown (---, ===, ***)
        if re.fullmatch(r"[-=*_]{3,}", line):
            continue
        # Bỏ tiêu đề (#, ##, ###)
        line = re.sub(r"^#{1,6}\s+", "", line)
        # Bỏ dấu đầu dòng (- , * , • )
        line = re.sub(r"^[-*•]\s+", "", line)
        # Bỏ in đậm / in nghiêng / inline code (**text**, __text__, `text`)
        line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
        line = re.sub(r"__(.*?)__", r"\1", line)
        line = re.sub(r"`(.*?)`", r"\1", line)
        # Xóa dấu * lẻ còn sót
        line = line.replace("*", "")
        line = re.sub(r"\s+", " ", line).strip()
        lines.append(line)
    # Giữ nguyên cấu trúc dòng trống để hỗ trợ tách đoạn
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def split_text_to_paragraphs(text: str) -> List[str]:
    """Tách văn bản dài thành các đoạn theo dòng trống (hoặc theo từng dòng nếu không có dòng trống)."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]
    if len(blocks) <= 1:
        blocks = [line.strip() for line in text.splitlines() if line.strip()]
    return blocks


def sanitize_filename(name: str, fallback: str = "segment") -> str:
    """Chuẩn hóa tên file an toàn cho mọi hệ điều hành."""
    safe = re.sub(r"[^\w\-]+", "_", name.strip(), flags=re.UNICODE).strip("_")
    return safe[:60] if safe else fallback


class VieNeuEngine:
    """Quản lý mô hình VieNeu-TTS an toàn luồng (thread-safe) cho Web API."""

    def __init__(self, tts_instance: Any = None, backend: Optional[str] = None):
        self._lock = threading.Lock()
        self.backend = backend or "auto"
        self.tts = tts_instance
        self._infer_params: Optional[set] = None

        if self.tts is None:
            self._load_model()
        else:
            self._inspect_infer()

    def _load_model(self) -> None:
        from vieneu import Vieneu

        print(f"⏳ Đang khởi tạo VieNeu-TTS v3 Turbo (backend={self.backend})...")
        t0 = time.time()
        kwargs: Dict[str, Any] = {}
        if self.backend and self.backend != "auto":
            kwargs["backend"] = self.backend
        self.tts = Vieneu(**kwargs)
        self._inspect_infer()
        print(f"✅ Đã nạp xong VieNeu-TTS sau {time.time() - t0:.2f}s")

    def _inspect_infer(self) -> None:
        """Kiểm tra danh sách tham số mà phiên bản SDK vieneu hiện tại hỗ trợ."""
        try:
            sig = inspect.signature(self.tts.infer)
            self._infer_params = set(sig.parameters.keys())
        except Exception:
            self._infer_params = None

    def get_device_info(self) -> str:
        try:
            import torch
            if torch.cuda.is_available() and self.backend != "onnx":
                return f"CUDA ({torch.cuda.get_device_name(0)})"
        except Exception:
            pass
        return f"CPU ({self.backend})"

    def list_voices(self) -> List[Dict[str, str]]:
        """Lấy danh sách giọng preset chuẩn (xử lý an toàn tuple (label, voice_id) của VieNeu SDK)."""
        raw_voices = self.tts.list_preset_voices()
        preset_keys = set(getattr(self.tts, "_preset_voices", {}).keys())
        voices: List[Dict[str, str]] = []

        for item in raw_voices:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                first, second = str(item[0]), str(item[1])
                # Đảm bảo voice_id khớp đúng khóa trong _preset_voices nếu có
                if preset_keys and first in preset_keys and second not in preset_keys:
                    voice_id, label = first, second
                else:
                    label, voice_id = first, second
            elif isinstance(item, dict):
                voice_id = str(item.get("id") or item.get("name") or "")
                label = str(item.get("label") or voice_id)
            else:
                voice_id = label = str(item)

            # Phân loại nhanh nhãn hiển thị (featured / miền)
            featured = "⭐" in label
            region = "Khác"
            if "Bắc" in label:
                region = "Bắc"
            elif "Trung" in label:
                region = "Trung"
            elif "Nam" in label:
                region = "Nam"

            voices.append({
                "id": voice_id,
                "label": label,
                "region": region,
                "featured": "1" if featured else "0",
            })

        return voices

    def synthesize(
        self,
        text: str,
        voice: str,
        temperature: float = 0.8,
        silence_p: float = 0.25,
        crossfade_p: float = 0.05,
        top_p: float = 0.95,
        repetition_penalty: float = 1.1,
        max_chars: int = 256,
    ) -> np.ndarray:
        """Sinh audio 48kHz cho 1 đoạn văn bản với khóa đồng bộ tránh xung đột GPU."""
        candidate_kwargs: Dict[str, Any] = {
            "text": text,
            "voice": voice,
            "temperature": float(temperature),
            "silence_p": float(silence_p),
            "crossfade_p": float(crossfade_p),
            "top_p": float(top_p),
            "repetition_penalty": float(repetition_penalty),
            "max_chars": int(max_chars),
        }

        # Lọc các tham số hợp lệ theo phiên bản SDK hiện có
        if self._infer_params is not None and "kwargs" not in self._infer_params:
            call_kwargs = {
                k: v for k, v in candidate_kwargs.items() if k in self._infer_params
            }
        else:
            call_kwargs = candidate_kwargs

        with self._lock:
            wav = self.tts.infer(**call_kwargs)
        return np.asarray(wav)

    def save_wav(self, wav: np.ndarray, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tts.save(wav, str(path))


def make_silence(seconds: float, ref_wav: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Tạo mảng khoảng lặng khớp chính xác số kênh và dtype của audio đầu ra."""
    n_samples = max(0, int(round(sr * max(0.0, seconds))))
    if ref_wav.ndim == 2:
        return np.zeros((n_samples, ref_wav.shape[1]), dtype=ref_wav.dtype)
    return np.zeros((n_samples,), dtype=ref_wav.dtype)


# ==============================================================================
# PYDANTIC SCHEMAS CHO API
# ==============================================================================
class SegmentItem(BaseModel):
    id: str = Field(default="")
    name: str = Field(default="segment")
    text: str = Field(default="")
    voice: str = Field(default="")  # Rỗng = kế thừa giọng mặc định
    temp: float = Field(default=0.8, ge=0.1, le=1.5)
    pause: float = Field(default=0.7, ge=0.0, le=10.0)


class PreviewSegmentRequest(BaseModel):
    text: str
    voice: str
    temperature: float = Field(default=0.8, ge=0.1, le=1.5)
    silence_p: float = Field(default=0.25, ge=0.0, le=3.0)
    crossfade_p: float = Field(default=0.05, ge=0.0, le=0.5)
    top_p: float = Field(default=0.95, ge=0.1, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=1.0, le=2.0)
    clean_markdown: bool = Field(default=True)


class RenderRequest(BaseModel):
    mode: str = Field(default="full")  # "full" hoặc "segments"
    project_name: str = Field(default="vieneu_project")
    default_voice: str
    silence_p: float = Field(default=0.25, ge=0.0, le=3.0)
    crossfade_p: float = Field(default=0.05, ge=0.0, le=0.5)
    top_p: float = Field(default=0.95, ge=0.1, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=1.0, le=2.0)
    clean_markdown: bool = Field(default=True)

    # Tham số cho chế độ Dán toàn bộ (full)
    full_text: str = Field(default="")
    full_temp: float = Field(default=0.8, ge=0.1, le=1.5)
    auto_split_paragraphs: bool = Field(default=True)
    paragraph_pause: float = Field(default=0.7, ge=0.0, le=10.0)

    # Tham số cho chế độ Chia đoạn (segments)
    segments: List[SegmentItem] = Field(default_factory=list)


# ==============================================================================
# KHỞI TẠO FASTAPI APP & QUẢN LÝ JOB NỀN
# ==============================================================================
def create_app(engine: VieNeuEngine, output_dir: Path = DEFAULT_OUTPUT_DIR) -> FastAPI:
    output_dir.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="VieNeu-TTS Studio", version="1.0.0")

    jobs: Dict[str, Dict[str, Any]] = {}
    jobs_lock = threading.Lock()
    voices_cache = engine.list_voices()

    # Chọn giọng mặc định ưu tiên Hải Đăng -> Quốc Tuấn -> giọng đầu tiên
    default_voice_id = voices_cache[0]["id"] if voices_cache else ""
    for preferred in ("Hải Đăng", "Quốc Tuấn", "Thiện Minh"):
        if any(v["id"] == preferred for v in voices_cache):
            default_voice_id = preferred
            break

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return HTML_TEMPLATE

    @app.get("/api/info")
    async def get_info() -> Dict[str, Any]:
        return {
            "voices": voices_cache,
            "default_voice": default_voice_id,
            "device": engine.get_device_info(),
            "sample_rate": SAMPLE_RATE,
            "sample_segments": SAMPLE_SEGMENTS,
        }

    @app.post("/api/preview-segment")
    async def preview_segment(req: PreviewSegmentRequest) -> Dict[str, Any]:
        text = clean_markdown_text(req.text) if req.clean_markdown else req.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Văn bản đoạn này đang trống.")

        preview_id = f"preview_{uuid.uuid4().hex[:10]}"
        job_dir = output_dir / preview_id
        job_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        try:
            wav = engine.synthesize(
                text=text,
                voice=req.voice,
                temperature=req.temperature,
                silence_p=req.silence_p,
                crossfade_p=req.crossfade_p,
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
            )
            filename = "preview.wav"
            engine.save_wav(wav, job_dir / filename)
            elapsed = time.time() - t0
            duration = len(wav) / SAMPLE_RATE
            return {
                "audio_url": f"/api/files/{preview_id}/{filename}?t={int(time.time()*1000)}",
                "duration": round(duration, 2),
                "elapsed": round(elapsed, 2),
                "filename": filename,
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Lỗi sinh giọng: {exc}")

    @app.post("/api/render")
    async def start_render(req: RenderRequest) -> Dict[str, Any]:
        # Chuẩn hóa danh sách đoạn cần chạy theo chế độ người dùng chọn
        tasks: List[Dict[str, Any]] = []
        if req.mode == "full":
            raw = clean_markdown_text(req.full_text) if req.clean_markdown else req.full_text.strip()
            if not raw:
                raise HTTPException(status_code=400, detail="Vui lòng dán văn bản trước khi tạo giọng đọc.")
            if req.auto_split_paragraphs:
                paragraphs = split_text_to_paragraphs(raw)
                for idx, para in enumerate(paragraphs, start=1):
                    tasks.append({
                        "id": f"p_{idx}",
                        "name": f"{idx:02d}_doan_{idx}",
                        "text": para,
                        "voice": req.default_voice,
                        "temp": req.full_temp,
                        "pause": req.paragraph_pause if idx < len(paragraphs) else 0.25,
                    })
            else:
                tasks.append({
                    "id": "full_1",
                    "name": "01_toan_bo",
                    "text": raw,
                    "voice": req.default_voice,
                    "temp": req.full_temp,
                    "pause": 0.25,
                })
        else:
            for idx, seg in enumerate(req.segments, start=1):
                txt = clean_markdown_text(seg.text) if req.clean_markdown else seg.text.strip()
                if not txt:
                    continue
                tasks.append({
                    "id": seg.id or f"seg_{idx}",
                    "name": sanitize_filename(seg.name, f"{idx:02d}_doan_{idx}"),
                    "text": txt,
                    "voice": seg.voice.strip() or req.default_voice,
                    "temp": seg.temp,
                    "pause": seg.pause,
                })
            if not tasks:
                raise HTTPException(status_code=400, detail="Không có đoạn nào chứa nội dung văn bản.")

        job_id = f"job_{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job_dir = output_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        job_state: Dict[str, Any] = {
            "job_id": job_id,
            "project_name": sanitize_filename(req.project_name, "vieneu_project"),
            "status": "running",
            "total": len(tasks),
            "completed": 0,
            "current_name": tasks[0]["name"],
            "started_at": time.time(),
            "elapsed": 0.0,
            "total_audio_duration": 0.0,
            "full_audio_url": None,
            "full_filename": None,
            "zip_url": None,
            "zip_filename": None,
            "segments": [],
            "error": None,
        }

        with jobs_lock:
            jobs[job_id] = job_state

        def _worker() -> None:
            t_start = time.time()
            stitched_parts: List[np.ndarray] = []
            saved_files: List[Path] = []
            seg_results: List[Dict[str, Any]] = []

            try:
                for idx, item in enumerate(tasks, start=1):
                    with jobs_lock:
                        jobs[job_id]["current_name"] = item["name"]
                        jobs[job_id]["elapsed"] = round(time.time() - t_start, 2)

                    t_seg = time.time()
                    wav = engine.synthesize(
                        text=item["text"],
                        voice=item["voice"],
                        temperature=item["temp"],
                        silence_p=req.silence_p,
                        crossfade_p=req.crossfade_p,
                        top_p=req.top_p,
                        repetition_penalty=req.repetition_penalty,
                    )
                    seg_elapsed = time.time() - t_seg
                    seg_dur = len(wav) / SAMPLE_RATE

                    seg_filename = f"{idx:02d}_{sanitize_filename(item['name'])}.wav"
                    seg_path = job_dir / seg_filename
                    engine.save_wav(wav, seg_path)
                    saved_files.append(seg_path)

                    stitched_parts.append(wav)
                    if item["pause"] > 0:
                        stitched_parts.append(make_silence(item["pause"], wav))

                    seg_results.append({
                        "id": item["id"],
                        "index": idx,
                        "name": item["name"],
                        "voice": item["voice"],
                        "temp": item["temp"],
                        "pause": item["pause"],
                        "duration": round(seg_dur, 2),
                        "elapsed": round(seg_elapsed, 2),
                        "filename": seg_filename,
                        "audio_url": f"/api/files/{job_id}/{seg_filename}",
                    })

                    with jobs_lock:
                        jobs[job_id]["completed"] = idx
                        jobs[job_id]["segments"] = list(seg_results)
                        jobs[job_id]["elapsed"] = round(time.time() - t_start, 2)

                # Ghép file tổng
                full_wav = np.concatenate(stitched_parts, axis=0)
                total_dur = len(full_wav) / SAMPLE_RATE
                proj = sanitize_filename(req.project_name, "vieneu_project")
                full_filename = f"{proj}_FULL.wav"
                full_path = job_dir / full_filename
                engine.save_wav(full_wav, full_path)

                # Lưu kèm file script JSON để dễ tái sử dụng sau này
                meta_path = job_dir / f"{proj}_script.json"
                meta_path.write_text(
                    json.dumps(
                        {
                            "project_name": req.project_name,
                            "default_voice": req.default_voice,
                            "silence_p": req.silence_p,
                            "crossfade_p": req.crossfade_p,
                            "segments": tasks,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                # Đóng gói ZIP (gồm file tổng + các đoạn lẻ + script JSON)
                zip_filename = f"{proj}_bundle.zip"
                zip_path = job_dir / zip_filename
                with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    zf.write(full_path, arcname=full_filename)
                    zf.write(meta_path, arcname=meta_path.name)
                    for fp in saved_files:
                        zf.write(fp, arcname=f"segments/{fp.name}")

                total_elapsed = time.time() - t_start
                with jobs_lock:
                    jobs[job_id].update({
                        "status": "done",
                        "elapsed": round(total_elapsed, 2),
                        "total_audio_duration": round(total_dur, 2),
                        "full_filename": full_filename,
                        "full_audio_url": f"/api/files/{job_id}/{full_filename}",
                        "zip_filename": zip_filename,
                        "zip_url": f"/api/files/{job_id}/{zip_filename}",
                    })
            except Exception as exc:
                with jobs_lock:
                    jobs[job_id].update({
                        "status": "error",
                        "error": str(exc),
                        "elapsed": round(time.time() - t_start, 2),
                    })

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "total": len(tasks)}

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

    @app.get("/api/files/{job_id}/{filename}")
    async def serve_file(job_id: str, filename: str) -> FileResponse:
        # Chặn path traversal
        safe_job = Path(job_id).name
        safe_file = Path(filename).name
        target = (output_dir / safe_job / safe_file).resolve()
        if not str(target).startswith(str(output_dir.resolve())) or not target.is_file():
            raise HTTPException(status_code=404, detail="File không tồn tại.")
        media = "application/zip" if safe_file.endswith(".zip") else "audio/wav"
        return FileResponse(path=str(target), media_type=media, filename=safe_file)

    return app


# ==============================================================================
# CLOUDFLARE QUICK TUNNEL (TỰ TẢI BINARY & XUẤT LINK CÔNG KHAI)
# ==============================================================================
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


def start_cloudflare_tunnel(port: int, timeout: float = 25.0) -> Optional[str]:
    """Khởi chạy Cloudflare Quick Tunnel trỏ về cổng cục bộ và trả về URL công khai."""
    try:
        bin_path = ensure_cloudflared()
    except Exception as exc:
        print(f"⚠️ Không thể khởi động Cloudflare Tunnel: {exc}")
        return None

    proc = subprocess.Popen(
        [bin_path, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def _cleanup() -> None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except Exception:
                proc.kill()

    atexit.register(_cleanup)

    url_holder: Dict[str, Optional[str]] = {"url": None}
    found_event = threading.Event()
    pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")

    def _read_logs() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            match = pattern.search(line)
            if match and not url_holder["url"]:
                url_holder["url"] = match.group(0)
                found_event.set()

    threading.Thread(target=_read_logs, daemon=True).start()
    found_event.wait(timeout=timeout)
    return url_holder["url"]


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
              <label class="block text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-1.5">Giọng đọc mặc định (Preset Apache 2.0)</label>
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
      const groups = { 'Bắc': [], 'Trung': [], 'Nam': [], 'Khác': [] };
      for (const v of state.voices) {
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
def _print_banner(port: int, tunnel_url: Optional[str]) -> None:
    print("\n" + "=" * 66)
    print("🎙️  VIENEU-TTS STUDIO ĐÃ SẴN SÀNG!")
    print(f"🏠  Local URL : http://127.0.0.1:{port}")
    if tunnel_url:
        print(f"🌍  Public URL: {tunnel_url}")
    print("=" * 66 + "\n", flush=True)

    # Hiển thị nút bấm trực tiếp nếu đang chạy trong Kaggle / Jupyter Notebook
    try:
        from IPython.display import HTML, display
        if tunnel_url:
            display(
                HTML(
                    f'<div style="padding:14px 18px;border-radius:12px;background:#1e1b4b;color:#fff;'
                    f'border:1px solid #4f46e5;font-family:sans-serif;margin:8px 0;">'
                    f'<div style="font-size:13px;opacity:0.85;">VieNeu-TTS Studio đang chạy qua Cloudflare Tunnel:</div>'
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
    output_dir: Optional[str] = None,
    blocking: bool = False,
) -> Dict[str, Any]:
    """
    Khởi động server từ bên trong Kaggle/Jupyter Notebook mà không bị xung đột event loop.
    Truyền biến `tts` đã load sẵn (nếu có) để bỏ qua bước tải lại model.
    """
    import uvicorn

    out_path = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    engine = VieNeuEngine(tts_instance=tts, backend=backend)
    app = create_app(engine=engine, output_dir=out_path)

    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    time.sleep(1.2)

    tunnel_url = start_cloudflare_tunnel(port) if tunnel else None
    _print_banner(port, tunnel_url)

    if blocking:
        try:
            while thread.is_alive():
                time.sleep(1.0)
        except KeyboardInterrupt:
            server.should_exit = True

    return {
        "local_url": f"http://127.0.0.1:{port}",
        "public_url": tunnel_url,
        "server": server,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="VieNeu-TTS Studio Web UI + Cloudflare Tunnel")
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
        "--tunnel",
        dest="tunnel",
        action="store_true",
        default=True,
        help="Mở Cloudflare Quick Tunnel (mặc định bật)",
    )
    parser.add_argument(
        "--no-tunnel",
        dest="tunnel",
        action="store_false",
        help="Tắt Cloudflare Tunnel (dùng khi chạy nội bộ trên máy cá nhân)",
    )
    args = parser.parse_args()

    import uvicorn

    engine = VieNeuEngine(backend=None if args.backend == "auto" else args.backend)
    app = create_app(engine=engine, output_dir=Path(args.output_dir))

    tunnel_url = start_cloudflare_tunnel(args.port) if args.tunnel else None
    _print_banner(args.port, tunnel_url)

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()