# 文件名: server.py
# 项目: 卷生万象——中华文化活态长卷生成智能体 (ScrollVerse: An Intelligent Agent for Generating Living Scrolls of Chinese Culture)
# 特性:
#   - 零侵入封装 scroll_stage12_agent.py，支持实时阶段/进度回调
#   - 每次任务按独立目录 outputs/<job_id>/ 隔离，互不覆盖，支持历史画卷持久化恢复
#   - 自动生成轻量 Web 预览图 (preview.jpg) 与无损原图下载 (master_scroll.png)
#   - 提供完整 OpenAPI/Swagger 文档 (http://127.0.0.1:8000/docs)

from __future__ import annotations

import asyncio
import concurrent.futures
import glob
import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def load_local_env(env_path: Path):
    """原生解析 .env 文件，不引入额外第三方依赖"""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


load_local_env(BASE_DIR / ".env")

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scroll_stage12_agent import (  # noqa: E402
    IMAGE_SIZE,
    LLM_MODEL,
    SEEDREAM_MODEL,
    TAIL_KEEP_RATIO,
    ScrollMasterAgent,
    compute_scroll_plan_params,
)


# ==================== 1. 工具函数与数据模型 ====================

JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


def validate_job_id(job_id: str) -> str:
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise HTTPException(status_code=400, detail="非法的任务 ID 格式")
    return job_id


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n]+', "", name).strip()
    return cleaned[:40] or "古风长卷"


def save_jpeg_unicode(path: Path, img_bgr: np.ndarray, quality: int = 90):
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"生成预览图失败: {path}")
    buf.tofile(str(path))


class CreateScrollRequest(BaseModel):
    style: str = Field(
        ...,
        min_length=4,
        max_length=800,
        description="画卷风格、题材与场景演进要求",
        examples=["北宋青绿山水《千里江山图》风格，群峰叠翠、渔舟唱晚、临水酒肆与古桥集市"],
    )
    length_n: float = Field(
        default=2.5,
        ge=1.0,
        le=6.0,
        description="画卷长度 N（以 16:9 单屏画幅为基准倍数，范围 1.0 ~ 6.0）",
    )
    api_key: str | None = Field(
        default=None,
        description="可选：本次请求临时使用的火山方舟 API Key（仅内存使用，不落盘；留空则读取服务端环境变量）",
    )


class EstimateResponse(BaseModel):
    target_length_n: float
    overlap_ratio: float
    num_images: int
    outpaint_times: int
    effective_length: float
    est_width_1440p: int


# ==================== 2. 可观测 Agent 包装器（零侵入复用核心内核） ====================

class ObservableScrollAgent(ScrollMasterAgent):
    """继承现有 ScrollMasterAgent，拦截关键阶段以实时回报精确进度"""

    def __init__(
        self,
        api_key: str,
        work_dir: str,
        progress_cb: Callable[[str, int, str, dict[str, Any] | None], None],
    ):
        super().__init__(api_key=api_key, work_dir=work_dir)
        self._progress_cb = progress_cb
        self._total_k = 1
        self._attempt_counter: dict[int, int] = {}

    def plan_scroll(self, user_requirement: str, length_n: float, resume: bool = False) -> dict[str, Any]:
        math_plan = compute_scroll_plan_params(length_n, TAIL_KEEP_RATIO)
        self._total_k = math_plan["num_images"]
        self._progress_cb(
            "planning",
            8,
            f"推演完成：需绘制 {self._total_k} 幅画片（接力扩图 {math_plan['outpaint_times']} 次），正在由导演模型构思长卷分镜…",
            {"plan_meta": math_plan},
        )
        storyboard = super().plan_scroll(user_requirement, length_n, resume=resume)
        self._progress_cb(
            "planning",
            18,
            f"分镜构思已成：《{storyboard.get('title', '古风长卷')}》，即将铺宣起笔…",
            {
                "title": storyboard.get("title", "古风长卷"),
                "global_style": storyboard.get("global_style", ""),
                "scenes": [
                    {
                        "index": p["index"],
                        "scene_name": p.get("scene_name", f"第{p['index'] + 1}段"),
                        "image_prompt": p.get("image_prompt", ""),
                        "motion_prompt": p.get("motion_prompt", ""),
                    }
                    for p in storyboard.get("parts", [])
                ],
            },
        )
        return storyboard

    def _call_seedream_55(
        self, prompt: str, guide_img: np.ndarray | None = None, size: str = IMAGE_SIZE
    ) -> np.ndarray:
        done_count = len(glob.glob(os.path.join(self.work_dir, "part_*.png")))
        curr_idx = min(done_count, max(0, self._total_k - 1))
        attempt = self._attempt_counter.get(curr_idx, 0) + 1
        self._attempt_counter[curr_idx] = attempt

        base_pct = 18 + int((curr_idx + min(0.75, 0.25 * attempt)) / max(1, self._total_k) * 66)
        if curr_idx == 0:
            msg = f"正在落墨绘就起卷首图 (1/{self._total_k})…"
        else:
            suffix = f"（质量自检优化第 {attempt} 稿）" if attempt > 1 else ""
            msg = f"正在留尾向右无缝扩图 ({curr_idx + 1}/{self._total_k}){suffix}…"

        self._progress_cb("generating", min(84, base_pct), msg, None)
        return super()._call_seedream_55(prompt, guide_img=guide_img, size=size)

    def stitch_master_scroll_seamless(self) -> np.ndarray:
        self._progress_cb(
            "stitching",
            88,
            "画片全部绘就，正在执行 2D 曲线寻缝与 5 层拉普拉斯多频段无缝装裱…",
            None,
        )
        merged = super().stitch_master_scroll_seamless()
        self._progress_cb("finalizing", 96, "正在生成高清展台预览图与无损典藏原片…", None)
        return merged


# ==================== 3. 工业级任务管理器（并发限制 + 磁盘持久化） ====================

class JobManager:
    def __init__(self, outputs_dir: Path, max_workers: int = 2):
        self.outputs_dir = outputs_dir
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="scroll-worker"
        )
        self._restore_existing_jobs()

    def _meta_path(self, job_id: str) -> Path:
        return self.outputs_dir / job_id / "job_meta.json"

    def _save_meta(self, job: dict[str, Any]):
        meta_file = self._meta_path(job["job_id"])
        meta_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = meta_file.with_suffix(".tmp")
        tmp_file.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_file.replace(meta_file)

    def _restore_existing_jobs(self):
        """服务重启时自动加载 outputs/ 下的历史作品"""
        for meta_file in sorted(self.outputs_dir.glob("*/job_meta.json"), reverse=True):
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                jid = data.get("job_id")
                if not jid:
                    continue
                if data.get("status") in ("queued", "running"):
                    data["status"] = "failed"
                    data["error"] = "服务重启导致该次生成中断，请重新提交"
                    self._save_meta(data)
                self._jobs[jid] = data
            except Exception:
                continue

    def _enrich_urls(self, job: dict[str, Any]) -> dict[str, Any]:
        out = dict(job)
        jid = out["job_id"]
        if out.get("status") == "completed":
            out["preview_url"] = f"/api/v1/scrolls/{jid}/preview"
            out["image_url"] = f"/api/v1/scrolls/{jid}/image"
            out["download_url"] = f"/api/v1/scrolls/{jid}/download"
        else:
            out["preview_url"] = None
            out["image_url"] = None
            out["download_url"] = None
        out["events_url"] = f"/api/v1/scrolls/{jid}/events"
        return out

    def create_job(self, style: str, length_n: float, api_key: str) -> dict[str, Any]:
        now = datetime.now()
        job_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        plan_meta = compute_scroll_plan_params(length_n, TAIL_KEEP_RATIO)

        job_record: dict[str, Any] = {
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "progress": 2,
            "message": "任务已入队，正在准备丹青画案…",
            "style": style.strip(),
            "length_n": round(float(length_n), 2),
            "title": "拟题中…",
            "global_style": "",
            "plan_meta": plan_meta,
            "scenes": [],
            "width": None,
            "height": None,
            "file_size_bytes": None,
            "elapsed_seconds": None,
            "error": None,
            "created_at": now.isoformat(timespec="seconds"),
            "updated_at": time.time(),
        }

        with self._lock:
            self._jobs[job_id] = job_record
            self._save_meta(job_record)

        self._executor.submit(self._run_job_worker, job_id, style.strip(), float(length_n), api_key)
        return self._enrich_urls(job_record)

    def _update_job(self, job_id: str, **fields):
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.update(fields)
            job["updated_at"] = time.time()
            self._save_meta(job)

    def _run_job_worker(self, job_id: str, style: str, length_n: float, api_key: str):
        t0 = time.time()
        job_dir = self.outputs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        def on_progress(stage: str, pct: int, message: str, extra: dict[str, Any] | None = None):
            payload: dict[str, Any] = {
                "status": "running",
                "stage": stage,
                "progress": pct,
                "message": message,
            }
            if extra:
                payload.update(extra)
            self._update_job(job_id, **payload)

        try:
            self._update_job(job_id, status="running", stage="planning", progress=5, message="正在连接方舟大模型…")
            agent = ObservableScrollAgent(api_key=api_key, work_dir=str(job_dir), progress_cb=on_progress)

            storyboard = agent.plan_scroll(style, length_n, resume=False)
            agent.generate_outpaint_parts(storyboard, resume=False)
            merged = agent.stitch_master_scroll_seamless()

            h, w = merged.shape[:2]
            preview_img = merged
            if w > 6400:
                scale = 6400.0 / w
                preview_img = cv2.resize(merged, (6400, int(round(h * scale))), interpolation=cv2.INTER_AREA)
            save_jpeg_unicode(job_dir / "preview.jpg", preview_img, quality=90)

            master_path = job_dir / "master_scroll.png"
            file_size = master_path.stat().st_size if master_path.is_file() else 0

            self._update_job(
                job_id,
                status="completed",
                stage="completed",
                progress=100,
                message="画卷已成，可于下方横展赏览或典藏下载。",
                width=int(w),
                height=int(h),
                file_size_bytes=int(file_size),
                elapsed_seconds=round(time.time() - t0, 1),
                error=None,
            )
        except Exception as exc:
            self._update_job(
                job_id,
                status="failed",
                stage="failed",
                message="画卷生成未能完成",
                error=str(exc),
                elapsed_seconds=round(time.time() - t0, 1),
            )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return self._enrich_urls(job) if job else None

    def list_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda x: x.get("created_at", ""), reverse=True)
            return [self._enrich_urls(j) for j in ordered[:limit]]

    def delete_job(self, job_id: str):
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="找不到该画卷任务")
            if job.get("status") in ("queued", "running"):
                raise HTTPException(status_code=409, detail="该画卷正在绘制中，暂不可删除")
            del self._jobs[job_id]
        job_dir = self.outputs_dir / job_id
        if job_dir.is_dir():
            shutil.rmtree(job_dir, ignore_errors=True)


# ==================== 4. FastAPI 应用与路由注册 ====================

app = FastAPI(
    title="卷生万象",
    description="卷生万象——中华文化活态长卷生成智能体（ScrollVerse: An Intelligent Agent for Generating Living Scrolls of Chinese Culture）对外服务接口",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

job_manager = JobManager(outputs_dir=OUTPUTS_DIR, max_workers=2)


def resolve_api_key(override_key: str | None) -> str:
    key = (override_key or "").strip() or os.environ.get("ARK_API_KEY", "").strip()
    if not key:
        raise HTTPException(
            status_code=400,
            detail="未检测到火山方舟 ARK_API_KEY。请在项目根目录 .env 中配置 ARK_API_KEY，或在前端“高级接口设置”中填入。",
        )
    return key


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_frontend():
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="未找到前端文件 static/index.html")
    return HTMLResponse(content=index_file.read_text(encoding="utf-8"))


@app.get("/api/v1/health", tags=["System"])
def health_check():
    return {
        "status": "ok",
        "name": "卷生万象",
        "models": {"llm": LLM_MODEL, "image": SEEDREAM_MODEL},
        "has_server_api_key": bool(os.environ.get("ARK_API_KEY", "").strip()),
        "total_jobs": len(job_manager.list_jobs(limit=500)),
    }


@app.get("/api/v1/estimate", response_model=EstimateResponse, tags=["Scrolls"])
def estimate_scroll(
    length_n: float = Query(default=2.5, ge=1.0, le=6.0, description="画卷长度 N（16:9 屏数倍数）")
):
    return compute_scroll_plan_params(length_n, TAIL_KEEP_RATIO)


@app.post("/api/v1/scrolls", status_code=status.HTTP_202_ACCEPTED, tags=["Scrolls"])
def create_scroll_job(req: CreateScrollRequest):
    api_key = resolve_api_key(req.api_key)
    return job_manager.create_job(style=req.style, length_n=req.length_n, api_key=api_key)


@app.get("/api/v1/scrolls", tags=["Scrolls"])
def list_scroll_jobs(limit: int = Query(default=20, ge=1, le=100)):
    return {"items": job_manager.list_jobs(limit=limit)}


@app.get("/api/v1/scrolls/{job_id}", tags=["Scrolls"])
def get_scroll_job(job_id: str):
    validate_job_id(job_id)
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="未找到该画卷任务")
    return job


@app.get("/api/v1/scrolls/{job_id}/events", tags=["Scrolls"])
async def stream_scroll_events(job_id: str):
    """SSE 实时推送画卷生成进度"""
    validate_job_id(job_id)
    if not job_manager.get_job(job_id):
        raise HTTPException(status_code=404, detail="未找到该画卷任务")

    async def event_generator():
        last_ts = -1.0
        heartbeat = 0
        while True:
            job = job_manager.get_job(job_id)
            if not job:
                break
            ts = job.get("updated_at", 0.0)
            if ts != last_ts:
                last_ts = ts
                heartbeat = 0
                yield f"data: {json.dumps(job, ensure_ascii=False)}\n\n"
                if job.get("status") in ("completed", "failed"):
                    break
            else:
                heartbeat += 1
                if heartbeat >= 25:
                    heartbeat = 0
                    yield ": heartbeat\n\n"
            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/v1/scrolls/{job_id}/preview", tags=["Scrolls"])
def get_scroll_preview(job_id: str):
    """返回轻量高清 Web 预览图（优先 preview.jpg，回退 master_scroll.png）"""
    validate_job_id(job_id)
    job_dir = OUTPUTS_DIR / job_id
    preview_path = job_dir / "preview.jpg"
    master_path = job_dir / "master_scroll.png"
    target = preview_path if preview_path.is_file() else master_path
    if not target.is_file():
        raise HTTPException(status_code=404, detail="画卷尚未生成完成")
    media = "image/jpeg" if target.suffix == ".jpg" else "image/png"
    return FileResponse(target, media_type=media, headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/v1/scrolls/{job_id}/image", tags=["Scrolls"])
def get_scroll_original_image(job_id: str):
    """在线直出无损 PNG 原图"""
    validate_job_id(job_id)
    master_path = OUTPUTS_DIR / job_id / "master_scroll.png"
    if not master_path.is_file():
        raise HTTPException(status_code=404, detail="无损原图尚未生成完成")
    return FileResponse(master_path, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/v1/scrolls/{job_id}/download", tags=["Scrolls"])
def download_scroll_image(job_id: str):
    """一键下载无损 PNG 长卷原图（RFC 5987 中文文件名编码）"""
    validate_job_id(job_id)
    job = job_manager.get_job(job_id)
    master_path = OUTPUTS_DIR / job_id / "master_scroll.png"
    if not job or not master_path.is_file():
        raise HTTPException(status_code=404, detail="找不到可供下载的画卷原图")

    title = sanitize_filename(job.get("title") or "古风长卷")
    utf8_name = f"{title}_{job_id[:8]}.png"
    ascii_fallback = f"scroll_{job_id[:8]}.png"
    disposition = f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{quote(utf8_name)}"

    return FileResponse(
        master_path,
        media_type="image/png",
        headers={"Content-Disposition": disposition},
    )


@app.delete("/api/v1/scrolls/{job_id}", tags=["Scrolls"])
def delete_scroll_job(job_id: str):
    validate_job_id(job_id)
    job_manager.delete_job(job_id)
    return {"deleted": True, "job_id": job_id}


if __name__ == "__main__":
    host = os.environ.get("SCROLL_HOST", "127.0.0.1")
    port = int(os.environ.get("SCROLL_PORT", "8000"))
    print("=" * 62)
    print(" 卷生万象（ScrollVerse）已启动")
    print(f" 画案前端地址:  http://{host}:{port}")
    print(f" 对外 API 文档: http://{host}:{port}/docs")
    print("=" * 62)
    uvicorn.run(app, host=host, port=port, log_level="info")