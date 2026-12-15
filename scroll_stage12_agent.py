# 文件名: scroll_stage12_agent.py
# 专注目标: 用户要求 + 画卷长度 N -> DeepSeek V4 Pro 规划 -> Seedream 5.5 柔和留尾扩图与断裂线自检 -> 内置多频段无缝拼接 -> 输出超长画卷 master_scroll.png
# (已移除切片部分；内置 2D 曲线接缝 + 5层拉普拉斯金字塔多频段融合，直接替代旧版 1D 简单拼接)

import argparse
import base64
import glob
import json
import math
import os
import re
import shutil
import time
from typing import Any

import cv2
import numpy as np
import requests


# ==================== 1. 模型与管线配置区 ====================
ARK_BASE_URL = os.environ.get("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
# 务必通过终端环境变量设置，不要把真实 Key 写死提交到 GitHub：
#   PowerShell: $env:ARK_API_KEY="你的方舟API_Key"
ARK_API_KEY = os.environ.get("ARK_API_KEY", "")

LLM_MODEL = os.environ.get("SCROLL_LLM_MODEL", "deepseek-v4-pro-ga-260813")
SEEDREAM_MODEL = os.environ.get("SCROLL_SEEDREAM_MODEL", "doubao-seedream-5-5-261028")

# 扩图与质量门控参数
IMAGE_SIZE = "2560x1440"       # 16:9 2K 黄金计费档位 (368万像素)
TAIL_KEEP_RATIO = 0.36         # 留尾 36%（含约 5% 的 C1 柔和羽化过渡带，确保 31% 为完全清晰的硬锚点）
GUIDE_FADE_RATIO = 0.14        # 留尾最右端 14% 宽度做余弦平滑淡出到 1.0，彻底消除硬竖线诱导
MAX_OUTPAINT_RETRIES = 3       # 单张扩图最大自动重试次数
SEAM_SCORE_THRESHOLD = 0.56    # 重叠区双条带模板匹配通过阈值
MAX_FRACTURE_RATIO = 2.25      # 扩图边界内部断裂线检测阈值（超过即判出现竖直断裂线，触发重绘）
SCALE_CORR_RANGE = (0.97, 1.04)

SAVE_DEBUG_GUIDES = True       # 保存引导画布至 debug_guides/，便于检查
# ============================================================


def compute_scroll_plan_params(length_n: float, overlap_ratio: float = TAIL_KEEP_RATIO) -> dict[str, Any]:
    """根据目标画卷长度 N（16:9 屏数倍数）与留尾比例，精确计算图片数 K 与扩图次数 M"""
    if length_n <= 0:
        raise ValueError("画卷长度 N 必须大于 0")
    if not (0.20 <= overlap_ratio <= 0.55):
        raise ValueError("重叠保留比例 overlap_ratio 应在 0.20 ~ 0.55 之间")

    # 实际有效推进比例扣除淡出区，保证最终拼出的画卷长度不缩水
    effective_overlap = overlap_ratio - overlap_ratio * GUIDE_FADE_RATIO * 0.5
    num_images = 1 if length_n <= 1.0 else 1 + math.ceil((length_n - 1.0) / (1.0 - effective_overlap))
    outpaint_times = num_images - 1
    effective_length = round(1.0 + outpaint_times * (1.0 - effective_overlap), 2)
    est_width_1440p = int(round(effective_length * 2560))

    return {
        "target_length_n": length_n,
        "overlap_ratio": overlap_ratio,
        "num_images": num_images,
        "outpaint_times": outpaint_times,
        "effective_length": effective_length,
        "est_width_1440p": est_width_1440p,
    }


def imread_unicode(path: str) -> np.ndarray | None:
    if not os.path.isfile(path):
        return None
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size > 0 else None


def imwrite_unicode(path: str, img: np.ndarray):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"编码图片失败: {path}")
    buf.tofile(path)


def extract_text_from_ark_response(data: dict[str, Any]) -> str:
    """解析火山方舟 /api/v3/responses 返回体，自动跳过 reasoning 思维链提取正文"""
    if isinstance(data.get("output_text"), str) and data["output_text"].strip():
        return data["output_text"].strip()

    texts = []
    for item in data.get("output", []):
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            content = item.get("content", [])
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") in ("output_text", "text"):
                        t = block.get("text", "")
                        if t:
                            texts.append(t)

    if texts:
        return "\n".join(texts).strip()
    if "choices" in data and data["choices"]:
        return data["choices"][0].get("message", {}).get("content", "").strip()

    raise ValueError(
        f"无法从 /api/v3/responses 响应中提取文本，原始返回:\n{json.dumps(data, ensure_ascii=False)[:600]}"
    )


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """安全提取 JSON 对象（自动剥离 <think> 与 Markdown 代码块，括号深度栈匹配）"""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_text, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    candidates = []
    depth = 0
    start_idx = -1
    in_str = False
    escape = False
    for idx, ch in enumerate(cleaned):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start_idx != -1:
                candidates.append(cleaned[start_idx : idx + 1])
                start_idx = -1

    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    raise ValueError(f"无法从模型输出中提取有效 JSON，原始文本:\n{raw_text[:500]}")


# ==================== 2. 工业级无缝多频段拼接算法 ====================

def _find_min_error_curved_seam(ov_a: np.ndarray, ov_b: np.ndarray) -> np.ndarray:
    """
    在清晰重叠区内用动态规划寻找最小视觉差异的弯曲接缝路径 x_seam(y)。
    强制将路径限制在重叠区 [18%, 72%] 范围内，彻底远离右侧扩图淡出边。
    """
    h, w = ov_a.shape[:2]
    # 降采样到 1/2 高度加速动态规划，耗时 < 0.03s
    sh = max(64, h // 2)
    a_s = cv2.resize(ov_a, (w, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    b_s = cv2.resize(ov_b, (w, sh), interpolation=cv2.INTER_AREA).astype(np.float32)

    color_diff = np.mean(np.abs(a_s - b_s), axis=2)

    ga = cv2.cvtColor(a_s.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b_s.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    grad_a = np.abs(cv2.Sobel(ga, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(ga, cv2.CV_32F, 0, 1, ksize=3))
    grad_b = np.abs(cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3))
    grad_diff = np.abs(grad_a - grad_b) * 0.25

    x_coords = np.arange(w, dtype=np.float32).reshape(1, w)
    center_x = w * 0.45
    center_pen = ((x_coords - center_x) / max(20.0, w * 0.22)) ** 2 * 10.0

    cost = cv2.GaussianBlur(color_diff + grad_diff, (11, 11), 0) + center_pen

    left_lim = max(4, int(w * 0.18))
    right_lim = min(w - 5, int(w * 0.72))
    if right_lim <= left_lim + 4:
        return np.full(h, w * 0.5, dtype=np.float32)

    dp = cost.copy()
    dp[:, :left_lim] = 1e9
    dp[:, right_lim:] = 1e9
    backtrack = np.zeros((sh, w), dtype=np.int32)

    for y in range(1, sh):
        p = dp[y - 1]
        c_m2 = np.pad(p[:-2], (2, 0), constant_values=1e9)
        c_m1 = np.pad(p[:-1], (1, 0), constant_values=1e9)
        c_0 = p
        c_p1 = np.pad(p[1:], (0, 1), constant_values=1e9)
        c_p2 = np.pad(p[2:], (0, 2), constant_values=1e9)
        stacked = np.vstack([c_m2, c_m1, c_0, c_p1, c_p2])
        best_shift = np.argmin(stacked, axis=0)
        dp[y] += stacked[best_shift, np.arange(w)]
        backtrack[y] = np.arange(w) + (best_shift - 2)

    seam_s = np.zeros(sh, dtype=np.float32)
    seam_s[sh - 1] = int(np.argmin(dp[sh - 1]))
    for y in range(sh - 2, -1, -1):
        seam_s[y] = backtrack[y + 1, int(seam_s[y + 1])]

    # 恢复原图高度并平滑成柔和自然曲线
    seam_full = cv2.resize(seam_s.reshape(sh, 1), (1, h), interpolation=cv2.INTER_LINEAR)
    k_blur = min(151, max(15, (h // 10) | 1))
    seam_full = cv2.GaussianBlur(seam_full, (1, k_blur), 0).reshape(h)
    return np.clip(seam_full, left_lim, right_lim)


def _laplacian_pyramid_blend(
    img_a: np.ndarray, img_b: np.ndarray, mask_b: np.ndarray, max_levels: int = 5
) -> np.ndarray:
    """
    Burt & Adelson 多频段拉普拉斯金字塔无缝融合：
    - 低频光照与宣纸底色自动在百像素宽域内平滑过渡（彻底消除色差与亮暗断层）
    - 高频笔触细节沿弯曲接缝在数像素内精准切换（彻底消除重影与拖影）
    """
    h, w = img_a.shape[:2]
    levels = min(max_levels, max(1, int(math.log2(max(8, min(h, w)))) - 2))
    mult = 1 << levels
    pad_h = (mult - (h % mult)) % mult
    pad_w = (mult - (w % mult)) % mult

    a_pad = cv2.copyMakeBorder(img_a.astype(np.float32), 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    b_pad = cv2.copyMakeBorder(img_b.astype(np.float32), 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    m_pad = cv2.copyMakeBorder(mask_b.astype(np.float32), 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)

    gp_a, gp_b, gp_m = [a_pad], [b_pad], [m_pad]
    for _ in range(levels):
        gp_a.append(cv2.pyrDown(gp_a[-1]))
        gp_b.append(cv2.pyrDown(gp_b[-1]))
        gp_m.append(cv2.pyrDown(gp_m[-1]))

    lp_a = [gp_a[i] - cv2.pyrUp(gp_a[i + 1]) for i in range(levels)] + [gp_a[levels]]
    lp_b = [gp_b[i] - cv2.pyrUp(gp_b[i + 1]) for i in range(levels)] + [gp_b[levels]]

    blended_pyr = []
    for la, lb, gm in zip(lp_a, lp_b, gp_m):
        m3 = gm[..., np.newaxis]
        blended_pyr.append((1.0 - m3) * la + m3 * lb)

    reconstructed = blended_pyr[levels]
    for i in range(levels - 1, -1, -1):
        reconstructed = cv2.pyrUp(reconstructed) + blended_pyr[i]

    return np.clip(reconstructed[:h, :w], 0, 255).astype(np.uint8)


# ==================== 3. 智能体核心类 ====================

class ScrollMasterAgent:
    def __init__(self, api_key: str, work_dir: str):
        self.api_key = api_key
        self.work_dir = os.path.abspath(work_dir)
        self.session = requests.Session()
        # 火山方舟与 TOS 为北京节点，禁用系统代理继承，避免代理导致的 Python 3.14 SSLEOFError
        self.session.trust_env = False
        if api_key:
            self.session.headers.update(
                {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }
            )

    def _ensure_api_key(self):
        if not self.api_key:
            raise ValueError(
                "未检测到 ARK_API_KEY！请先在终端设置环境变量：\n"
                '  PowerShell: $env:ARK_API_KEY="你的方舟API_Key"\n'
                '  CMD:        set ARK_API_KEY=你的方舟API_Key'
            )

    # ---------- 网络请求与干净下载 ----------

    def _post_json_with_retry(self, url: str, payload: dict[str, Any], timeout: int = 180) -> requests.Response:
        self._ensure_api_key()
        retryable_codes = {408, 429, 500, 502, 503, 504}
        last_err: Exception | None = None
        resp: requests.Response | None = None
        for attempt in range(1, 5):
            try:
                resp = self.session.post(url, json=payload, timeout=timeout)
                if resp.status_code not in retryable_codes:
                    return resp
                wait_s = 2 ** attempt
                print(f"     [网络重试] 接口返回 {resp.status_code}，{wait_s}s 后重试 ({attempt}/4)...")
                time.sleep(wait_s)
            except requests.RequestException as e:
                last_err = e
                wait_s = 2 ** attempt
                print(f"     [网络重试] 请求异常 ({e})，{wait_s}s 后重试 ({attempt}/4)...")
                time.sleep(wait_s)
        if last_err is not None and resp is None:
            raise last_err
        assert resp is not None
        return resp

    @staticmethod
    def _download_bytes_with_retry(url: str, timeout: int = 120) -> bytes:
        """干净下载 TOS 签名图片：不携带方舟 Authorization 头，强制直连绕过代理并自动重试"""
        last_err: Exception | None = None
        for attempt in range(1, 5):
            try:
                with requests.Session() as dl_sess:
                    dl_sess.trust_env = False
                    resp = dl_sess.get(url, headers={"Connection": "close"}, timeout=timeout)
                    resp.raise_for_status()
                    return resp.content
            except requests.RequestException as e:
                last_err = e
                wait_s = 2 ** attempt
                print(f"     [下载重试] 图片下载异常 ({e})，{wait_s}s 后重试 ({attempt}/4)...")
                time.sleep(wait_s)
        raise RuntimeError(f"连续 4 次下载图片失败: {last_err}")

    # ---------- 官方 /api/v3/responses 与 /api/v3/images/generations 封装 ----------

    def _call_deepseek_responses_json(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.6
    ) -> dict[str, Any]:
        url = f"{ARK_BASE_URL}/responses"
        payload: dict[str, Any] = {
            "model": LLM_MODEL,
            "stream": False,
            "temperature": temperature,
            "input": [
                {"role": "system", "content": [{"type": "input_text", "text": system_prompt}]},
                {"role": "user", "content": [{"type": "input_text", "text": user_prompt}]},
            ],
            "text": {"format": {"type": "json_object"}},
        }
        resp = self._post_json_with_retry(url, payload, timeout=180)
        if resp.status_code == 400:
            minimal_payload = {
                "model": LLM_MODEL,
                "stream": False,
                "input": [
                    {
                        "role": "user",
                        "content": [{"type": "input_text", "text": f"{system_prompt}\n\n---\n{user_prompt}"}],
                    }
                ],
            }
            resp = self._post_json_with_retry(url, minimal_payload, timeout=180)
        if resp.status_code != 200:
            raise RuntimeError(f"DeepSeek /api/v3/responses 调用失败 ({resp.status_code}): {resp.text}")
        return extract_json_object(extract_text_from_ark_response(resp.json()))

    @staticmethod
    def _encode_rgb_jpeg_data_url(img_bgr: np.ndarray, quality: int = 94) -> str:
        ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("参考图 JPEG 编码失败")
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")

    def _call_seedream_55(
        self, prompt: str, guide_img: np.ndarray | None = None, size: str = IMAGE_SIZE
    ) -> np.ndarray:
        url = f"{ARK_BASE_URL}/images/generations"
        payload: dict[str, Any] = {
            "model": SEEDREAM_MODEL,
            "prompt": prompt,
            "size": size,
            "response_format": "url",
            "output_format": "png",
            "background": "opaque",
            "stream": False,
            "watermark": False,
        }
        if guide_img is not None:
            payload["image"] = self._encode_rgb_jpeg_data_url(guide_img)

        resp = self._post_json_with_retry(url, payload, timeout=180)
        if resp.status_code == 400 and guide_img is not None:
            retry_payload = dict(payload)
            retry_payload["image"] = [payload["image"]]
            resp = self._post_json_with_retry(url, retry_payload, timeout=180)
        if resp.status_code != 200:
            raise RuntimeError(f"Seedream 5.5 调用失败 ({resp.status_code}): {resp.text}")

        item = resp.json()["data"][0]
        if item.get("url"):
            img_bytes = self._download_bytes_with_retry(item["url"], timeout=120)
        elif item.get("b64_json"):
            img_bytes = base64.b64decode(item["b64_json"])
        else:
            raise RuntimeError(f"Seedream 5.5 返回缺少图像数据: {item}")

        img = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("解码 Seedream 5.5 返回图像失败")
        return img

    # ---------- Step 1：长度推导 + DeepSeek V4 Pro 分镜与人物动作规划 ----------

    def plan_scroll(self, user_requirement: str, length_n: float, resume: bool = False) -> dict[str, Any]:
        plan_path = os.path.join(self.work_dir, "storyboard.json")
        if resume and os.path.isfile(plan_path):
            print("[Step 1] 检测到已有 storyboard.json，直接复用（断点续跑）。")
            with open(plan_path, "r", encoding="utf-8") as f:
                return json.load(f)

        math_plan = compute_scroll_plan_params(length_n, TAIL_KEEP_RATIO)
        K = math_plan["num_images"]
        M = math_plan["outpaint_times"]

        print("\n[Step 1] 画卷几何规划计算完成：")
        print(f"  -> 目标长度 N = {length_n} 屏 | 留尾重叠比例 = {int(TAIL_KEEP_RATIO * 100)}%")
        print(f"  -> 需要生成图片数量 K = {K} 张 (part_0.png ~ part_{K - 1}.png)")
        print(f"  -> 需要向右扩图次数 M = {M} 次 | 预计长卷尺寸 ≈ {math_plan['est_width_1440p']} x 1440")

        system_prompt = (
            "你是精通中国古代长卷绘画（如《清明上河图》《千里江山图》《姑苏繁华图》）的艺术导演与提示词专家。\n"
            "请根据用户的简单画卷要求和系统算出的精确图片张数 K，规划一套用于【无缝接力向右扩图】和【后续局部动态生成】的严格 JSON 方案。\n\n"
            "核心规范：\n"
            "1. 空间气脉连贯：第 0 张到第 K-1 张是同一幅横向无缝长卷，道路、河流、山脊、建筑群必须自然向右延展，绝对不能在场景切换处突然改换天气、色温、视角高度或放入竖直遮挡墙。\n"
            "2. 衔接锚点明确：从第 1 张开始，每段必须写出具体的 left_connection（承接上一段右侧的连续道路、河岸、屋檐等元素）与右侧新展开的场景，过渡自然循序渐进。\n"
            "3. 固定机位微动：motion_prompt 仅描写画卷内部人物与自然景物的柔和动态（挑担行走、摇橹行船、柳枝拂风、流水涟漪、酒旗轻飘），严禁出现镜头移动/推拉/缩放词。\n"
            "4. 仅输出合法 JSON 对象，字段如下：\n"
            "{\n"
            '  "title": "画卷标题",\n'
            '  "global_style": "全卷统一的画派、古旧宣纸材质、工笔/青绿笔触、平视散点透视与暖色调锚点（50~70字）",\n'
            '  "parts": [\n'
            "    {\n"
            '      "index": 0,\n'
            '      "scene_name": "该段场景名称",\n'
            '      "left_connection": "左侧承接要素（第0张填：起卷首图，无左侧承接）",\n'
            '      "right_transition_hint": "该段最右侧预留的自然向右延展元素（如蜿蜒古道、延续河岸）",\n'
            '      "image_prompt": "用于生图或向右扩图的详细中文画面提示词（80~130字）",\n'
            '      "motion_prompt": "人物与景物固定机位动作提示词（45~85字）"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        user_prompt = (
            f"用户画卷要求：{user_requirement}\n"
            f"系统规划硬约束：总计生成 K = {K} 张 16:9 画片（第 0 张文生图 + 后续 M = {M} 次向右接力扩图）。\n"
            f"请输出包含完整 {K} 个有序元素的 parts 数组的 JSON 规划。"
        )

        storyboard = None
        for attempt in range(1, 4):
            print(f"[Step 1] 正在调用 {LLM_MODEL} 生成 {K} 段分镜与动作规划 (尝试 {attempt}/3)...")
            try:
                parsed = self._call_deepseek_responses_json(system_prompt, user_prompt, temperature=0.6)
                parts = parsed.get("parts", [])
                if (
                    isinstance(parts, list)
                    and len(parts) == K
                    and all(
                        isinstance(p, dict) and p.get("image_prompt") and p.get("motion_prompt")
                        for p in parts
                    )
                ):
                    for idx, p in enumerate(parts):
                        p["index"] = idx
                    parsed["plan_meta"] = math_plan
                    parsed["user_requirement"] = user_requirement
                    storyboard = parsed
                    break
                print(f"  -> [格式自检] 返回段数 ({len(parts)}) 与预期 ({K}) 不符，自动重试...")
            except Exception as e:
                print(f"  -> [解析重试] 第 {attempt} 次规划失败: {e}")

        if storyboard is None:
            raise RuntimeError(f"{LLM_MODEL} 连续 3 次未返回符合 K={K} 要求的有效 JSON 规划。")

        with open(plan_path, "w", encoding="utf-8") as f:
            json.dump(storyboard, f, ensure_ascii=False, indent=2)

        print(f"  -> 规划完成并保存至 storyboard.json：《{storyboard.get('title', '古风长卷')}》")
        for p in storyboard["parts"]:
            print(f"     [part_{p['index']}] {p['scene_name']} | 动作: {p['motion_prompt'][:34]}...")
        return storyboard

    # ---------- Step 2A：无硬边宣纸引导画布 + 内部断裂线检测 + 自动纠偏重试 ----------

    @staticmethod
    def _build_seamless_relay_canvas(prev_img: np.ndarray, keep_ratio: float = TAIL_KEEP_RATIO) -> np.ndarray:
        """
        构造【零硬边断崖】的 16:9 宣纸接力引导画布：
        - 左侧 [0, tail_w - fade_w] 100% 保留上一张图最右侧画面作为硬锚点
        - 交界带 [tail_w - fade_w, tail_w] 使用 C1 余弦平滑曲线完整淡出到 alpha=1.0（消除 75% 断崖）
        - 右侧宣纸空白区由边缘垂直平滑色带 + 微弱宣纸肌理噪点构成，避免死板色块诱发竖直分割线
        """
        h, w = prev_img.shape[:2]
        tail_w = int(round(w * keep_ratio))
        fade_w = max(48, int(round(tail_w * GUIDE_FADE_RATIO)))
        tail_strip = prev_img[:, w - tail_w :]

        # 提取右侧边缘平滑垂直色调曲线，与全局古宣纸中位色融合
        edge_strip = tail_strip[:, -32:].astype(np.float32)
        row_profile = np.median(edge_strip, axis=1, keepdims=True)
        k_h = min(351, max(3, ((h // 3) * 2) | 1))
        row_profile = cv2.GaussianBlur(row_profile, (1, k_h), 0)
        global_med = np.median(edge_strip.reshape(-1, 3), axis=0).reshape(1, 1, 3)

        bg_col = 0.45 * row_profile + 0.55 * global_med  # (h, 1, 3)
        bg_canvas = np.repeat(bg_col, w, axis=1)

        # 加入极轻微的宣纸纤维颗粒感（仅作用于空白宣纸底板），避免模型把纯色平滑区看成拼接框
        rng = np.random.default_rng(2026)
        paper_grain = rng.normal(0.0, 2.2, size=(h, w, 1)).astype(np.float32)
        bg_canvas = np.clip(bg_canvas + paper_grain, 0, 255)

        canvas = bg_canvas.copy()
        sharp_end = tail_w - fade_w
        canvas[:, :sharp_end] = tail_strip[:, :sharp_end].astype(np.float32)

        # C1 余弦曲线完整过渡到 1.0（左右导数均为 0，彻底消灭任何竖直断崖）
        t = np.linspace(0.0, np.pi, fade_w, dtype=np.float32)
        alpha = (0.5 * (1.0 - np.cos(t))).reshape(1, fade_w, 1)
        canvas[:, sharp_end:tail_w] = (
            (1.0 - alpha) * tail_strip[:, sharp_end:tail_w].astype(np.float32)
            + alpha * bg_canvas[:, sharp_end:tail_w]
        )

        return np.clip(canvas, 0, 255).astype(np.uint8)

    @staticmethod
    def _measure_seam_and_fracture(prev_img: np.ndarray, curr_img: np.ndarray) -> dict[str, Any]:
        """
        双重视觉质量检测（在 1080p 标准高度运行）：
        1. 双条带 2D 模板匹配（均落在完全清晰的硬锚点内，避开淡出带）：检测重叠宽度、垂直位移 dy 和缩放偏差；
        2. 内部断裂线检测：沿扩图过渡带扫描全高度 60% 分位垂直梯度与 LAB 色差台阶，抓出模型自己画出的竖直断裂线。
        """
        target_h = 1080
        pad_y = 44

        p1_w = int(round(prev_img.shape[1] * target_h / prev_img.shape[0]))
        p2_w = int(round(curr_img.shape[1] * target_h / curr_img.shape[0]))
        p1 = cv2.resize(prev_img, (p1_w, target_h), interpolation=cv2.INTER_AREA)
        p2 = cv2.resize(curr_img, (p2_w, target_h), interpolation=cv2.INTER_AREA)

        search_x0 = int(p1_w * 0.42)
        search_region = p1[:, search_x0:]

        exp_tail = int(round(p2_w * TAIL_KEEP_RATIO))
        fade_w = max(36, int(round(exp_tail * GUIDE_FADE_RATIO)))
        sharp_end = exp_tail - fade_w

        # 条带 A（左端）与条带 B（硬锚点右端），都严格避开淡出区
        xa0, xa1 = 24, 174
        tmpl_a = p2[pad_y : target_h - pad_y, xa0:xa1]
        res_a = cv2.matchTemplate(search_region, tmpl_a, cv2.TM_CCOEFF_NORMED)
        _, score_a, _, loc_a = cv2.minMaxLoc(res_a)
        gx_a = search_x0 + loc_a[0]
        dy_a = loc_a[1] - pad_y

        align_x = gx_a - xa0
        overlap_w = p1_w - align_x

        xb1 = max(xa1 + 140, min(p2_w - 160, sharp_end - 24))
        xb0 = xb1 - 140
        tmpl_b = p2[pad_y : target_h - pad_y, xb0:xb1]
        res_b = cv2.matchTemplate(search_region, tmpl_b, cv2.TM_CCOEFF_NORMED)
        _, score_b, _, loc_b = cv2.minMaxLoc(res_b)
        gx_b = search_x0 + loc_b[0]
        dy_b = loc_b[1] - pad_y

        dx_p2 = xb0 - xa0
        dx_p1 = gx_b - gx_a
        if score_b >= 0.42 and dx_p1 > 40:
            scale_corr = dx_p1 / float(dx_p2)
            dy_avg = 0.5 * (dy_a + dy_b)
            match_score = 0.60 * score_a + 0.40 * score_b
        else:
            scale_corr = 1.0
            dy_avg = float(dy_a)
            match_score = float(score_a)

        # ---- 2. 内部断裂线检测（扫描过渡带 [sharp_end - 40, exp_tail + 60]） ----
        p2_f = p2.astype(np.float32)
        gx = np.mean(np.abs(p2_f[:, 2:] - p2_f[:, :-2]), axis=2)  # (H, W-2)
        col_grad = np.percentile(gx, 60, axis=0)

        p2_lab = cv2.cvtColor(p2, cv2.COLOR_BGR2LAB).astype(np.float32)
        # 计算左右 12px 窗口在跨过 6px 间隙后的色彩/亮度突变
        strip_mean = cv2.boxFilter(p2_lab, -1, (12, 1))
        step_diff = np.linalg.norm(strip_mean[:, 14:] - strip_mean[:, :-14], axis=2)
        col_step = np.percentile(step_diff, 60, axis=0)

        scan_l = max(20, sharp_end - 45)
        scan_r = min(p2_w - 80, exp_tail + 65)
        ref_l = min(p2_w - 180, exp_tail + 90)
        ref_r = p2_w - 60

        base_grad = float(np.median(col_grad[ref_l:ref_r])) + 0.35
        edge_ratio = float(np.max(col_grad[scan_l:scan_r]) / base_grad)

        base_step = float(np.median(col_step[ref_l : ref_r - 14])) + 0.6
        step_ratio = float(np.max(col_step[scan_l : scan_r - 14]) / base_step)

        fracture_ratio = max(edge_ratio, step_ratio)

        min_valid_ov = int(p2_w * TAIL_KEEP_RATIO * 0.55)
        max_valid_ov = int(p2_w * TAIL_KEEP_RATIO * 1.45)
        ov_ok = min_valid_ov <= overlap_w <= max_valid_ov

        return {
            "score": float(match_score),
            "score_a": float(score_a),
            "score_b": float(score_b),
            "overlap_w": int(overlap_w),
            "align_x": int(align_x),
            "dy": float(dy_avg),
            "scale_corr": float(scale_corr),
            "fracture_ratio": float(fracture_ratio),
            "ov_ok": ov_ok,
            "p1_w": p1_w,
            "p2_w": p2_w,
        }

    @staticmethod
    def _apply_safe_scale_fix(
        prev_img: np.ndarray, cand_img: np.ndarray, geom: dict[str, Any]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        仅在检测到轻微整体缩放偏差时做纯净等比缩放（严格裁除任何拉伸边，绝不使用 BORDER_REPLICATE 污染下一轮引子）；
        垂直偏移 dy 留给最终 2D 拼接阶段统一无损裁切处理。
        """
        sc = geom["scale_corr"]
        need_scale = (SCALE_CORR_RANGE[0] <= sc <= SCALE_CORR_RANGE[1]) and (abs(sc - 1.0) >= 0.01)
        if not (geom["score_a"] >= 0.45 and need_scale):
            return cand_img, geom

        h, w = cand_img.shape[:2]
        new_w = int(round(w * sc))
        new_h = int(round(h * sc))
        scaled = cv2.resize(cand_img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # 若放大后大于原高度，居中裁回原高度；若缩小，直接保留缩小后的纯净高度（最终拼接会统一对齐）
        if new_h > h:
            y0 = (new_h - h) // 2
            scaled = scaled[y0 : y0 + h, :]
        if new_w > w:
            scaled = scaled[:, :w]

        new_geom = ScrollMasterAgent._measure_seam_and_fracture(prev_img, scaled)
        if new_geom["score"] > geom["score"] + 0.005:
            print(
                f"     [缩放纠偏] scale={sc:.3f} -> 匹配度从 {geom['score']:.4f} 提升至 {new_geom['score']:.4f}"
            )
            return scaled, new_geom
        return cand_img, geom

    def generate_outpaint_parts(self, storyboard: dict[str, Any], resume: bool = False):
        global_style = storyboard["global_style"]
        parts = storyboard["parts"]
        total_k = len(parts)

        debug_dir = os.path.join(self.work_dir, "debug_guides")
        if SAVE_DEBUG_GUIDES and total_k > 1:
            os.makedirs(debug_dir, exist_ok=True)

        print(f"\n[Step 2A] 正在使用 {SEEDREAM_MODEL} 执行柔和留尾接力扩图（共 {total_k} 张，扩图 {total_k - 1} 次）...")
        prev_img: np.ndarray | None = None

        for part in parts:
            idx = part["index"]
            save_path = os.path.join(self.work_dir, f"part_{idx}.png")

            if resume and os.path.isfile(save_path):
                print(f"  -> [跳过] 已有 part_{idx}.png")
                prev_img = imread_unicode(save_path)
                continue

            if idx == 0:
                right_hint = part.get("right_transition_hint", "画面右侧自然留出向右延展的古道或水岸")
                prompt = (
                    f"{global_style}。{part['image_prompt']}。{right_hint}。"
                    "平视散点透视构图，画面完整铺满整个16:9宣纸画幅，无边框、无文字题跋、无红印章。"
                )
                print(f"  -> 正在生成起卷首图 part_0.png ({part['scene_name']})...")
                img = self._call_seedream_55(prompt, guide_img=None)
                imwrite_unicode(save_path, img)
                prev_img = img
                print(f"     已保存 part_0.png ({img.shape[1]}x{img.shape[0]})")
            else:
                assert prev_img is not None
                guide_canvas = self._build_seamless_relay_canvas(prev_img, TAIL_KEEP_RATIO)
                if SAVE_DEBUG_GUIDES:
                    imwrite_unicode(os.path.join(debug_dir, f"guide_{idx}.jpg"), guide_canvas)

                # 优化措辞：不再用“左侧三分之一/右侧纯色块”强化分界线，改为引导顺着淡出边缘一气呵成向右续画
                base_outpaint_prompt = (
                    "这是一幅正在向右自然延展的中国古代横向长卷。输入图像左侧已绘制好古画景物，并柔和淡出过渡到右侧空白宣纸。"
                    "请严格原样保留左侧已绘景物的构图、像素位置、比例与墨色，不要改动或移动左侧已有画面；"
                    "顺着左侧淡出边缘的笔触、透视、光照与宣纸底色，一气呵成地将右侧宣纸空白区域自然续画完整。"
                    f"左侧自然承接：{part.get('left_connection', '承接左侧延续的道路、河流与山势')}。"
                    f"向右新延展的场景内容：{part['image_prompt']}。"
                    f"全图保持高度统一的画风与宣纸色温：{global_style}。"
                    "特别要求：左右衔接必须天衣无缝如同一笔绘就，严禁在画面中左部淡出交界处产生任何竖直分割线、折痕、明暗断层、画框或文字印章。"
                )

                best_img = None
                best_geom: dict[str, Any] | None = None
                best_rank = -1e9
                dynamic_feedback = ""

                for attempt in range(1, MAX_OUTPAINT_RETRIES + 1):
                    print(
                        f"  -> 正在执行第 {idx}/{total_k - 1} 次扩图 part_{idx}.png ({part['scene_name']}) "
                        f"[尝试 {attempt}/{MAX_OUTPAINT_RETRIES}]..."
                    )
                    cand_img = self._call_seedream_55(base_outpaint_prompt + dynamic_feedback, guide_img=guide_canvas)
                    raw_geom = self._measure_seam_and_fracture(prev_img, cand_img)
                    fixed_img, geom = self._apply_safe_scale_fix(prev_img, cand_img, raw_geom)

                    no_fracture = geom["fracture_ratio"] < MAX_FRACTURE_RATIO
                    passed = (
                        geom["score"] >= SEAM_SCORE_THRESHOLD
                        and geom["ov_ok"]
                        and no_fracture
                        and abs(geom["dy"]) <= 22.0
                        and (0.975 <= geom["scale_corr"] <= 1.025)
                    )

                    # 综合择优分：对出现竖直断裂线的候选图施加重罚
                    rank_score = (
                        geom["score"]
                        - (0.0 if geom["ov_ok"] else 0.5)
                        - 0.35 * max(0.0, geom["fracture_ratio"] - 1.85)
                        - 0.008 * max(0.0, abs(geom["dy"]) - 12.0)
                    )

                    tag = "通过" if passed else ("检测到明显断裂线，重绘！" if not no_fracture else "未达最优，诊断重试")
                    print(
                        f"     [Agent 自检] 匹配={geom['score']:.4f}, 重叠={geom['overlap_w']}px, "
                        f"dy={geom['dy']:+.1f}px, scale={geom['scale_corr']:.3f}, "
                        f"断裂指数={geom['fracture_ratio']:.2f} (阈值<{MAX_FRACTURE_RATIO}) -> {tag}"
                    )

                    if rank_score > best_rank:
                        best_rank = rank_score
                        best_geom = geom
                        best_img = fixed_img

                    if passed:
                        break

                    # 动态把具体缺陷反馈给下一轮提示词
                    hints = []
                    if not no_fracture:
                        hints.append(
                            "【重要纠错】上一版在画面偏左的续画交界处出现了明显的竖直断裂线和亮度断层，本次必须彻底抹平过渡带，用连贯的屋檐、树冠、河流或云气自然跨过交界处，绝不可出现任何竖直分界痕迹。"
                        )
                    if geom["score_a"] < SEAM_SCORE_THRESHOLD:
                        hints.append("【重要纠错】左侧已有古画必须与参考图像素级锁定一致，严禁重绘或重新构图。")
                    if abs(geom["scale_corr"] - 1.0) > 0.025:
                        hints.append("【重要纠错】严禁缩放画面，必须保持 1:1 等比例延续。")
                    if abs(geom["dy"]) > 22.0:
                        hints.append("【重要纠错】保持地平线与建筑高度与左侧完全平齐，禁止上下偏移。")
                    dynamic_feedback = " " + " ".join(hints)

                assert best_img is not None and best_geom is not None
                imwrite_unicode(save_path, best_img)
                prev_img = best_img
                print(
                    f"     已保存最优 part_{idx}.png "
                    f"(匹配={best_geom['score']:.4f}, 断裂指数={best_geom['fracture_ratio']:.2f})"
                )

    # ---------- Step 2B：内置 2D 对齐 + 曲线接缝 + 5层拉普拉斯多频段无缝拼接 ----------

    def stitch_master_scroll_seamless(self) -> np.ndarray:
        part_files = sorted(
            glob.glob(os.path.join(self.work_dir, "part_*.png")),
            key=lambda p: int(os.path.splitext(os.path.basename(p))[0].split("_")[1]),
        )
        if not part_files:
            raise FileNotFoundError(f"在 {self.work_dir} 中找不到 part_*.png！")

        master_path = os.path.join(self.work_dir, "master_scroll.png")
        if len(part_files) == 1:
            shutil.copyfile(part_files[0], master_path)
            img0 = imread_unicode(master_path)
            assert img0 is not None
            print(f"\n[Step 2B] 仅 1 张画片，已直接输出 {master_path} ({img0.shape[1]}x{img0.shape[0]})")
            return img0

        print(f"\n[Step 2B] 启动内置高精度多频段无缝拼接（共 {len(part_files)} 张分片）...")

        # 1. 读取全部原片并统一到首图高度（默认满血 1440p）
        raw_parts = []
        for fp in part_files:
            im = imread_unicode(fp)
            if im is None:
                raise RuntimeError(f"无法读取图片: {fp}")
            raw_parts.append(im)

        base_h = raw_parts[0].shape[0]
        parts = []
        for im in raw_parts:
            if im.shape[0] != base_h:
                new_w = int(round(im.shape[1] * base_h / im.shape[0]))
                im = cv2.resize(im, (new_w, base_h), interpolation=cv2.INTER_LANCZOS4)
            parts.append(im)

        # 2. 严格成对计算 (part_{i-1}, part_i) 的精确 2D 相对位置 (align_x_in_prev, dy_rel)
        # 绝不在整幅大画布上盲搜，彻底根除 part_2 -> part_3 跨段误匹配
        scale_to_full = base_h / 1080.0
        global_x = [0]
        global_y = [0]

        for i in range(1, len(parts)):
            g = self._measure_seam_and_fracture(parts[i - 1], parts[i])
            align_x_full = int(round(g["align_x"] * scale_to_full))
            dy_full = int(round(g["dy"] * scale_to_full)) if g["score_a"] >= 0.35 else 0

            # 兜底防异常越界
            prev_w = parts[i - 1].shape[1]
            if not (int(prev_w * 0.35) <= align_x_full <= prev_w - 64):
                align_x_full = int(round(prev_w * (1.0 - TAIL_KEEP_RATIO)))
                dy_full = 0
                print(
                    f"  -> [警告] part_{i - 1} -> part_{i} 匹配度偏低 ({g['score']:.3f})，已回退到理论重叠坐标 {align_x_full}px"
                )
            else:
                print(
                    f"  -> [精准对齐] part_{i - 1} -> part_{i}: 相对 x={align_x_full}px "
                    f"(重叠 {prev_w - align_x_full}px), 垂直校正 dy={dy_full:+d}px, 匹配度={g['score']:.4f}"
                )

            global_x.append(global_x[-1] + align_x_full)
            global_y.append(global_y[-1] + dy_full)

        # 3. 统一裁切至所有分片的公共垂直有效区间，消除上下错位且零黑边、零拉丝
        min_y = min(global_y)
        max_y = max(global_y)
        shift_y = -min_y
        crop_y0 = max_y - min_y
        crop_y1 = base_h
        common_h = crop_y1 - crop_y0
        if common_h < int(base_h * 0.80):
            # 极端漂移兜底：不做过度裁剪，改居中对齐
            crop_y0, crop_y1, common_h = 0, base_h, base_h
            aligned_parts = parts
        else:
            aligned_parts = []
            for im, gy in zip(parts, global_y):
                top_in_im = crop_y0 - (gy + shift_y)
                aligned_parts.append(im[top_in_im : top_in_im + common_h, :])
            if crop_y0 > 0:
                print(f"  -> [垂直对齐] 已自动统一裁除 {crop_y0}px 累积上下错位边缘，保持满幅无黑边 (高度 {common_h}px)")

        # 4. 逐段执行 LAB 色彩锁死 + 动态规划弯曲接缝 + 5层拉普拉斯多频段融合
        canvas = aligned_parts[0].copy()
        for i in range(1, len(aligned_parts)):
            next_img = aligned_parts[i].copy()
            x_align = global_x[i]
            curr_w = canvas.shape[1]
            next_w = next_img.shape[1]
            ov_w = curr_w - x_align

            if ov_w <= 48:
                canvas = np.hstack([canvas, next_img])
                continue

            # 4.1 温和 LAB 色彩校准（在远离右淡出边的清晰重叠区采样，消除长卷多轮接力色差）
            fade_px = int(round(next_w * TAIL_KEEP_RATIO * GUIDE_FADE_RATIO))
            sample_l = max(16, int(ov_w * 0.12))
            sample_r = max(sample_l + 32, min(ov_w - 16, ov_w - fade_px - 16))
            ov_canvas_ref = canvas[:, x_align + sample_l : x_align + sample_r]
            ov_next_ref = next_img[:, sample_l:sample_r]

            lab_c = cv2.cvtColor(ov_canvas_ref, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab_n = cv2.cvtColor(ov_next_ref, cv2.COLOR_BGR2LAB).astype(np.float32)
            delta = np.mean(lab_c, axis=(0, 1)) - np.mean(lab_n, axis=(0, 1))
            delta[0] = np.clip(delta[0], -12.0, 12.0)
            delta[1] = np.clip(delta[1], -6.0, 6.0)
            delta[2] = np.clip(delta[2], -7.0, 7.0)

            next_lab = cv2.cvtColor(next_img, cv2.COLOR_BGR2LAB).astype(np.float32)
            next_img = cv2.cvtColor(
                np.clip(next_lab + delta.reshape(1, 1, 3), 0, 255).astype(np.uint8),
                cv2.COLOR_LAB2BGR,
            )

            # 4.2 计算避开景物与淡出边的动态规划弯曲接缝
            ov_a = canvas[:, x_align:curr_w]
            ov_b = next_img[:, :ov_w]
            seam_x = _find_min_error_curved_seam(ov_a, ov_b)

            # 4.3 构造带左右缓冲翼的融合窗口，确保 5 层拉普拉斯金字塔边界绝对无接痕
            pad_l = min(96, x_align)
            pad_r = min(96, next_w - ov_w)
            win_w = pad_l + ov_w + pad_r

            roi_a = np.empty((common_h, win_w, 3), dtype=np.uint8)
            roi_a[:, : pad_l + ov_w] = canvas[:, x_align - pad_l : curr_w]
            if pad_r > 0:
                roi_a[:, pad_l + ov_w :] = np.repeat(canvas[:, curr_w - 1 : curr_w], pad_r, axis=1)

            roi_b = np.empty((common_h, win_w, 3), dtype=np.uint8)
            if pad_l > 0:
                roi_b[:, :pad_l] = np.repeat(next_img[:, 0:1], pad_l, axis=1)
            roi_b[:, pad_l:] = next_img[:, : ov_w + pad_r]

            x_grid = np.arange(win_w, dtype=np.float32).reshape(1, win_w)
            mask_b = (x_grid >= (pad_l + seam_x.reshape(common_h, 1))).astype(np.float32)

            blended_roi = _laplacian_pyramid_blend(roi_a, roi_b, mask_b, max_levels=5)

            # 4.4 组装扩展后的新长卷画布
            new_w = x_align + next_w
            new_canvas = np.empty((common_h, new_w, 3), dtype=np.uint8)
            win_start = x_align - pad_l
            new_canvas[:, :win_start] = canvas[:, :win_start]
            new_canvas[:, win_start : win_start + win_w] = blended_roi
            if ov_w + pad_r < next_w:
                new_canvas[:, win_start + win_w :] = next_img[:, ov_w + pad_r :]
            canvas = new_canvas

        imwrite_unicode(master_path, canvas)
        print(f"  -> 无缝超长画卷已输出: {master_path} (最终分辨率: {canvas.shape[1]} x {canvas.shape[0]})")
        return canvas

    # ---------- 辅助与主控入口 ----------

    def test_apis(self):
        print("=" * 64)
        print(f" 正在测试火山方舟接口连通性 (工作目录: {self.work_dir})")
        print("=" * 64)
        print(f"[1/2] 测试文本模型 ({LLM_MODEL}) -> POST {ARK_BASE_URL}/responses")
        res = self._call_deepseek_responses_json(
            system_prompt='仅返回合法 JSON：{"status": "ok", "message": "简短中文问候"}',
            user_prompt="请测试连通性并返回 JSON。",
        )
        print(f"  -> 文本接口调用成功！返回: {res}")

        print(f"[2/2] 测试生图模型 ({SEEDREAM_MODEL}) -> POST {ARK_BASE_URL}/images/generations")
        img = self._call_seedream_55(
            prompt="中国宋代青绿山水古画局部，泛黄宣纸质感，平视散点透视，无文字无印章。",
            guide_img=None,
            size=IMAGE_SIZE,
        )
        test_path = os.path.join(self.work_dir, "_api_test_seedream.png")
        imwrite_unicode(test_path, img)
        print(f"  -> 生图与下载全部成功！测试图: {test_path} ({img.shape[1]}x{img.shape[0]})")
        print("=" * 64)

    def _clean_old_outputs(self):
        for pat in ("part_*.png", "master_scroll.png", "storyboard.json"):
            for fp in glob.glob(os.path.join(self.work_dir, pat)):
                os.remove(fp)

    def run(self, user_requirement: str, length_n: float, resume: bool = False):
        t0 = time.time()
        print("=" * 68)
        print(f" ScrollVerse 超长画卷生成 Agent | 目录: {self.work_dir}")
        print(f" LLM: {LLM_MODEL} | 生图: {SEEDREAM_MODEL}")
        print("=" * 68)

        if not resume:
            self._clean_old_outputs()

        # Step 1: 长度 N 计算 + DeepSeek V4 Pro 分镜与动作规划
        storyboard = self.plan_scroll(user_requirement, length_n, resume=resume)

        # Step 2A: Seedream 5.5 无硬边留尾扩图 + 断裂线检测自检
        self.generate_outpaint_parts(storyboard, resume=resume)

        # Step 2B: 内置 2D 曲线接缝 + 拉普拉斯多频段无缝拼接
        merged = self.stitch_master_scroll_seamless()

        print("\n" + "=" * 68)
        print(f"超长画卷生成完成！总耗时: {time.time() - t0:.1f} 秒")
        print("产出文件：")
        print("  1. 分镜与动作规划:   storyboard.json")
        print(f"  2. 接力扩图原片:     part_0.png ~ part_{len(storyboard['parts']) - 1}.png")
        print(f"  3. 无缝超长画卷图:   master_scroll.png ({merged.shape[1]}x{merged.shape[0]})")
        print("=" * 68)


def main():
    parser = argparse.ArgumentParser(description="ScrollVerse 全自动规划 + 无缝接力扩图 + 超长画卷合成 Agent")
    parser.add_argument("--test-api", action="store_true", help="快速测试 DeepSeek 与 Seedream 5.5 接口连通性")
    parser.add_argument("--stitch-only", action="store_true", help="仅对当前目录下已有的 part_*.png 重新执行多频段无缝拼接")
    parser.add_argument("--length", "-n", type=float, default=None, help="画卷长度 N（16:9 屏数倍数，例如 2 或 3）")
    parser.add_argument("--style", "-s", type=str, default=None, help="用户的简单画卷风格与主题要求")
    parser.add_argument("--resume", action="store_true", help="断点续跑（保留已有分镜和满意的 part_*.png，只重画删掉的那几张）")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    agent = ScrollMasterAgent(api_key=ARK_API_KEY, work_dir=script_dir)

    if args.stitch_only:
        agent.stitch_master_scroll_seamless()
        return

    if args.test_api:
        agent.test_apis()
        return

    length_n = args.length
    if length_n is None:
        raw = input("请输入画卷长度 N（以 16:9 画幅为单位，如 2 或 3，默认 3）: ").strip()
        length_n = float(raw) if raw else 3.0

    style_req = args.style
    if not style_req:
        style_req = input("请输入画卷要求（直接回车默认北宋清明上河图繁华市井风格）: ").strip()
        if not style_req:
            style_req = "北宋张择端《清明上河图》工笔重彩长卷风格，泛黄古旧宣纸材质，从城郊春柳溪桥过渡到汴河虹桥集市与古城门楼阁。"

    agent.run(user_requirement=style_req, length_n=length_n, resume=args.resume)


if __name__ == "__main__":
    main()