<div align="center">

<br />

# 卷 生 万 象

**中华文化活态长卷生成智能体**  
*ScrollVerse: An Intelligent Agent for Generating Living Scrolls of Chinese Culture*

<br />

![Python](https://img.shields.io/badge/Python-3.10%2B-221E1A?style=flat-square&logo=python&logoColor=F5F0E6)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%26%20SSE-4A6B5D?style=flat-square&logo=fastapi&logoColor=F5F0E6)
![OpenCV](https://img.shields.io/badge/OpenCV-Multi--Band%20Stitching-B5925B?style=flat-square)
![Blender](https://img.shields.io/badge/Blender-3D%20Physical%20Scroll-A33226?style=flat-square&logo=blender&logoColor=F5F0E6)
![Volcengine Ark](https://img.shields.io/badge/Volcengine%20Ark-DeepSeek%20V4%20Pro%20%7C%20Seedream%205.5-5E554B?style=flat-square)

<br />

[设计理念](#设计理念) · [系统架构](#系统架构与渲染管线) · [快速开始](#快速开始) · [接口规范](#对外-api-规范) · [项目结构](#项目结构) · [开发路线](#开发路线-roadmap)

</div>

---

> **以大模型执笔构境，以计算机视觉无缝装裱，以物理卷轴赋形流转。**  
> 本项目面向中国传统长卷绘画（如《清明上河图》《千里江山图》《姑苏繁华图》），构建了一套从**自然语言题意规划、无缝超宽画卷生成**到**局部活态动态演化与 3D 物理卷轴匀速展开**的全链路智能体系统。

---

## 设计理念

传统端到端文生视频或单次扩图模型在生成中国古代超长画卷时，普遍面临**画幅受限、跨段接缝断裂、多轮色温漂移**以及**长镜头横移拖影**四大难题。**卷生万象（ScrollVerse）**通过工程级解耦架构系统性地解决了上述痛点：

| 维度 | 核心机制 | 实现效果 |
| :--- | :--- | :--- |
| **确定性分镜规划** | 数学公式精确推导画片数 $K$ 与扩图次数 $M$，约束 `DeepSeek V4 Pro` 输出连贯分镜与固定机位动作脚本 | 道路、河岸、山势与人物气脉左右贯通，彻底消除模型算术幻觉 |
| **零断崖接力扩图** | $C^1$ 余弦柔和过渡宣纸引导画布 + 双条带 2D 对齐 + 内部竖直断裂线检测与动态反馈重试 | 从源头阻断 `Seedream 5.5` 扩图边界折痕、缩放漂移与色彩断层 |
| **多频段无缝装裱** | 相邻帧精准 2D 配准 + LAB 色彩锁定 + 动态规划避景弯曲接缝 + 5 层拉普拉斯金字塔融合 | 低频百像素宽域匀光、高频窄带防重影，直出无损超宽长图 |
| **动静解耦活态渲染** | 将 **局部固定机位微动（Seedance I2V）** 与 **Blender 3D 阿基米德螺旋物理卷轴展开** 彻底分离 | 画面内人物舟车细腻微动，全局卷轴以 `LINEAR` 数学严格匀速展开，零拖影 |
| **宋韵画案与开放服务** | 零构建古风 Web 前端 + 标准 FastAPI 异步任务引擎与 SSE 实时流推送 | 支持拖拽/滚轮/原寸细览/自动缓展、藏卷阁持久化与无损原图一键下载 |

---

## 系统架构与渲染管线

```mermaid
flowchart LR
    A["用户题意 + 画卷长度 N"] --> B["Stage 1 · 导演规划<br/>DeepSeek V4 Pro"]
    B --> C["Stage 2 · 柔和留尾扩图 & 自检<br/>Seedream 5.5 + 断裂线检测"]
    C --> D["多频段无缝装裱<br/>弯曲寻缝 + 拉普拉斯金字塔"]
    D --> E["无损超宽长卷<br/>master_scroll.png"]
    E --> F["Web 画案展台 / REST API<br/>实时赏览 · 藏卷阁 · 下载"]
    E --> G["Stage 3 · 自适应避让切片<br/>step2_smart_crop.py"]
    G --> H["Stage 4 · 局部微动 & 视频缝合<br/>Seedance I2V + step4_stitch_videos.py"]
    H --> I["Stage 5 · 3D 物理卷轴展开<br/>Blender bpy · step5_blender_scroll.py"]
```

### 核心模块说明

1. **全自动静态长卷智能体（`scroll_stage12_agent.py`）**  
   输入简短画卷要求与屏数 $N$，自动完成分镜与动作提示词规划（`storyboard.json`）、柔和留尾 36% 接力扩图、内部断裂线与几何偏差自检重试，最终内置 5 层拉普拉斯金字塔多频段无缝合成超宽无损底图 `master_scroll.png`。
2. **Web 画案服务与对外 API（`server.py` + `static/index.html`）**  
   提供异步并发任务调度、按 `job_id` 独立隔离的磁盘持久化存储、SSE 实时进度推送与 OpenAPI 交互文档；前端以素宣留白美学打造横向物理卷轴展台，支持全向原寸细览与无损下载。
3. **自适应避让切片（`step2_smart_crop.py`）**  
   基于古画笔触梯度能量分析，自动避开人物、车马与船只主体切分出高质量分镜子图（`slice_*.png`）。
4. **局部固定机位动态合成（Seedance I2V + `step4_stitch_videos.py`）**  
   对各分镜独立生成固定机位局部微动视频，经首帧金字塔自动对齐、动态规划避动曲线寻缝与双频段融合，合成为无缝超宽动态贴图 `stitched_scroll.mp4`。
5. **Blender 3D 物理卷轴渲染（`step5_blender_scroll.py`）**  
   通过 `bpy` 全自动构建红木鎏金玉石卷轴、阿基米德螺旋剥离曲线与传统绫边装裱，`Standard` 色彩直出并强制线性插值（`LINEAR`）驱动卷轴旋转与摄像机匀速横移。

---

## 界面与成品预览

> *可在 `assets/` 目录放入前端截图与生成长卷预览图后取消下方注释以在 GitHub 主页展示：*
>
> `<!-- ![卷生万象画案界面](assets/web_studio_preview.png) -->`  
> `<!-- ![无缝超长古风画卷成片](assets/scroll_demo.jpg) -->`

---

## 快速开始

### 1. 环境安装

建议使用 Python 3.10+ 环境：

```bash
pip install -r requirements.txt
```

### 2. 配置火山方舟密钥

复制模板文件 `.env.example` 为 `.env`，填入你的火山引擎方舟 API Key（`.env` 已被 `.gitignore` 忽略，不会上传至仓库）：

```env
ARK_API_KEY=your_volcengine_ark_api_key_here
SCROLL_HOST=127.0.0.1
SCROLL_PORT=8000
```

> 若暂不配置 `.env`，也可在启动后通过 Web 页面中的「高级接口设置」临时填入密钥（仅内存使用，不落盘）。

### 3. 启动「卷生万象」Web 画案与 API 服务（推荐）

```bash
# Windows（若系统存在 python 别名冲突，推荐使用 py 启动器）
py -m uvicorn server:app --host 127.0.0.1 --port 8000

# 或直接双击根目录下的 start.bat 一键启动
```

启动完成后访问：
* **古风画案前端**：`http://127.0.0.1:8000`
* **Swagger 接口文档**：`http://127.0.0.1:8000/docs`

### 4. 命令行独立运行与 3D 活态视频渲染管线

```bash
# A. 命令行直接规划并生成超宽无损长卷 (master_scroll.png)
py scroll_stage12_agent.py --length 3 --style "北宋青绿山水《千里江山图》风格，群峰叠翠、渔舟唱晚、古桥酒肆"

# B. 活态视频切片、曲线缝合与 Blender 3D 卷轴展开渲染
py step2_smart_crop.py
py step4_stitch_videos.py
blender -b -P step5_blender_scroll.py
```

---

## 对外 API 规范

服务启动后即可作为独立微服务接入第三方系统（完整请求体与在线调试见 `/docs`）：

| 方法与端点 | 说明 |
| :--- | :--- |
| `GET /api/v1/health` | 检查服务健康状态、激活模型与密钥就绪情况 |
| `GET /api/v1/estimate?length_n=2.5` | 根据画卷长度 $N$ 推演所需张数 $K$、扩图次数与预估像素 |
| `POST /api/v1/scrolls` | 提交长卷生成任务（参数：`style`, `length_n`, 可选 `api_key`），返回 `job_id` |
| `GET /api/v1/scrolls` | 查询历史藏卷任务列表 |
| `GET /api/v1/scrolls/{job_id}` | 获取任务状态、进度百分比、分镜详情与产物地址 |
| `GET /api/v1/scrolls/{job_id}/events` | 订阅 SSE 实时进度事件流 |
| `GET /api/v1/scrolls/{job_id}/preview` | 获取 Web 展台高清轻量预览图（JPEG） |
| `GET /api/v1/scrolls/{job_id}/download` | 下载带中文画卷标题的无损原图（PNG） |
| `DELETE /api/v1/scrolls/{job_id}` | 删除指定历史作品并清理磁盘目录 |

---

## 项目结构

<details>
<summary>点击展开目录清单</summary>

```text
ScrollVerse/
├── scroll_stage12_agent.py   # 核心智能体：DeepSeek 分镜规划 + Seedream 柔和扩图自检 + 多频段无缝拼接
├── server.py                 # FastAPI 工业级后端服务（异步队列、任务隔离、SSE 流、REST API）
├── static/
│   └── index.html            # 「卷生万象」单文件宋韵古风前端（零构建依赖）
├── step1_merge_parts.py      # 独立静态分片拼接脚本
├── step2_smart_crop.py       # 梯度能量自适应避让切片脚本
├── step4_stitch_videos.py    # 动态视频避动曲线寻缝与双频段融合脚本
├── step5_blender_scroll.py   # Blender Python (bpy) 3D 物理卷轴建模与匀速展开渲染脚本
├── start.bat                 # Windows 一键启动脚本
├── requirements.txt          # Python 依赖清单
├── .env.example              # 环境变量配置模板（无密钥）
└── .gitignore                # Git 忽略规则（自动排除 .env、outputs/ 与大体积产物）
```

</details>

---

## 开发路线 (Roadmap)

- [x] 超宽长卷柔和留尾扩图、断裂线自检与 5 层拉普拉斯多频段无缝拼接算法
- [x] 接入 `DeepSeek V4 Pro` 导演规划与 `Seedream 5.5` 图像生成 API，实现文生超宽长卷全自动 Agent
- [x] 包装工业级 FastAPI 对外接口、历史任务隔离持久化与「卷生万象」古风极简 Web 前端
- [x] 梯度能量自适应避让切片算法（`step2_smart_crop.py`）
- [x] 多帧率视频避动曲线接缝与双频段无缝拼接（`step4_stitch_videos.py`）
- [x] Blender Python (`bpy`) 自动化 3D 阿基米德螺旋卷轴建模与线性匀速渲染（`step5_blender_scroll.py`）
- [ ] 将 Seedance 图生视频 API 与 Blender 无头渲染接入 Web 端，实现一键输出活态长卷成片

---

<div align="center">

<sub>卷生万象 · ScrollVerse — 以现代智能体技术延续东方长卷美学</sub>

</div>