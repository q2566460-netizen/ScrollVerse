> 如需“只描述主题，让大语言模型编写各段提示词，再自动生图拼接与生成动画”，优先使用 `direct` / `run` 命令，详见 [DIRECTOR_README.md](DIRECTOR_README.md)。下方 `create` 为直接提供生图指令的入口，不调用语言模型。
# ScrollVerse 命令行程序

无需网页、浏览器或本地网站服务。主要入口为 `scrollverse_cli.py`，既有 step1/2/4/5 Python 与 Blender 管线仍保留。旧网页原型可从 Git 历史找回。

## 安装

使用 Python 3.10 或更高版本（已在 Python 3.12 验证）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cli.txt
```

下方示例在仓库根目录运行。路径可以含中文和空格。

## 0. 输入故事，Seedream自动生图并拼接

```powershell
$env:ARK_API_KEY = "你的火山方舟API密钥"
.\.venv\Scripts\python.exe scrollverse_cli.py create --prompt "开头：江南村落晨雾；中间：竹林溪流与石桥；后段：沿江楼阁集市；结尾：远山落日与孤舟" --image-model "你已开通的Seedream模型ID或EndpointID" --parts 4 --out "D:\Codex\ScrollVerse\story01" --seconds 16
```

这是付费生图请求，不是离线拼图：

1. 根据完整提示词和进度安排当前段；显式的开头/中间/后段/结尾按顺序分配。未提供分段标签时，完整故事与当前进度一起发送给图像模型，不额外调用语言模型规划。
2. 先文生图生成第一段；随后把上一段尾部放在参考画布左侧，要求模型保留并向右扩展。全程调用官方 `POST /api/v3/images/generations`，图生图使用 `image` 字段。
3. 每段生成后保存原图、提示词与状态；对相邻原图重新计算真实重叠，默认匹配误差超过18即停止，避免继续生成不可靠长卷。
4. 全部匹配后输出 `master.png` 和 `overlap_report.json`，自动调用现有prepare流程，切片任务保存到 `story01\job`。
5. 检查 `story01\job\cuts_preview.jpg` 后，使用原有generate / render命令，`--job`应填写 `D:\Codex\ScrollVerse\story01\job`。

更精确控制逐段内容可重复使用 `--scene "场景描述"`。此时至少两项，场景数量决定段数。长提示词可以使用 `--prompt-file "D:\素材\故事.txt"` 代替 `--prompt`，文本编码UTF-8。

默认每段2048×1152、参考宽度512像素，均可通过 `--width`、`--height`、`--overlap` 调整；需符合所选模型实际尺寸和图像编辑能力。`--overlap`只是提示模型保留的目标宽度，输出报告里的overlap才是程序实测值。默认保留服务商AI水印。`--no-prepare`可只生图拼接，不切片。

### 中断、匹配失败和费用

- 相同故事与生图参数重运行相同命令会校验并复用已保存图片，不重复生成这些段。`images_state.json`记录提示词与校验值，不包含API密钥。
- 同步生图接口在本地超时后，程序不能确定服务商是否已经生成/计费。默认阻止重复提交；只有用户明确添加 `--retry-uncertain` 才重新请求未确认完成的段，可能重复计费。
- 重叠不可靠时原图和报告会保留。接受近似拼接可在原命令末尾加 `--allow-approx`，不会重新生成已保存图片；近似拼接可能有接缝、人物错位。
- 返回尺寸不一致时停止，原始返回保留为 `part_XXX.response-image`，不静默拉伸。
- 参考图提示词无法保证模型逐像素保留旧区域，生图到拼图流程不等于保证无缝结果。没有硬拷贝旧区域冒充匹配成功。
- 实际Seedream调用需用户开通模型并有额度。当前通过模拟接口验证文生图、参考图延展、真实重叠识别、自动prepare、中断恢复及低质量拒绝；未使用真实密钥付费验证。

官方生图接口：https://docs.volcengine.com/docs/ark/image-generation-api?lang=zh
## 1. 拼成长图并切片（已有图片）

传入已由 AI 生成或用户提供的图片文件，按从左到右顺序排列：

```powershell
.\.venv\Scripts\python.exe scrollverse_cli.py prepare --images "D:\素材\左.jpg" "D:\素材\中.jpg" "D:\素材\右.jpg" --out "D:\Codex\ScrollVerse\job01" --seconds 16
```

已有长图则跳过拼图：

```powershell
.\.venv\Scripts\python.exe scrollverse_cli.py prepare --master "D:\素材\长卷.png" --out "D:\Codex\ScrollVerse\job02" --seconds 16 --protect 500:900 --protect 2000:2400
```

`--protect 左像素:右像素` 是长图坐标系中的人物等保护范围，可重复指定；切线避开其周围安全距离。自动切线依据加权纹理梯度，**不具备人物语义识别**。请查看 `cuts_preview.jpg` 后确认。要修正保护区，应使用新的任务目录重新规划。

拼图默认拒绝较大误差；明确接受近似结果可加 `--allow-approx`。不校正旋转或透视，不保证不同重绘图无缝。原图会统一到最低高度，重叠宽度以统一后像素计。输出目录必须为空，避免覆盖已有任务。文件列表不会自动重排。

输出含 `master.png`、`slice_*.jpg`、`plan.json`、`cuts_preview.jpg`。每片有重叠上下文、固定空间坐标、进入/离开镜头时刻及所需视频时长。

## 2. Seedance 图生视频

密钥只通过环境变量读取，不保存到任务记录或代码：

```powershell
$env:ARK_API_KEY = "你的火山方舟密钥"
.\.venv\Scripts\python.exe scrollverse_cli.py generate --job "D:\Codex\ScrollVerse\job02" --model "你已开通的模型ID或EndpointID" --max-duration 15 --confirm-cuts
```

`--confirm-cuts` 表示已检查人物避让和画面顺序；此操作会消耗火山方舟额度。所选模型需支持首帧、16:9、720p及所需时长，`--max-duration` 应填写该模型的真实上限。超出时长时程序拒绝提交；缩短总展开时长后重新prepare。可用 `--prompt "..."` 自定义微动提示词，保持固定镜头、稳定边缘。

程序按官方流程提交、轮询、下载。任务 ID 存在 `tasks.json`；中断后使用相同命令继续查询，不重新提交已有任务。暂停程序不会取消云端任务，仍可能计费。不要修改已有任务的切片或plan。若云端任务失败，程序报错，不自动重复付费提交。

也可自行将对应的外部图生视频放到任务目录，按 `plan.json` 命名为 `video_000.mp4` 等。视频应与对应首帧的填充边、构图、16:9比例一致，不要另行裁剪。

## 3. 空间合成与卷轴展示

```powershell
.\.venv\Scripts\python.exe scrollverse_cli.py render --job "D:\Codex\ScrollVerse\job02"
```

最终结果为任务目录的 `scroll_16x9.mp4`（1280×720、24fps、静音，MPEG-4 Part 2编码）。可用 `--fps 30` 或 `--output "D:\作品\成片.mp4"` 改变输出。不是浏览器录屏，渲染速度不影响成片时间轴；电脑性能影响的是处理耗时。

按原切片坐标逐帧同时合成，包含重叠裁切与不透明直接接合、二维展开边缘和随展开平移的镜头。每段从进入画面时刻开始播放，其实际视频长度必须覆盖完整可见窗口。实际时长不足或提前解码结束会报错，绝不循环、倒放或静帧补齐。失败输出保留为 `.partial.mp4`，不会冒充完成视频。

## 限制与验证

- 这里实现二维展开效果，并非 Blender 三维物理卷轴；已有 `step5_blender_scroll.py` 仍供团队后续整合。
- 未实现语义分割、视频光流对齐或运动接缝优化；生成模型改动构图仍可能错位、重影。
- `create`调用Seedream从故事生成原始图片；`prepare`接受已有图片，两条路径共用后续切片与视频流程。
- 云端任务提交/查询结构通过模拟接口测试，未使用真实密钥付费验证。需在开通的实际模型上验证效果。
- 本地集成测试已执行：长图切片 → 合成带运动的测试片段 → 逐帧空间合成 → MP4编码与解码检查（96帧，1280×720），并验证短片段被拒绝。

```powershell
.\.venv\Scripts\python.exe -m unittest test_cli.py
.\.venv\Scripts\python.exe integration_test.py
```

官方API文档：https://console.volcengine.com/ark/region:cn-beijing/docs/create-video-generation-task-api



## 接缝不淡化规则

静态拼图裁掉重复区后直接接合，不做接缝渐淡。视频渲染按核心切片边界裁切并保持像素不透明，不再使用alpha渐变混合。导演和生图请求均要求禁止接缝白带、雾化带、留白带、淡出与局部曝光消退；自然雾景不能被用来遮盖接缝。文字规则不能保证模型绝不生成浅色区域，仍需检查原图。

规则已版本化为opaque_v1。旧任务文件和图片保持原样；新任务请使用新输出目录，旧规则目录不会被静默混入新规则或触发重新生成。
