# 主题驱动：LLM导演 → 生图 → 拼接 → 动画

这是纯Python命令行流程，不需要网页。LLM只负责内容规划和提示词；像素重叠由程序测量，图像由Seedream生成，动画片段由Seedance生成。

## 三类模型的配置

大语言模型可以使用你自己的兼容 OpenAI Chat Completions 接口，不要求与图像模型同平台：

```powershell
cd "D:\2026 卷生万象双创项目\ScrollVerse"
$env:LLM_BASE_URL = "https://你的服务商/v1"
$env:LLM_API_KEY = "你的大语言模型密钥"
$env:LLM_MODEL = "服务商提供的语言模型名称"
$env:ARK_API_KEY = "火山方舟密钥"
```

接口需支持 `POST /chat/completions`、Bearer密钥、`messages`、`max_tokens`、非流式 `choices[0].message.content`。基础地址按服务商文档填写；也支持填写完整的 `/chat/completions` 地址。仅模型支持时才加 `--llm-json-mode`，它会发送 `response_format={"type":"json_object"}`。使用 Responses 接口时添加 `--llm-api responses`；该模式发送 input / max_output_tokens，并提取 output 中 message 的 output_text，忽略 reasoning 摘要。程序不启用联网搜索等工具，也不自动适配供应商私有协议。

密钥只由环境变量读取，规划和任务记录均不保存密钥。切勿把本机密钥写入代码或提交到GitHub。

## 已验证连接的火山方舟 DeepSeek Responses 接口

用户已实测该模型的Responses接口返回“连接成功”。程序现支持相同协议，测试导演提示词可运行：

```powershell
$env:LLM_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
$env:LLM_MODEL = "deepseek-v4-pro-ga-260813"
# LLM_API_KEY 由用户在当前终端设置，不写入文件。
.\.venv\Scripts\python.exe scrollverse_cli.py direct --theme "江南古画长卷，从清晨村落逐渐展开到傍晚的江面与远山" --parts 2 --llm-api responses --out "D:\Codex\ScrollVerse\DeepSeek导演01"
```

后续run也需添加 `--llm-api responses`，并沿用主题、段数、目录和LLM配置，才能复用规划。Responses被截断、拒绝或没有正式输出时会报错并保存原响应，不把思考摘要当作导演结果。
## 演示1：只输入主题，先看LLM规划

```powershell
.\.venv\Scripts\python.exe scrollverse_cli.py direct --theme "描绘江南从清晨到黄昏的一天，沿河展开村落、竹林、集市和远山" --parts 4 --out "D:\Codex\ScrollVerse\director01"
```

LLM输出并保存 `story_plan.json`：全局画风、各段场景、详细生图提示词、左/右衔接锚点、叙事过渡和动态提示词。程序检查JSON格式、字段、段数、索引以及相邻锚点逐字一致；不合格则保存原始响应并停止，不继续调用生图API。锚点文字一致不等于生成画面一定无缝。

## 演示2：同一主题自动执行到长图和切片

沿用同一主题、段数、LLM配置和目录，可以复用刚才的规划：

```powershell
.\.venv\Scripts\python.exe scrollverse_cli.py run --theme "描绘江南从清晨到黄昏的一天，沿河展开村落、竹林、集市和远山" --parts 4 --image-model "已开通的Seedream模型ID" --out "D:\Codex\ScrollVerse\director01" --seconds 16
```

终端会显示阶段进度：

1. LLM导演：把主题拆成逐段提示词和衔接规则。
2. Seedream：先文生图，再将前段尾部作为参考延展；逐段实测重叠、拼成长图并切片。
3. Seedance：确认切片后才提交视频生成任务。
4. 空间渲染：将视频投回切片坐标，导出16:9展开动画。

第二条命令默认运行到第2阶段，不会自动提交视频任务。目录结构：

```text
导演任务目录/
  director_request.json      LLM配置及状态，不含密钥
  director_response.json     服务商原始响应
  story_plan.json            可读的导演规划和逐段提示词
  workflow.json              当前流程阶段
  images/
    part_000.png ...         AI生成的原图
    images_state.json        真实提交的生图提示词、图片校验值
    overlap_report.json     实测重叠和误差
    master.png              完整长图
    job/
      plan.json             切片坐标、曝光窗口、所需视频时长
      cuts_preview.jpg      人物避让切线预览
      video_prompts.json    根据空间坐标映射的各切片动态提示词
      slice_000.jpg ...
```

## 演示3：继续生成动画

先查看 `images\job\cuts_preview.jpg`，确认切线未穿过人物。把下面的主题、段数、目录和模型参数保持与上一条一致：

```powershell
.\.venv\Scripts\python.exe scrollverse_cli.py run --theme "描绘江南从清晨到黄昏的一天，沿河展开村落、竹林、集市和远山" --parts 4 --image-model "已开通的Seedream模型ID" --video-model "已开通的Seedance模型ID" --out "D:\Codex\ScrollVerse\director01" --seconds 16 --animate --confirm-cuts
```

已有规划、原图、视频任务会复用。`--animate`包含Seedance调用和最终渲染；没有`--confirm-cuts`时会保存切片后停止，供人工检查，不调用视频API。若已检查，两个选项一起提供也可连续跑完整流程。

最终视频：`images\job\scroll_16x9.mp4`。输出1280×720、默认24fps、静音MP4，二维卷轴边缘徐徐展开、镜头平移，视频片段在空间上同时显示。

动态图提示词不是把第1幅图直接对应第1段视频：程序根据拼图的实测重叠推导每幅原图的位置，再按切片实际范围挑选对应场景动态说明，写入 `video_prompts.json`；`generate`会自动读取。手动 `--prompt` 可覆盖这些说明。

## 中断、限制与验证

- 相同目录和参数重运行会复用有效结果，已保存的LLM规划不会重复请求，已有图片和视频任务沿用各自恢复机制。LLM调用结果不确定时，默认拒绝再次调用；明确接受重复调用可加`--retry-director`。生图不确定请求使用`--retry-uncertain`。
- `direct`和`run --plan-only`只调用语言模型，适合先检验新接入服务；两者仍消耗LLM额度。
- AI生图和视频调用会产生费用，不保证生成模型保留参考区像素。匹配不可靠时保留图片并停止；只有明确接受近似拼接时才加`--allow-approx`。
- 人物避让仍是纹理分析与用户保护范围，不是语义检测。LLM的文字布局约束不能替代切片检查。
- 视频空间合成、时长规划和二维渲染使用本分支的CLI实现；没有自动调用团队根目录的step1/2/4/5脚本或Blender。那些脚本完整保留，便于后续选择整合。
- 真实LLM/Seedream/Seedance云端质量未使用用户密钥付费验证。已通过模拟三类API的完整串联：主题→JSON导演规划→延展图→实测重叠→切片→视频下载→实际MP4编码与解码；同时测试中断复用不会新增API请求。

运行测试：

```powershell
.\.venv\Scripts\python.exe -m unittest test_cli.py test_seedream.py test_director.py
.\.venv\Scripts\python.exe integration_test.py
```


## 接缝不淡化规则

静态拼图裁掉重复区后直接接合，不做接缝渐淡。视频渲染按核心切片边界裁切并保持像素不透明，不再使用alpha渐变混合。导演和生图请求均要求禁止接缝白带、雾化带、留白带、淡出与局部曝光消退；自然雾景不能被用来遮盖接缝。文字规则不能保证模型绝不生成浅色区域，仍需检查原图。

规则已版本化为opaque_v1。旧任务文件和图片保持原样；新任务请使用新输出目录，旧规则目录不会被静默混入新规则或触发重新生成。
