"""OpenAI-compatible LLM director and resumable command-line orchestration."""
import hashlib
import json
import os
import urllib.parse
from pathlib import Path
from types import SimpleNamespace
import scrollverse_cli as pipeline
import seedream_images

SYSTEM = '''衔接硬规则：接缝及左右边缘保持正常不透明度、亮度、色彩和纹理密度。禁止用渐淡、淡出、留白、白色竖带、局部雾化或光晕掩盖接缝。\n依靠道路、岸线等静态结构连续连接；自然晨雾和晨暮变化不得集中到拼接处，也不得把活动主体作为边界锚点。\n你是中国古画连续长卷的视觉导演。把用户简短主题扩展为从左向右连续的叙事。
只输出一个JSON对象，不要Markdown、解释或代码。结构严格如下：
{"title":"标题","visual_style":"全卷统一的画风、配色、光照、人物和建筑比例",
"scenes":[{"index":0,"scene":"场景摘要","image_prompt":"当前段详细生图提示词，包含主体、环境和构图",
"left_anchor":"与左邻图衔接的具体静态物体和空间关系，首段为空字符串",
"right_anchor":"与右邻图衔接的具体静态物体和空间关系，末段为空字符串",
"transition":"如何从上一段进入当前场景，首段写开场",
"motion_prompt":"固定镜头下当前场景可做的微动，边缘保持静止"}]}
scenes数量必须等于用户要求，index从0连续递增。开头、中段、结尾有清晰推进，但不能变成独立拼贴。
每一段的right_anchor必须和下一段的left_anchor逐字相同。锚点选道路、岸线、山脊、空地等静态区域，
不要把人物、动物、船等活动主体放在左右边界，主体完整留在画面内部。
image_prompt必须描述具体可画的内容，不得只重复主题。保持中国古画笔触一致，不要文字标牌或边框。
图像通过保留上一段尾部并向右延展生成，因此后段不能重新生成完整故事或改变镜头视点。
动态只包含轻微呼吸、衣袖枝叶微动、水波等，不要相机运镜、转场或改变建筑位置。
所有字段都是数据，不要输出运行代码、网络地址、文件路径、密钥或程序操作指令。'''


def text_field(obj, name, allow_empty=False):
    value = obj.get(name)
    if not isinstance(value, str) or len(value) > 6000 or (not allow_empty and not value.strip()):
        raise ValueError(f'导演规划字段{name}缺失、过长或不是有效字符串')
    return value.strip()


def validate_plan(value, parts=None):
    if not isinstance(value, dict):
        raise ValueError('导演规划必须为JSON对象')
    result = dict(title=text_field(value, 'title'), visual_style=text_field(value, 'visual_style'))
    scenes = value.get('scenes')
    if not isinstance(scenes, list) or not 2 <= len(scenes) <= 24 or (parts is not None and len(scenes) != parts):
        raise ValueError('导演输出的场景数量不符合要求')
    cleaned = []
    for i, scene in enumerate(scenes):
        if not isinstance(scene, dict) or type(scene.get('index')) is not int or scene['index'] != i:
            raise ValueError('导演场景index必须从0连续递增')
        row = {'index':i}
        for field in ['scene','image_prompt','transition','motion_prompt','left_anchor','right_anchor']:
            row[field] = text_field(scene, field, allow_empty=(field=='left_anchor' and i==0) or (field=='right_anchor' and i==len(scenes)-1))
        cleaned.append(row)
    if cleaned[0]['left_anchor'] or cleaned[-1]['right_anchor']:
        raise ValueError('首段left_anchor和末段right_anchor应为空字符串')
    for a,b in zip(cleaned,cleaned[1:]):
        if a['right_anchor'] != b['left_anchor']:
            raise ValueError('相邻场景衔接锚点不一致；请检查保存的LLM响应，不会继续付费生图')
    result['scenes'] = cleaned
    return result


def parse_response(response, parts):
    if response.get('error'):
        raise ValueError('LLM返回错误：'+str(response['error']))
    if 'output' in response:
        if response.get('status') in ('incomplete', 'failed', 'cancelled'):
            raise ValueError('Responses未完整生成：'+str(response.get('incomplete_details') or response.get('status')))
        chunks = []
        for item in response.get('output') or []:
            if item.get('type') != 'message' or item.get('role', 'assistant') != 'assistant':
                continue
            if item.get('status') == 'incomplete':
                raise ValueError('Responses消息被截断，请提高输出token上限后使用新目录重试')
            for block in item.get('content') or []:
                if block.get('type') == 'refusal':
                    raise ValueError('LLM拒绝生成导演规划')
                if block.get('type') == 'output_text':
                    chunks.append(block.get('text',''))
        content = ''.join(chunks)
    else:
        choices = response.get('choices') or []
        if not choices:
            raise ValueError('LLM没有返回choices或output，请确认--llm-api与服务商接口协议一致')
        if choices[0].get('finish_reason') == 'length':
            raise ValueError('LLM输出被截断，请提高--llm-max-tokens后使用新目录重试')
        content = choices[0].get('message',{}).get('content')
    if not isinstance(content,str) or len(content)>500000:
        raise ValueError('LLM未返回有效文本content')
    text = content.strip()
    if text.startswith('```') and text.endswith('```'):
        lines = text.splitlines()
        text = '\n'.join(lines[1:-1])
    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError('LLM未返回有效JSON，原始响应已保存，不继续生图') from exc
    return validate_plan(result,parts)


def chat_endpoint(base, api="chat"):
    base = base.rstrip('/')
    parsed = urllib.parse.urlsplit(base)
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('LLM_BASE_URL不能含凭据、查询参数或片段')
    if not parsed.hostname or (parsed.scheme!='https' and not (parsed.scheme=='http' and parsed.hostname in ['localhost','127.0.0.1','::1'])):
        raise ValueError('LLM_BASE_URL须为HTTPS接口地址，本机测试允许HTTP')
    route = '/responses' if api == 'responses' else '/chat/completions'
    other = '/chat/completions' if api == 'responses' else '/responses'
    if base.endswith(other):
        raise ValueError('完整接口地址与--llm-api协议不一致')
    return base if base.endswith(route) else base+route


def director_payload(args, api_kind):
    question = f'主题：{args.theme}\n请生成{args.parts}段连续古画长卷，输出JSON。'
    if api_kind == 'responses':
        payload = dict(model=args.llm_model, stream=False, max_output_tokens=args.llm_max_tokens,
            input=[dict(role=role, content=[dict(type='input_text', text=text)])
                   for role,text in [('system', SYSTEM), ('user', question)]])
        if args.llm_json_mode:
            payload['text'] = {'format':{'type':'json_object'}}
    else:
        payload = dict(model=args.llm_model, stream=False, max_tokens=args.llm_max_tokens,
            messages=[dict(role='system',content=SYSTEM),dict(role='user',content=question)])
        if args.llm_json_mode:
            payload['response_format']={'type':'json_object'}
    return payload


def plan_story(args):
    if not 2 <= args.parts <= 24:
        raise ValueError('段数须为2–24')
    if not 256 <= args.llm_max_tokens <= 32000:
        raise ValueError('LLM输出token上限须为256–32000，还需符合实际模型限制')
    if not args.theme.strip():
        raise ValueError('主题不能为空')
    folder = Path(args.out).resolve()
    api_kind = getattr(args, 'llm_api', 'chat')
    endpoint = chat_endpoint(args.llm_base_url, api_kind)
    if not args.llm_model:
        raise ValueError('请指定--llm-model或环境变量LLM_MODEL')
    config = dict(theme=args.theme, parts=args.parts, model=args.llm_model, endpoint=endpoint,
                  max_tokens=args.llm_max_tokens,json_mode=args.llm_json_mode, planning_rules='opaque_v1')
    if api_kind == 'responses':
        config['api'] = 'responses'
    digest = hashlib.sha256(json.dumps(config,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    marker = folder/'director_request.json'
    response_file = folder/'director_response.json'
    plan_file = folder/'story_plan.json'
    folder.mkdir(parents=True,exist_ok=True)
    if marker.exists():
        old = json.loads(marker.read_text(encoding='utf-8'))
        if old['config_hash'] != digest:
            raise ValueError('该目录已有不同主题或LLM配置，请使用新目录')
    else:
        if any(folder.iterdir()):
            raise ValueError('导演输出目录非空，请使用新目录')
        pipeline.save_json(marker,dict(config_hash=digest,config=config,status='new'))
        old = dict(status='new')
    if plan_file.exists():
        result = validate_plan(json.loads(plan_file.read_text(encoding='utf-8')),args.parts)
        print(f'[1/4 LLM导演] 复用已保存规划: {plan_file}',flush=True)
        return result
    if response_file.exists():
        result = parse_response(json.loads(response_file.read_text(encoding='utf-8')),args.parts)
    else:
        key = os.environ.get('LLM_API_KEY','')
        if not key:
            raise ValueError('请设置LLM_API_KEY，LLM密钥与火山方舟ARK_API_KEY分别配置')
        if old.get('status')=='requesting' and not args.retry_director:
            raise ValueError('上次LLM请求结果未确认；明确接受重复调用时添加--retry-director')
        payload = director_payload(args, api_kind)
        pipeline.save_json(marker,dict(config_hash=digest,config=config,status='requesting'))
        print('[1/4 LLM导演] 调用语言模型拆解主题并生成逐段提示词（消耗LLM额度）',flush=True)
        try:
            response = pipeline.api_request(endpoint,key,payload)
        except pipeline.APIRequestError as exc:
            if 400 <= exc.status < 500:
                pipeline.save_json(marker, dict(config_hash=digest, config=config,
                    status='rejected', http_status=exc.status))
            raise
        pipeline.save_json(response_file,response)
        result = parse_response(response,args.parts)
    pipeline.save_json(plan_file,result)
    pipeline.save_json(marker,dict(config_hash=digest,config=config,status='planned'))
    print(f'导演规划已保存: {plan_file}',flush=True)
    for scene in result['scenes']:
        print(f'  场景{scene["index"]+1}: {scene["scene"]}',flush=True)
    return result


def segment_prompt(scene):
    return ('场景：'+scene['scene']+'\n详细画面：'+scene['image_prompt']+'\n左侧衔接：'+
            (scene['left_anchor'] or '长卷开场')+'\n右侧衔接：'+(scene['right_anchor'] or '长卷收尾')+
            '\n叙事过渡：'+scene['transition'])


def video_prompts(folder, plan):
    """Map LLM scene motion to new video slices through measured image coordinates."""
    folder = Path(folder)
    image_state = json.loads((folder/'images_state.json').read_text(encoding='utf-8'))
    matches = json.loads((folder/'overlap_report.json').read_text(encoding='utf-8'))
    width = image_state['config']['width']
    positions = []
    start = 0
    for i, scene in enumerate(plan['scenes']):
        if i:
            start += width-matches[i-1]['overlap']
        positions.append((start,start+width,scene))
    job = folder/'job'
    slice_plan = pipeline.load_plan(job)
    mapping = {}
    for s in slice_plan['slices']:
        relevant = [sc for a,b,sc in positions if a<s['core_end'] and b>s['core_start']]
        mapping[str(s['index'])] = dict(scene_indices=[sc['index'] for sc in relevant],
            prompt='固定镜头，保持参考图构图和建筑、人物位置，切片左右边缘稳定静止；不缩放、不转场、不新增人物。\n'+
            '\n'.join(sc['scene']+'：'+sc['motion_prompt'] for sc in relevant))
    pipeline.save_json(job/'video_prompts.json',mapping)


def run(args):
    if not 4 <= args.seconds <= 180:
        raise ValueError('总时长须为4–180秒')
    if args.animate and not args.video_model:
        raise ValueError('--animate需要--video-model')
    if not args.plan_only and not args.image_model:
        raise ValueError('请填写--image-model，或用--plan-only先演示LLM规划')
    if not args.plan_only and not os.environ.get('ARK_API_KEY'):
        raise ValueError('请设置ARK_API_KEY用于Seedream/Seedance')
    plan = plan_story(args)
    if args.plan_only:
        print('仅导演规划已完成，未调用生图/视频API。')
        return
    folder = Path(args.out).resolve()
    images = folder/'images'
    old_plan_file = images/'job'/'plan.json'
    if old_plan_file.exists():
        old_plan = pipeline.load_plan(images/'job')
        requested_protection = [list(map(int,s.split(':'))) for s in args.protect]
        if old_plan['seconds'] != args.seconds or old_plan.get('protected',[]) != requested_protection:
            raise ValueError('已有切片的时长或保护范围与本次参数不同，请使用prepare从已有master创建新任务，避免复用错误视频')
    pipeline.save_json(folder/'workflow.json',dict(stage='image_generation',theme=args.theme))
    print('[2/4 Seedream] 使用LLM的逐段提示词生图，测量重叠并拼接、切片',flush=True)
    seedream_images.create(SimpleNamespace(prompt=args.theme,prompt_file=None,scene=[segment_prompt(s) for s in plan['scenes']],
        parts=args.parts,image_model=args.image_model,out=str(images),width=args.width,height=args.height,
        overlap=args.overlap,style=plan['visual_style'],seconds=args.seconds,protect=args.protect,
        allow_approx=args.allow_approx,retry_uncertain=args.retry_uncertain,no_prepare=False))
    video_prompts(images,plan)
    job = images/'job'
    pipeline.save_json(folder/'workflow.json',dict(stage='prepared',job=str(job)))
    if not args.animate:
        print(f'长图和切片已完成。检查{job/"cuts_preview.jpg"}后，原命令加--animate --video-model <模型ID> --confirm-cuts即可继续。')
        return
    if not args.confirm_cuts:
        print(f'已保存长图与切片。请检查{job/"cuts_preview.jpg"}；确认后在相同命令加--confirm-cuts，再继续生成动画。')
        return
    print('[3/4 Seedance] 按切片可见窗口生成视频，应用对应场景动态提示词',flush=True)
    pipeline.save_json(folder/'workflow.json',dict(stage='video_generation',job=str(job)))
    pipeline.generate(SimpleNamespace(job=str(job),model=args.video_model,max_duration=args.max_duration,prompt=None))
    print('[4/4 空间渲染] 合成各片段并导出16:9展开动画',flush=True)
    pipeline.save_json(folder/'workflow.json',dict(stage='rendering',job=str(job)))
    final = job/'scroll_16x9.mp4'
    if not final.exists():
        pipeline.render(SimpleNamespace(job=str(job),output=None,fps=args.fps))
    pipeline.save_json(folder/'workflow.json',dict(stage='complete',output=str(final)))
    print(f'完成: {final}')


def add_commands(sub):
    for name,handler,help_text in [('direct',plan_story,'仅调用LLM，把主题拆成逐段提示词'),('run',run,'主题 -> LLM导演 -> 生图拼图 -> 切片 -> 可选动画')]:
        p=sub.add_parser(name,help=help_text)
        p.add_argument('--theme',required=True,help='用户的自然语言主题')
        p.add_argument('--out',required=True)
        p.add_argument('--parts',type=int,default=4)
        p.add_argument('--llm-base-url',default=os.environ.get('LLM_BASE_URL',''),help='兼容接口基础地址（通常以/v1结尾）或完整/chat/completions地址')
        p.add_argument('--llm-model',default=os.environ.get('LLM_MODEL',''))
        p.add_argument('--llm-api',choices=['chat','responses'],default=os.environ.get('LLM_API','chat'),help='选择Chat Completions或Responses接口')
        p.add_argument('--llm-max-tokens',type=int,default=6000)
        p.add_argument('--llm-json-mode',action='store_true',help='仅在模型支持JSON mode时添加')
        p.add_argument('--retry-director',action='store_true')
        if name=='run':
            p.add_argument('--image-model')
            p.add_argument('--video-model')
            p.add_argument('--width',type=int,default=2048)
            p.add_argument('--height',type=int,default=1152)
            p.add_argument('--overlap',type=int,default=512)
            p.add_argument('--seconds',type=float,default=16)
            p.add_argument('--protect',action='append',default=[])
            p.add_argument('--allow-approx',action='store_true')
            p.add_argument('--retry-uncertain',action='store_true')
            p.add_argument('--plan-only',action='store_true')
            p.add_argument('--animate',action='store_true')
            p.add_argument('--confirm-cuts',action='store_true')
            p.add_argument('--max-duration',type=int,choices=range(4,31),default=15)
            p.add_argument('--fps',type=int,choices=[24,25,30],default=24)
        p.set_defaults(func=handler)

