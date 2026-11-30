"""Seedream text -> relay image generation -> measured stitching -> preparation."""
import base64
import hashlib
import json
import os
import re
import urllib.request
from pathlib import Path
from types import SimpleNamespace
import scrollverse_cli as pipeline

IMAGE_API = 'https://ark.cn-beijing.volces.com/api/v3/images/generations'
DEFAULT_STYLE = '中国古代工笔山水人物长卷，绢本水墨淡设色，统一笔触、人物比例、视点和光照，无文字无边框。'


SEAM_RULES = ('最高优先级的衔接规则：左右边缘和重叠区保持与邻图相同的正常不透明度、亮度、颜色、对比度和纹理密度。'
              '禁止为接缝添加渐淡、淡出、白色竖带、雾化带、留白带、光晕或虚化遮挡。'
              '衔接依靠同一道路、岸线、建筑和地形的空间连续，不依靠颜色消退。'
              '即使故事包含晨雾或晨暮变化，也不能把变化集中成拼接处的竖向白带。')


def scene_instructions(prompt, scenes, parts):
    if scenes:
        return scenes
    # Respect explicitly labelled story phases before falling back to progress guidance.
    labelled = re.split(r'(?:^|[；;\n])\s*(?:开头|开始|中间|中段|后段|结尾|最后)\s*[:：]', prompt)
    phases = [p.strip() for p in labelled[1:] if p.strip()]
    if phases:
        return [phases[round(i*(len(phases)-1)/max(1,parts-1))] for i in range(parts)]
    return [f'表现完整故事从左到右第{i+1}/{parts}段的内容，叙事进度{i/max(1,parts-1):.0%}；不要把全部情节挤入一段。' for i in range(parts)]


def request_image(payload, key):
    return pipeline.api_request(IMAGE_API, key, payload)


def image_bytes(response):
    if response.get('error'):
        raise RuntimeError('Seedream错误: '+str(response['error']))
    data = response.get('data') or []
    if len(data) != 1:
        raise ValueError('接口需返回单张图片，实际数量='+str(len(data)))
    item = data[0]
    if item.get('error'):
        raise RuntimeError('Seedream图片错误: '+str(item['error']))
    if item.get('b64_json'):
        raw = base64.b64decode(item['b64_json'], validate=True)
    elif item.get('url'):
        url = item['url']
        if not url.startswith('https://'):
            raise ValueError('图片下载链接必须为HTTPS')
        with urllib.request.urlopen(url, timeout=120) as r:
            raw = r.read(40*1024*1024+1)
    else:
        raise ValueError('接口没有返回图片数据或下载链接')
    if not raw or len(raw) > 40*1024*1024:
        raise ValueError('图片为空或超过40MB')
    return raw


def reference_canvas(previous, overlap):
    cv2, np = pipeline.media()
    h, w = previous.shape[:2]
    ref = np.full_like(previous, (196, 221, 233))
    ref[:, :overlap] = previous[:, w-overlap:]
    ok, encoded = cv2.imencode('.png', ref)
    if not ok:
        raise RuntimeError('参考图编码失败')
    return 'data:image/png;base64,'+base64.b64encode(encoded).decode()


def create(args):
    key = os.environ.get('ARK_API_KEY', '')
    if not key:
        raise ValueError('请先设置 ARK_API_KEY；不要将密钥写入代码或提示词')
    prompt = Path(args.prompt_file).read_text(encoding='utf-8-sig') if args.prompt_file else args.prompt
    prompt = prompt.strip()
    if not prompt:
        raise ValueError('故事提示词不能为空')
    if not 4 <= args.seconds <= 180:
        raise ValueError('总展开时长须为4–180秒')
    for span in args.protect:
        a, b = map(int, span.split(':'))
        if not 0 <= a < b:
            raise ValueError('人物保护范围格式应为左像素:右像素')
    parts = len(args.scene) if args.scene else args.parts
    if not 2 <= parts <= 24:
        raise ValueError('生图段数须为2–24；使用--scene时段数由场景数量决定')
    if args.width < 512 or args.height < 512 or args.width*args.height > 12_000_000:
        raise ValueError('每段宽高至少512，像素总量不得超过1200万；还需符合模型实际尺寸要求')
    if not 150 <= args.overlap < min(args.width*.65, args.width-150):
        raise ValueError('参考重叠需至少150像素且小于宽度的65%')
    if args.height*(args.width*parts-150*(parts-1)) > 65_000_000:
        raise ValueError('估计长卷超过6500万像素，请减少段数或单图尺寸')
    scenes = scene_instructions(prompt, args.scene, parts)
    config = dict(model=args.image_model, prompt=prompt, scenes=scenes, style=args.style,
                  width=args.width, height=args.height, overlap=args.overlap, seam_policy='opaque_v1')
    digest = hashlib.sha256(json.dumps(config, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    folder = Path(args.out).resolve()
    state_path = folder/'images_state.json'
    folder.mkdir(parents=True, exist_ok=True)
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state.get('config_hash') != digest:
            raise ValueError('该目录的故事或生图参数不同，请使用新的输出目录')
    else:
        if any(folder.iterdir()):
            raise ValueError('输出目录非空且没有生图记录，请使用新目录')
        state = dict(config_hash=digest, config=config, parts=[])
        pipeline.save_json(state_path, state)
    cv2, np = pipeline.media()
    paths, matches = [], []
    for i, scene in enumerate(scenes):
        name = f'part_{i:03d}.png'
        target = folder/name
        record = next((r for r in state['parts'] if r['index'] == i), None)
        if target.exists():
            if not record or record.get('status') != 'saved':
                raise ValueError(f'{name}没有有效记录，请检查文件，不会自动覆盖')
            raw_hash = hashlib.sha256(target.read_bytes()).hexdigest()
            if record['sha256'] != raw_hash:
                raise ValueError(f'{name}已被修改，停止以防使用错误的参考图')
            print(f'复用已保存原图 {name}', flush=True)
        else:
            if record and not args.retry_uncertain:
                raise ValueError(f'第{i+1}段之前的请求未完成，服务商可能已计费。确认需要重新请求时加--retry-uncertain')
            previous = pipeline.read_image(paths[-1]) if paths else None
            text = (args.style+'\n完整故事：'+prompt+f'\n当前是第{i+1}/{parts}段。只表现当前场景：'+scene)
            payload = dict(model=args.image_model, prompt=text, size=f'{args.width}x{args.height}',
                           response_format='b64_json', watermark=True)
            if previous is not None:
                payload['image'] = reference_canvas(previous, args.overlap)
                payload['prompt'] += (f'\n参考图左侧{args.overlap}像素为前一段最右侧内容。'
                    f'严格保留左侧[0,{args.overlap})区域的构图、比例、位置、颜色与像素细节；'
                    '仅向右延展剩余空白，保持建筑线条、地面、树枝连续。不要缩放、移动或重画保留区域。')
            else:
                payload['prompt'] += '\n生成横向长卷开头，右侧留出自然可延展的场景。'
            payload['prompt'] += '\n'+SEAM_RULES
            if not record:
                record = dict(index=i, file=name, attempts=0)
                state['parts'].append(record)
            record.update(status='requesting', attempts=record['attempts']+1, prompt=payload['prompt'])
            pipeline.save_json(state_path, state)
            print(f'Seedream生图 {i+1}/{parts}（会消耗API额度）', flush=True)
            response = request_image(payload, key)
            raw = image_bytes(response)
            # Preserve the original encoded response before validating dimensions.
            (folder/f'part_{i:03d}.response-image').write_bytes(raw)
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (args.height, args.width):
                raise ValueError('返回图尺寸与请求不一致或解码失败。原始返回已保留；请检查所选模型支持的尺寸')
            pipeline.write_image(target, image)
            record.update(status='saved', sha256=hashlib.sha256(target.read_bytes()).hexdigest())
            pipeline.save_json(state_path, state)
        paths.append(target)
        if i:
            try:
                _, pair_report = pipeline.stitch(paths[-2:], allow_approx=True)
                match = pair_report[0]
                matches.append(match)
                pipeline.save_json(folder/'overlap_report.json', matches)
                print(f'接缝{i}: 估算重叠{match["overlap"]}像素，误差{match["error"]:.2f}', flush=True)
                if match['error'] > 18 and not args.allow_approx:
                    raise ValueError('重叠匹配不可靠，原图已保存。检查画面；接受近似拼接可用原命令加--allow-approx继续，不会重生成已保存的图片')
            except Exception:
                pipeline.save_json(folder/'overlap_report.json', matches)
                raise
    master, matches = pipeline.stitch(paths, args.allow_approx)
    pipeline.write_image(folder/'master.png', master)
    pipeline.save_json(folder/'overlap_report.json', matches)
    print(f'长卷已保存: {folder/"master.png"}', flush=True)
    if args.no_prepare:
        return
    job = folder/'job'
    if (job/'plan.json').exists():
        print(f'已有切片计划，不覆盖: {job}。需要改变时长/保护范围时请用prepare创建新任务目录。')
        return
    pipeline.prepare(SimpleNamespace(out=str(job), master=str(folder/'master.png'), images=None,
                     allow_approx=args.allow_approx, seconds=args.seconds, protect=args.protect))
    print(f'下一步: generate --job "{job}" --model <Seedance模型ID> --confirm-cuts')


def add_command(sub):
    p = sub.add_parser('create', help='故事提示词 -> Seedream分段生图 -> 重叠识别拼图 -> 切片')
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--prompt', help='完整故事，建议包含开头、中间、后段、结尾')
    source.add_argument('--prompt-file', help='UTF-8故事文本文件')
    p.add_argument('--scene', action='append', default=[], help='逐段指定场景，至少两项，可重复；数量决定段数')
    p.add_argument('--parts', type=int, default=4)
    p.add_argument('--image-model', required=True, help='已开通的Seedream模型ID/EndpointID')
    p.add_argument('--out', required=True, help='新建的生图目录；相同参数可重运行复用已保存图片')
    p.add_argument('--width', type=int, default=2048)
    p.add_argument('--height', type=int, default=1152)
    p.add_argument('--overlap', type=int, default=512, help='希望参考图保留的宽度；实际重叠另行测量')
    p.add_argument('--style', default=DEFAULT_STYLE)
    p.add_argument('--seconds', type=float, default=16)
    p.add_argument('--protect', action='append', default=[])
    p.add_argument('--allow-approx', action='store_true')
    p.add_argument('--retry-uncertain', action='store_true', help='明确允许重新请求未确认完成的生图，可能重复计费')
    p.add_argument('--no-prepare', action='store_true', help='仅生图拼接，不自动切片')
    p.set_defaults(func=create)


