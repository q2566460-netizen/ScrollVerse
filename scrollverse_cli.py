"""ScrollVerse command-line pipeline. No browser or local web server required."""
import argparse
import base64
import json
import math
import os
import time
import urllib.request
import urllib.error
import urllib.parse
from pathlib import Path

API = 'https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks'


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def geometry(width, height, seconds, protected=(), cost=None):
    if width <= height * 16 / 9 or not 4 <= seconds <= 180:
        raise ValueError('长图需宽于16:9，总时长须为4–180秒')
    viewport = height * 16 / 9
    context = round(height * .14)
    cuts = [0]
    spans = [(a - height * .2, b + height * .2) for a, b in protected]
    while width - cuts[-1] > height * 1.48:
        prev = cuts[-1]
        candidates = range(math.ceil(prev + height * .65),
                           math.floor(min(prev + height * 1.48, width - height * .65)) + 1, 2)
        valid = [x for x in candidates if not any(a <= x <= b for a, b in spans)]
        if not valid:
            raise ValueError('保护区域过宽，无法安全切片，请调整保护范围')
        cut = min(valid, key=lambda x: (float(cost[x]) if cost is not None else 0)
                  + abs(x - prev - height * 1.12) / height * 8)
        cuts.append(cut)
        if len(cuts) > 24:
            raise ValueError('切片超过24段，请缩短长图')
    cuts.append(width)
    slices = []
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        x0, x1 = max(0, a - context), min(width, b + context)
        enter = x0 / width * seconds
        leave = seconds if x1 >= width - viewport else min(seconds, (x1 + viewport * .88) / width * seconds)
        need = leave - enter + .35
        slices.append(dict(index=i, core_start=a, core_end=b, x0=x0, x1=x1,
                           enter=enter, leave=leave, exposure=need, duration=max(4, math.ceil(need)),
                           image=f'slice_{i:03d}.jpg', video=f'video_{i:03d}.mp4'))
    return dict(version=3, width=width, height=height, seconds=seconds,
                viewport=viewport, cuts=cuts, protected=list(protected), slices=slices)


def camera(plan, t):
    reveal = plan['width'] * max(0, min(1, t / plan['seconds']))
    return reveal, max(0, min(plan['width'] - plan['viewport'], reveal - plan['viewport'] * .88))


def media():
    try:
        import cv2
        import numpy as np
        return cv2, np
    except ImportError as exc:
        raise RuntimeError('请先运行 python -m pip install -r requirements-cli.txt') from exc


def read_image(path):
    cv2, np = media()
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'无法读取图片: {path}')
    if img.shape[0] * img.shape[1] > 65_000_000:
        raise ValueError('单张图片超过6500万像素')
    return img


def write_image(path, image):
    cv2, _ = media()
    ok, data = cv2.imencode(Path(path).suffix, image)
    if not ok:
        raise RuntimeError(f'图片编码失败: {path}')
    data.tofile(str(path))


def stitch(paths, allow_approx=False):
    cv2, np = media()
    images = [read_image(p) for p in paths]
    h = min(im.shape[0] for im in images)
    images = [cv2.resize(im, (round(im.shape[1] * h / im.shape[0]), h)) for im in images]
    result, reports = images[0], []
    for i, (a, b) in enumerate(zip(images, images[1:])):
        w = a.shape[1]
        best = (float('inf'), 0)
        # Match adjacent originals; compare edge contents at the same vertical coordinate.
        for overlap in range(150, int(min(w, b.shape[1]) * .65)):
            error = float(np.abs(a[min(140,int(h*.12)):h-min(60,int(h*.06)):29, w-overlap+15:w-15:19].astype(np.float32)
                                 - b[min(140,int(h*.12)):h-min(60,int(h*.06)):29, 15:overlap-15:19].astype(np.float32)).mean())
            if error < best[0]:
                best = error, overlap
        error, overlap = best
        if not overlap or not math.isfinite(error):
            raise ValueError('图片太小，无法估算重叠')
        if error > 18 and not allow_approx:
            raise ValueError(f'接缝{i+1}匹配误差{error:.2f}>18；检查顺序，或用 --allow-approx 接受近似结果')
        result = np.concatenate([result, b[:, overlap:]], axis=1)
        if result.shape[0] * result.shape[1] > 65_000_000:
            raise ValueError('合成长图超过6500万像素')
        reports.append(dict(left=str(paths[i]), right=str(paths[i+1]), overlap=overlap, error=error))
    return result, reports


def prepare(args):
    cv2, np = media()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('输出目录已有文件，请换一个新目录，避免覆盖既有任务')
    if args.master:
        image, matches = read_image(args.master), []
    else:
        image, matches = stitch(args.images, args.allow_approx)
    h, w = image.shape[:2]
    if h < 200:
        raise ValueError('图片高度至少200像素')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    energy = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    energy[int(h*.2):int(h*.9)] *= 2
    cost = cv2.GaussianBlur(energy.mean(axis=0).reshape(1, -1), (51, 1), 0).ravel()
    spans = [tuple(map(int, s.split(':'))) for s in args.protect]
    if any(not 0 <= a < b <= w for a, b in spans):
        raise ValueError('保护范围格式为左像素:右像素，需在长图宽度内')
    plan = geometry(w, h, args.seconds, spans, cost)
    plan['matches'] = matches
    plan['master'] = 'master.png'
    write_image(out / 'master.png', image)
    preview = image.copy()
    for x in plan['cuts'][1:-1]:
        cv2.line(preview, (x, 0), (x, h-1), (0, 0, 255), max(2, w//1500))
    write_image(out / 'cuts_preview.jpg', preview)
    for s in plan['slices']:
        scale = 720 / h
        content_w = round((s['x1']-s['x0']) * scale)
        pad = (1280-content_w)//2
        tile = np.full((720, 1280, 3), (196, 221, 233), dtype=np.uint8)
        tile[:, pad:pad+content_w] = cv2.resize(image[:, s['x0']:s['x1']], (content_w, 720))
        s.update(pad=pad, content_width=content_w)
        write_image(out / s['image'], tile)
    save_json(out / 'plan.json', plan)
    print(f'已规划{len(plan["slices"])}片；所需时长：' + ', '.join(str(s['duration'])+'s' for s in plan['slices']))
    print(f'请检查 {out / "cuts_preview.jpg"}，确认切线避开人物。自动纹理分析不具备人物语义识别。')


class APIRequestError(RuntimeError):
    def __init__(self, status, detail):
        self.status = status
        super().__init__(f'HTTP {status}: {detail}')


def api_request(url, key, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={'Authorization': 'Bearer '+key, 'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        body = exc.read(16384).decode('utf-8', errors='replace')
        try:
            value = json.loads(body)
            error = value.get('error', value) if isinstance(value, dict) else value
            if isinstance(error, dict):
                detail = str(error.get('code', '')) + ': ' + str(error.get('message', error))
            else:
                detail = str(error)
        except (ValueError, TypeError):
            detail = body or str(exc.reason)
        if key:
            detail = detail.replace(key, '[REDACTED]')
        raise APIRequestError(exc.code, detail[:4000]) from None


def load_plan(folder):
    return json.loads((Path(folder) / 'plan.json').read_text(encoding='utf-8'))


def generate(args):
    folder = Path(args.job).resolve()
    plan = load_plan(folder)
    key = os.environ.get('ARK_API_KEY', '')
    if not key:
        raise ValueError('请在环境变量 ARK_API_KEY 设置火山方舟密钥，不要写入代码')
    if max(s['duration'] for s in plan['slices']) > args.max_duration:
        raise ValueError('某段所需时长超过模型上限；请缩短总展开时长并重新prepare')
    state_path = folder / 'tasks.json'
    state = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {}
    if state.get('model') and state['model'] != args.model:
        raise ValueError('该任务已有其他模型的任务记录，请使用原模型或新任务目录')
    state['model'] = args.model
    prompt = args.prompt or '固定镜头，保持工笔古画原构图、人物身份和建筑位置。仅轻微呼吸眨眼，衣袖枝叶微动，原有水面细微涟漪。两侧边缘保持静止。禁止运镜、缩放、切镜、新增人物。'
    prompts_path = folder / 'video_prompts.json'
    scene_prompts = json.loads(prompts_path.read_text(encoding='utf-8')) if prompts_path.exists() else {}
    for s in plan['slices']:
        target = folder / s['video']
        if target.exists():
            print(f'跳过已下载视频 {target.name}；render会验证时长和比例')
            continue
        task = state.get(str(s['index']), {})
        if not task:
            data_url = 'data:image/jpeg;base64,'+base64.b64encode((folder/s['image']).read_bytes()).decode()
            response = api_request(API, key, dict(model=args.model, content=[dict(type='text', text=args.prompt or scene_prompts.get(str(s['index']), {}).get('prompt', prompt)),
                dict(type='image_url', image_url=dict(url=data_url), role='first_frame')], duration=s['duration'],
                ratio='16:9', resolution='720p', watermark=True))
            task = dict(id=response['id'], status='submitted')
            state[str(s['index'])] = task
            save_json(state_path, state)
        print(f'查询切片{s["index"]}: {task["id"]}', flush=True)
        start = time.monotonic()
        while True:
            response = api_request(API+'/'+urllib.parse.quote(task['id'], safe=''), key)
            task['status'] = response['status']
            save_json(state_path, state)
            if task['status'] == 'succeeded':
                url = response['content']['video_url']
                if urllib.parse.urlparse(url).scheme != 'https':
                    raise ValueError('视频下载地址不是HTTPS')
                temp = target.with_suffix('.download')
                with urllib.request.urlopen(url, timeout=180) as r, temp.open('wb') as f:
                    size = 0
                    while chunk := r.read(1024*1024):
                        size += len(chunk)
                        if size > 300*1024*1024:
                            raise ValueError('单段视频超过300MB')
                        f.write(chunk)
                temp.replace(target)
                print(f'已下载 {target.name}')
                break
            if task['status'] in ('failed', 'expired', 'cancelled'):
                raise RuntimeError('云端任务失败：'+str(response.get('error', task['status'])))
            if time.monotonic()-start > 1800:
                raise TimeoutError('轮询超时，任务ID已保存；重运行generate可继续查询')
            time.sleep(5)
    print('生成完成，可以运行render')


class Clip:
    def __init__(self, path, spec):
        cv2, _ = media()
        self.cap = cv2.VideoCapture(str(path))
        self.frame = None
        self.index = -1
        if not self.cap.isOpened():
            raise ValueError(f'无法打开视频: {path}')
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        n = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        w, h = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH), self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not 1 <= self.fps <= 240 or not h or abs(w/h-16/9) > .04:
            self.cap.release()
            raise ValueError(f'视频帧率或16:9比例无效: {path}')
        if n/self.fps < spec['exposure']:
            self.cap.release()
            raise ValueError(f'{path.name} 时长{n/self.fps:.2f}s不足，需要{spec["exposure"]:.2f}s；不能静帧补齐')

    def at(self, seconds):
        desired = math.floor(max(0, seconds)*self.fps)
        while self.index < desired:
            ok, self.frame = self.cap.read()
            if not ok:
                raise ValueError('视频提前结束或解码失败，停止渲染')
            self.index += 1
        return self.frame


def render(args):
    cv2, np = media()
    folder = Path(args.job).resolve()
    plan = load_plan(folder)
    master = read_image(folder / plan['master'])
    if master.shape[:2] != (plan['height'], plan['width']):
        raise ValueError('master尺寸与plan不一致')
    target = Path(args.output).resolve() if args.output else folder/'scroll_16x9.mp4'
    if target.exists():
        raise ValueError('输出视频已存在，请指定新文件名，避免覆盖')
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.stem+'.partial.mp4')
    clips = []
    writer = None
    try:
        for s in plan['slices']:
            clips.append(Clip(folder/s['video'], s))
        writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (1280,720))
        if not writer.isOpened():
            raise RuntimeError('无法创建MP4编码器')
        scale = 720/plan['height']
        pano_w = round(plan['width']*scale)
        base = cv2.resize(master, (pano_w,720))
        frames = math.ceil(plan['seconds']*args.fps)
        for f in range(frames):
            # Include fully unfolded end state on last frame.
            t = plan['seconds']*f/max(1, frames-1)
            reveal, cam = camera(plan, t)
            cam_px = max(0, min(pano_w-1280, round(cam*scale)))
            view = base[:, cam_px:cam_px+1280].copy()
            for s, clip in zip(plan['slices'], clips):
                if not s['enter'] <= t <= s['leave']:
                    continue
                frame = cv2.resize(clip.at(t-s['enter']), (1280,720))
                tile = frame[:, s['pad']:s['pad']+s['content_width']]
                left, right = round(s['x0']*scale)-cam_px, round(s['x1']*scale)-cam_px
                tile = cv2.resize(tile, (right-left,720))
                a, b = max(0,left), min(1280,right)
                if a >= b:
                    continue
                if s['index']:
                    fade = max(1, round((s['core_start']-s['x0'])*scale))
                    alpha = np.minimum(1, np.arange(right-left,dtype=np.float32)/fade)[a-left:b-left][None,:,None]
                    view[:,a:b] = (tile[:,a-left:b-left]*alpha+view[:,a:b]*(1-alpha)).astype(np.uint8)
                else:
                    view[:,a:b] = tile[:,a-left:b-left]
            edge = round(reveal*scale)-cam_px
            view[:,max(0,min(1280,edge)):] = (27,37,48)
            cv2.rectangle(view, (edge-8,0), (edge+8,719), (80,132,175), -1)
            cv2.line(view,(edge-2,0),(edge-2,719),(155,198,219),4)
            writer.write(view)
            if f % (args.fps*2) == 0:
                print(f'渲染 {f+1}/{frames}', flush=True)
        writer.release()
        writer = None
        temp.replace(target)
        save_json(folder/'render_report.json', dict(output=str(target), width=1280,height=720,
                  fps=args.fps,frames=frames,duration=frames/args.fps,mode='spatial_2d_reveal'))
        print(f'完成: {target}')
    finally:
        if writer is not None:
            writer.release()
        for clip in clips:
            clip.cap.release()


def main():
    parser = argparse.ArgumentParser(description='ScrollVerse 无网页命令行长卷管线')
    sub = parser.add_subparsers(dest='command', required=True)
    from seedream_images import add_command
    add_command(sub)
    from llm_director import add_commands
    add_commands(sub)
    p = sub.add_parser('prepare', help='拼图、避让切片和时长规划')
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--master', help='已有长图路径')
    source.add_argument('--images', nargs='+', help='从左到右排列的原图路径')
    p.add_argument('--out', required=True, help='新建的任务目录')
    p.add_argument('--seconds', type=float, default=16)
    p.add_argument('--protect', action='append', default=[], help='人物保护范围，左像素:右像素，可重复指定')
    p.add_argument('--allow-approx', action='store_true')
    p.set_defaults(func=prepare)
    p = sub.add_parser('generate', help='提交Seedance任务并持久化任务ID，重运行可恢复查询')
    p.add_argument('--job', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--max-duration', type=int, choices=range(4,31), default=15)
    p.add_argument('--prompt')
    p.add_argument('--confirm-cuts', action='store_true', required=True, help='确认已人工检查切线，生成将消耗API额度')
    p.set_defaults(func=generate)
    p = sub.add_parser('render', help='逐帧空间合成并编码16:9 MP4，不依赖实时播放')
    p.add_argument('--job', required=True)
    p.add_argument('--output')
    p.add_argument('--fps', type=int, choices=[24,25,30], default=24)
    p.set_defaults(func=render)
    args = parser.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        print('已停止。已提交云端任务可能继续计费；任务记录保存在任务目录。')
        raise SystemExit(130)
    except Exception as exc:
        print(f'错误: {exc}')
        raise SystemExit(1)


if __name__ == '__main__':
    main()




