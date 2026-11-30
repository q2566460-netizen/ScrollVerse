import base64
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np
import llm_director as d


def example_plan():
    scenes=[]
    for i,name in enumerate(['晨雾村落','竹林石桥','落日孤舟']):
        scenes.append(dict(index=i,scene=name,image_prompt='画面主体完整位于中部，'+name,
            left_anchor='' if i==0 else '静态岸线'+str(i),right_anchor='' if i==2 else '静态岸线'+str(i+1),
            transition='开场' if i==0 else '沿岸线向右延展',motion_prompt=name+'中衣袖枝叶轻微摇动'))
    return dict(title='江南一日',visual_style='绢本古画，统一淡青绿色调',scenes=scenes)


class DirectorTests(unittest.TestCase):
    def test_schema_and_continuity(self):
        p=example_plan()
        self.assertEqual(d.validate_plan(p,3),p)
        bad=copy.deepcopy(p);bad['scenes'][1]['left_anchor']='不一致'
        with self.assertRaisesRegex(ValueError,'锚点不一致'):d.validate_plan(bad,3)
        with self.assertRaises(ValueError):d.validate_plan(p,4)
        with self.assertRaises(ValueError):d.parse_response({'choices':[{'message':{'content':'not JSON'}}]},3)
        self.assertEqual(d.chat_endpoint('https://example.com/v1'),'https://example.com/v1/chat/completions')
        with self.assertRaises(ValueError):d.chat_endpoint('https://key@example.com/v1')
    def test_invalid_llm_blocks_image_calls(self):
        with tempfile.TemporaryDirectory() as temp,patch.dict(d.os.environ,{'LLM_API_KEY':'test','ARK_API_KEY':'test'}):
            args=self.args(temp)
            with patch.object(d.pipeline,'api_request',return_value={'choices':[{'message':{'content':'bad'}}]}) as api,patch.object(d.seedream_images,'create') as create:
                with self.assertRaises(ValueError):d.run(args)
                self.assertEqual(api.call_count,1)
                create.assert_not_called()
                self.assertTrue((Path(temp)/'director_response.json').exists())
    def args(self,temp):
        return SimpleNamespace(theme='江南的一天',out=str(temp),parts=3,llm_base_url='https://llm.example/v1',llm_model='demo-llm',
            llm_max_tokens=6000,llm_json_mode=False,retry_director=False,image_model='demo-image',video_model='demo-video',
            width=1024,height=576,overlap=256,seconds=4,protect=[],allow_approx=False,retry_uncertain=False,
            plan_only=False,animate=True,confirm_cuts=True,max_duration=15,fps=24)
    def test_full_mock_workflow_and_resume(self):
        rng=np.random.default_rng(37)
        master=rng.integers(0,256,(576,2560,3),dtype=np.uint8)
        counts={'llm':0,'image':0,'video':0}
        videos={}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run'
            args=self.args(root)
            def api(url,key,payload=None):
                if url.endswith('/chat/completions'):
                    self.assertEqual(key,'llm-secret');counts['llm']+=1
                    return {'choices':[{'message':{'content':json.dumps(example_plan(),ensure_ascii=False)},'finish_reason':'stop'}]}
                if url.endswith('/images/generations'):
                    self.assertEqual(key,'ark-secret');i=counts['image'];counts['image']+=1
                    self.assertIn(example_plan()['scenes'][i]['image_prompt'],payload['prompt'])
                    _,raw=cv2.imencode('.png',master[:,i*768:i*768+1024])
                    return {'data':[{'b64_json':base64.b64encode(raw).decode()}]}
                if payload is not None:
                    self.assertEqual(key,'ark-secret');n=counts['video'];counts['video']+=1
                    self.assertIn('微',payload['content'][0]['text'])
                    self.assertIn('静止',payload['content'][0]['text'])
                    encoded=payload['content'][1]['image_url']['url'].split(',',1)[1]
                    ref=cv2.imdecode(np.frombuffer(base64.b64decode(encoded),np.uint8),cv2.IMREAD_COLOR)
                    ref=cv2.resize(ref,(640,360))
                    file=Path(temp)/f'clip{n}.mp4'
                    writer=cv2.VideoWriter(str(file),cv2.VideoWriter_fourcc(*'mp4v'),8,(640,360))
                    self.assertTrue(writer.isOpened())
                    for frame in range(payload['duration']*8):
                        image=ref.copy();cv2.circle(image,(320+frame%15,180),8,(0,255,255),-1);writer.write(image)
                    writer.release();videos[f'https://video.example/task{n}.mp4']=file.read_bytes()
                    return {'id':f'task{n}'}
                return {'status':'succeeded','content':{'video_url':'https://video.example/'+url.rsplit('/',1)[-1]+'.mp4'}}
            def download(url,timeout=0):return io.BytesIO(videos[url])
            with patch.dict(d.os.environ,{'LLM_API_KEY':'llm-secret','ARK_API_KEY':'ark-secret'}),patch.object(d.pipeline,'api_request',side_effect=api),patch.object(d.pipeline.urllib.request,'urlopen',side_effect=download):
                d.run(args)
                final=root/'images'/'job'/'scroll_16x9.mp4'
                self.assertTrue(final.exists())
                cap=cv2.VideoCapture(str(final));self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_WIDTH),1280);self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_HEIGHT),720);self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT),96);cap.release()
                self.assertEqual(json.loads((root/'workflow.json').read_text())['stage'],'complete')
                previous=counts.copy();d.run(args);self.assertEqual(counts,previous)
                for path in root.rglob('*.json'):
                    text=path.read_text(encoding='utf-8');self.assertNotIn('llm-secret',text);self.assertNotIn('ark-secret',text)

if __name__=='__main__':unittest.main()
