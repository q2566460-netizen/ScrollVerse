import base64
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np
import seedream_images as s

class SeedreamTests(unittest.TestCase):
    def args(self, folder, **kwargs):
        a=dict(prompt='开头：村落；中间：石桥；结尾：远山',prompt_file=None,scene=[],parts=3,
               image_model='test-model',out=str(folder),width=1024,height=576,overlap=256,
               style='古画',seconds=8,protect=[],allow_approx=False,retry_uncertain=False,no_prepare=False)
        a.update(kwargs)
        return SimpleNamespace(**a)
    def response(self, image):
        ok,raw=cv2.imencode('.png',image)
        self.assertTrue(ok)
        return {'data':[{'b64_json':base64.b64encode(raw).decode()}]}
    def test_create_and_resume(self):
        rng=np.random.default_rng(42)
        master=rng.integers(0,256,(576,2560,3),dtype=np.uint8)
        calls=[]
        def api(payload,key):
            i=len(calls);calls.append(payload)
            self.assertEqual(key,'test-secret')
            self.assertEqual(payload['size'],'1024x576')
            self.assertIn(s.SEAM_RULES,payload['prompt'])
            if i:
                ref=payload['image'].split(',',1)[1]
                im=cv2.imdecode(np.frombuffer(base64.b64decode(ref),np.uint8),cv2.IMREAD_COLOR)
                np.testing.assert_array_equal(im[:,:256],master[:,i*768:i*768+256])
            else:self.assertNotIn('image',payload)
            return self.response(master[:,i*768:i*768+1024])
        with tempfile.TemporaryDirectory() as d,patch.dict(s.os.environ,{'ARK_API_KEY':'test-secret'}),patch.object(s,'request_image',side_effect=api):
            folder=Path(d)/'story'
            a=self.args(folder)
            s.create(a)
            self.assertEqual(len(calls),3)
            np.testing.assert_array_equal(s.pipeline.read_image(folder/'master.png'),master)
            self.assertTrue((folder/'job'/'plan.json').exists())
            report=json.loads((folder/'overlap_report.json').read_text())
            self.assertEqual([r['overlap'] for r in report],[256,256])
            state=(folder/'images_state.json').read_text(encoding='utf-8')
            self.assertNotIn('test-secret',state)
            self.assertIn('石桥',calls[1]['prompt'])
            s.create(a)
            self.assertEqual(len(calls),3)
            a.prompt='different'
            with self.assertRaisesRegex(ValueError,'参数不同'):s.create(a)
    def test_uncertain_not_retried_automatically(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(s.os.environ,{'ARK_API_KEY':'test-secret'}),patch.object(s,'request_image',side_effect=TimeoutError('mock timeout')) as api:
            a=self.args(Path(d)/'story')
            with self.assertRaises(TimeoutError):s.create(a)
            with self.assertRaisesRegex(ValueError,'可能已计费'):s.create(a)
            self.assertEqual(api.call_count,1)
    def test_bad_seam_stops_before_third_paid_call(self):
        rng=np.random.default_rng(8)
        calls=[]
        def api(payload,key):
            calls.append(payload)
            return self.response(rng.integers(0,256,(576,1024,3),dtype=np.uint8))
        with tempfile.TemporaryDirectory() as d,patch.dict(s.os.environ,{'ARK_API_KEY':'test-secret'}),patch.object(s,'request_image',side_effect=api):
            a=self.args(Path(d)/'story')
            with self.assertRaisesRegex(ValueError,'不可靠'):s.create(a)
            self.assertEqual(len(calls),2)
            self.assertTrue((Path(a.out)/'part_001.png').exists())
            self.assertFalse((Path(a.out)/'master.png').exists())
    def test_bad_result_rejected(self):
        with self.assertRaises(ValueError):s.image_bytes({'data':[]})
        with self.assertRaises(ValueError):s.image_bytes({'data':[{'url':'http://localhost/pic'}]})

if __name__=='__main__':unittest.main()

