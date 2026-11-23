import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import scrollverse_cli as s

class CoreTests(unittest.TestCase):
    def test_timeline(self):
        for width in [3000, 5193, 10000]:
            for duration in [8,16,30]:
                p=s.geometry(width,1280,duration,[(600,900)])
                self.assertEqual(p['cuts'][0],0)
                self.assertEqual(p['cuts'][-1],width)
                for cut in p['cuts'][1:-1]:
                    self.assertFalse(344<=cut<=1156)
                for tile in p['slices']:
                    self.assertLessEqual((tile['x1']-tile['x0'])/1280,16/9)
                    for i in range(1001):
                        t=i/1000*duration
                        reveal,cam=s.camera(p,t)
                        if tile['x1']>cam and tile['x0']<reveal:
                            self.assertGreaterEqual(t+.001,tile['enter'])
                            self.assertLessEqual(t-.001,tile['leave'])
                            self.assertLess(t-tile['enter'],tile['duration'])
    def test_protection_failure(self):
        with self.assertRaises(ValueError):
            s.geometry(5000,1280,16,[(0,5000)])
    def test_api_schema(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            (folder/'slice_000.jpg').write_bytes(b'image')
            s.save_json(folder/'plan.json',{'slices':[{'index':0,'image':'slice_000.jpg','video':'video_000.mp4','duration':5}]})
            class Args:
                job=d
                model='test-model'
                max_duration=15
                prompt='test'
            with patch.dict(s.os.environ,{'ARK_API_KEY':'test-secret'}),patch.object(s,'api_request',side_effect=[{'id':'task-1'},{'status':'failed','error':'test failure'}]) as api:
                with self.assertRaises(RuntimeError):s.generate(Args())
                payload=api.call_args_list[0].args[2]
                self.assertEqual(payload['content'][1]['role'],'first_frame')
                self.assertEqual(payload['ratio'],'16:9')
                state=(folder/'tasks.json').read_text()
                self.assertIn('task-1',state)
                self.assertNotIn('test-secret',state)

if __name__=='__main__':unittest.main()
