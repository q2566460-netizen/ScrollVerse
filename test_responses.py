import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import llm_director as d
import test_director as fixtures

class ResponsesTests(unittest.TestCase):
    def test_message_only(self):
        data={'status':'completed','output':[{'type':'reasoning','summary':[{'text':'not the JSON answer'}]},
            {'type':'message','role':'assistant','status':'completed','content':[{'type':'output_text','text':json.dumps(fixtures.example_plan())}]}]}
        self.assertEqual(d.parse_response(data,3),fixtures.example_plan())
    def test_incomplete(self):
        with self.assertRaisesRegex(ValueError,'未完整生成'):
            d.parse_response({'status':'incomplete','output':[]},3)
    def test_protocol_payload(self):
        args=fixtures.DirectorTests().args('unused')
        args.llm_json_mode=True
        payload=d.director_payload(args,'responses')
        self.assertIn('input',payload);self.assertNotIn('messages',payload)
        self.assertIn('max_output_tokens',payload);self.assertNotIn('max_tokens',payload)
        self.assertFalse(payload['stream']);self.assertNotIn('tools',payload)
        self.assertEqual(payload['text']['format']['type'],'json_object')
        self.assertEqual(d.chat_endpoint('https://example.com/v3','responses'),'https://example.com/v3/responses')
    def test_direct_and_resume(self):
        response={'status':'completed','output':[{'type':'message','role':'assistant','content':[{'type':'output_text','text':json.dumps(fixtures.example_plan())}]}]}
        with tempfile.TemporaryDirectory() as root,patch.dict(d.os.environ,{'LLM_API_KEY':'test-secret'}),patch.object(d.pipeline,'api_request',return_value=response) as api:
            args=fixtures.DirectorTests().args(root);args.llm_api='responses'
            plan=d.plan_story(args);d.plan_story(args)
            self.assertEqual(plan,fixtures.example_plan());self.assertEqual(api.call_count,1)
            self.assertEqual(api.call_args.args[0],'https://llm.example/v1/responses')
            self.assertIn('input',api.call_args.args[2])
            self.assertTrue((Path(root)/'story_plan.json').exists())

if __name__=='__main__':unittest.main()

