import io
import json
import unittest
import urllib.error
from unittest.mock import patch
import scrollverse_cli as s

class ApiErrorTests(unittest.TestCase):
    def test_service_detail_and_key_redaction(self):
        body=json.dumps({'error':{'code':'InvalidEndpointOrModel.NotFound','message':'model unavailable; secret-key'}}).encode()
        error=urllib.error.HTTPError('https://example.test',404,'Not Found',{},io.BytesIO(body))
        with patch.object(s.urllib.request,'urlopen',side_effect=error):
            with self.assertRaises(s.APIRequestError) as result:
                s.api_request('https://example.test','secret-key',{})
        self.assertEqual(result.exception.status,404)
        self.assertIn('InvalidEndpointOrModel.NotFound',str(result.exception))
        self.assertNotIn('secret-key',str(result.exception))
    def test_non_json_failure(self):
        error=urllib.error.HTTPError('https://example.test',502,'Bad Gateway',{},io.BytesIO(b'proxy unavailable'))
        with patch.object(s.urllib.request,'urlopen',side_effect=error):
            with self.assertRaisesRegex(s.APIRequestError,'proxy unavailable'):
                s.api_request('https://example.test','secret')
    def test_success_unchanged(self):
        with patch.object(s.urllib.request,'urlopen',return_value=io.BytesIO(b'{"ok":true}')):
            self.assertEqual(s.api_request('https://example.test','secret'),{'ok':True})

if __name__=='__main__':unittest.main()
