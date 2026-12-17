import argparse, http.client, json, threading, unittest
from http.server import ThreadingHTTPServer
try:
    import torch
except ImportError:
    raise unittest.SkipTest("requires torch")
from llmforge.server import APIHandler, _format_top_logprobs

class FakeTok:
    def convert_ids_to_tokens(self, ids):
        return [f"t{i}" for i in ids]

class TestServerEdges(unittest.TestCase):
    def test_top_logprobs_are_most_likely(self):
        out = _format_top_logprobs(torch.tensor([-5.0, -0.1, -2.0]), 2, FakeTok())
        self.assertEqual([o["id"] for o in out], [1, 2])

    def _post(self, body, headers=None):
        class FakeGenerator:
            cli_args = argparse.Namespace(allowed_origins="*", num_draft_tokens=0, max_tokens=16, temp=0.7, top_p=1.0, top_k=0, min_p=0.0)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), lambda *a, **k: APIHandler(FakeGenerator(), *a, **k))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
            conn.request("POST", "/v1/chat/completions", body=body, headers=headers or {"Content-Type": "application/json"})
            resp = conn.getresponse(); data = resp.read(); conn.close()
            return resp.status, data
        finally:
            httpd.shutdown()

    def test_non_object_body_is_400(self):
        status, _ = self._post(b"[1,2,3]")
        self.assertEqual(status, 400)

    def test_invalid_utf8_is_400(self):
        status, _ = self._post(b"\xff\xfe{}")
        self.assertEqual(status, 400)

    def test_bad_parameter_is_400_not_crash(self):
        status, data = self._post(json.dumps({"messages": [], "temperature": -1}).encode())
        self.assertEqual(status, 400)
        self.assertIn(b"temperature", data)

    def test_negative_content_length_rejected(self):
        status, _ = self._post(b"{}", headers={"Content-Length": "-5"})
        self.assertEqual(status, 413)

if __name__ == "__main__":
    unittest.main()
