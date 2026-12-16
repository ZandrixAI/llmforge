"""The API server must start: ModelProvider/run used to crash on
group.size()/group.rank() where group was hardcoded None (the mlx
distributed group does not exist in the PyTorch port).
"""
import argparse
import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

try:
    import torch  # noqa: F401
except ImportError:
    raise unittest.SkipTest("requires torch")

from llmforge import server
from llmforge.server import APIHandler, ModelProvider


def _args(**over):
    base = dict(model=None, pipeline=False, prompt_cache_size=10)
    base.update(over)
    return argparse.Namespace(**base)


class TestServerStart(unittest.TestCase):
    def test_model_provider_constructs(self):
        provider = ModelProvider(_args())
        self.assertFalse(provider.is_distributed)
        self.assertIsNone(provider.pipeline_group)
        self.assertIsNone(provider.tensor_group)

    def test_pipeline_flag_errors_clearly(self):
        with self.assertRaisesRegex(ValueError, "--pipeline"):
            ModelProvider(_args(pipeline=True))

    def test_run_serves_http(self):
        provider = ModelProvider(_args())
        with mock.patch.object(server, "_run_http_server") as serve:
            server.run("127.0.0.1", 0, provider)
        serve.assert_called_once()
        self.assertEqual(serve.call_args[0][:2], ("127.0.0.1", 0))

    def test_health_and_version_endpoints(self):
        class FakeGenerator:
            cli_args = argparse.Namespace(allowed_origins="*")

        generator = FakeGenerator()
        httpd = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            lambda *a, **k: APIHandler(generator, *a, **k),
        )
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            port = httpd.server_address[1]
            for path in ("/health", "/version"):
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}{path}", timeout=5
                ) as resp:
                    self.assertEqual(resp.status, 200)
                    json.loads(resp.read())
        finally:
            httpd.shutdown()


if __name__ == "__main__":
    unittest.main()
