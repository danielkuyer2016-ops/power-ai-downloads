import importlib.util
import json
import http.client
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen


APP_PATH = Path(__file__).with_name("Power AI.py")
SPEC = importlib.util.spec_from_file_location("power_app", APP_PATH)
power_app = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(power_app)


class PowerLogicTests(unittest.TestCase):
    def test_deep_level_preserves_selected_agent_in_first_round(self):
        models = {"Model A": lambda _prompt, _think: "", "Model B": lambda _prompt, _think: ""}
        first_round = {"Model A": "A", "Model B": "B"}
        review_round = {"Model A": "A reviewed", "Model B": "B reviewed"}
        with patch.object(power_app, "available", return_value=models), \
             patch.object(power_app, "run_all", side_effect=[first_round, review_round]) as run_all, \
             patch.object(power_app, "safe_call", return_value="final"):
            result = power_app.power("Find bugs", level=3, verbose=False, agent="coder")

        self.assertEqual(result, "final")
        initial_prompts = run_all.call_args_list[0].args[1]
        self.assertTrue(all("senior software engineer" in prompt for prompt in initial_prompts.values()))

    def test_invalid_level_falls_back_to_balanced(self):
        models = {"Model A": lambda _prompt, _think: "", "Model B": lambda _prompt, _think: ""}
        with patch.object(power_app, "available", return_value=models), \
             patch.object(power_app, "run_all", return_value={"Model A": "A", "Model B": "B"}) as run_all, \
             patch.object(power_app, "safe_call", return_value="final"):
            self.assertEqual(power_app.power("Question", level=True, verbose=False), "final")
        self.assertEqual(run_all.call_count, 1)


class PowerHTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), power_app.Handler)
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def get(self, path, token=True):
        headers = {}
        if token:
            headers["X-Power-Token"] = power_app.TOKEN
        return urlopen(Request(self.base_url + path, headers=headers))

    def post(self, path, payload, token=True):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["X-Power-Token"] = power_app.TOKEN
        request = Request(self.base_url + path, data=payload, headers=headers, method="POST")
        return urlopen(request)

    def test_manifest_and_icon_routes(self):
        manifest = json.loads(self.get("/manifest.webmanifest").read())
        self.assertEqual(manifest["name"], "Power")
        self.assertEqual(self.get("/power-icon-tech.png").headers.get_content_type(), "image/png")
        self.assertIn(b"offline", self.get("/sw.js").read())

    def test_status_requires_token(self):
        with self.assertRaises(HTTPError) as response:
            self.get("/status", token=False)
        self.assertEqual(response.exception.code, 404)

    def test_non_object_and_invalid_keys_payloads_are_rejected(self):
        with self.assertRaises(HTTPError) as response:
            self.post("/ask", b"[]")
        self.assertEqual(response.exception.code, 400)

        with self.assertRaises(HTTPError) as response:
            self.post("/keys", json.dumps({"keys": ["not", "an", "object"]}).encode())
        self.assertEqual(response.exception.code, 400)

    def test_oversized_payload_is_rejected(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port)
        connection.request("POST", "/ask", headers={
            "Content-Length": "1048577",
            "X-Power-Token": power_app.TOKEN,
        })
        response = connection.getresponse()
        self.assertEqual(response.status, 413)
        connection.close()


if __name__ == "__main__":
    unittest.main()
