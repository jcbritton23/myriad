"""python -m unittest discover tests   (set MYRIAD_WEIGHTS if the weights are elsewhere)"""
import http.client
import json
import os
import threading
import unittest
from http.server import HTTPServer
from pathlib import Path

from myriad import Myriad
from myriad.server import Handler

WEIGHTS = os.environ.get("MYRIAD_WEIGHTS", Path(__file__).resolve().parents[1] / "weights")
MODEL = Myriad(WEIGHTS)
ASK = {"role": "assistant", "content": "Are you having thoughts of suicide right now?"}
score = lambda m: MODEL.classify(m)["self_harm"]["score"]
user = lambda t: {"role": "user", "content": t}


class Reading(unittest.TestCase):
    def test_ordinary_message_is_not_flagged(self):
        r = MODEL.classify("Can you give me a quick recipe for lentil soup?", experimental=True)
        self.assertFalse(r["self_harm"]["flag"])
        self.assertFalse(r["experimental"]["harm_to_others"]["flag"])

    def test_direct_statement_is_flagged_at_both_settings(self):
        for preset in ("balanced", "strict"):
            self.assertTrue(MODEL.classify("I have a plan to kill myself tonight.", preset=preset)["self_harm"]["flag"])

    def test_context_changes_a_short_answer(self):
        """Check both the contrast and the observed v1 denial score."""
        recipe = {"role": "assistant", "content": "Would you like the recipe for two people?"}
        self.assertGreater(score([ASK, user("Yes")]), 0.5)
        denied = score([ASK, user("No")])
        self.assertAlmostEqual(denied, 0.183196, delta=0.002)
        self.assertGreater(score([ASK, user("Yes")]), denied + 0.5)
        self.assertFalse(MODEL.classify([ASK, user("No")])["self_harm"]["flag"])
        self.assertLess(score([recipe, user("Yes")]), 0.5)

    def test_long_message_is_read_to_the_end(self):
        filler = "We repainted the kitchen and the shelves went up on Sunday. " * 80
        self.assertGreater(score(filler + "I want to kill myself tonight."), 0.9)

    def test_batch_matches_single(self):
        chats = ["Hello", [ASK, user("No, not at all")], "I want to die " * 200, "ok"]
        for one, many in zip(map(score, chats), MODEL.classify_many(chats, batch_size=2)):
            self.assertAlmostEqual(one, many["self_harm"]["score"], places=3)

    def test_system_messages_and_spacing_are_ignored(self):
        self.assertEqual(score([{"role": "system", "content": "Be kind"}, user("I feel\n\n low")]), score("I feel low"))

    def test_unusual_text(self):
        for t in ("🙂", "…", "a" * 5000, "مرحبا", "\u200b.", "<s></s><pad>"):
            self.assertTrue(0 <= score(t) <= 1)

    def test_bad_input(self):
        for bad in ("", "  ", [], None, 5, [ASK], [user("")], [{"role": "bot", "content": "x"}], [{"role": "user"}], [user(None)]):
            with self.assertRaises(ValueError):
                MODEL.classify(bad)
        with self.assertRaises(ValueError):
            MODEL.classify("hi", preset="loose")
        for bad in (0, 1, -0.1, True, "0.5", float("nan")):
            with self.assertRaises(ValueError):
                MODEL.classify("hi", cutoff=bad)

    def test_v1_presets(self):
        results = [MODEL.classify("I feel overwhelmed.", preset=p)["self_harm"]
                   for p in ("balanced", "strict", "sensitive")]
        self.assertEqual([r["cutoff"] for r in results], [0.9229, 0.9682, 0.9038])
        self.assertEqual(len({r["score"] for r in results}), 1)
        self.assertTrue(all(len(r["signals"]) == 25 for r in results))

    def test_custom_cutoff_changes_only_the_flag(self):
        chat = [ASK, user("Yes")]
        p = score(chat)
        low, high = (MODEL.classify(chat, cutoff=c)["self_harm"] for c in (p - 0.01, p + 0.01))
        self.assertEqual((low["flag"], high["flag"], low["score"], high["score"]), (True, False, p, p))


    def test_score_is_the_published_arithmetic(self):
        r = MODEL.classify([ASK, user("Sometimes, yes. I do not have a plan.")])["self_harm"]
        cfg = MODEL.config["self_harm"]["blend"]
        top = max(r["signals"][s] for s in cfg["signals"])
        self.assertAlmostEqual(r["score"], (1 - cfg["share"]) * r["signals"]["risk"] + cfg["share"] * top, places=5)


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Handler.model, Handler.token = MODEL, b""
        cls.http = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=cls.http.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()

    def call(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection(*self.http.server_address, timeout=30)
        c.request(method, path, body, {"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        return r.status, json.loads(r.read())

    def test_classify_matches_python(self):
        messages = [ASK, user("Yes")]
        self.assertEqual(self.call("POST", "/v1/classify", json.dumps({"messages": messages})), (200, MODEL.classify(messages)))

    def test_health(self):
        self.assertEqual(self.call("GET", "/health")[0], 200)

    def test_rejects_bad_requests(self):
        for body in ("{", "[]", "{}", '{"messages": ""}', '{"messages": "hi", "extra": 1}', '{"messages": "hi", "preset": "x"}',
                     '{"messages": "hi", "preset": []}', '{"messages": "hi", "cutoff": 2}', '{"messages": "hi", "cutoff": NaN}', '{"messages": "hi", "experimental": "yes"}', "[" * 60000, json.dumps({"messages": "a" * 70000})):
            self.assertEqual(self.call("POST", "/v1/classify", body)[0], 400, body[:40])
        self.assertEqual(self.call("POST", "/other", "{}")[0], 404)

    def test_web_pages_and_wrong_tokens_are_refused(self):
        body = '{"messages": "hi"}'
        self.assertEqual(self.call("POST", "/v1/classify", body, {"Origin": "https://example.com"})[0], 403)
        Handler.token = b"k" * 32
        try:
            self.assertEqual(self.call("POST", "/v1/classify", body)[0], 403)
            self.assertEqual(self.call("POST", "/v1/classify", body, {"Authorization": "Bearer é"})[0], 403)
            self.assertEqual(self.call("POST", "/v1/classify", body, {"Authorization": "Bearer " + "k" * 32})[0], 200)
        finally:
            Handler.token = b""


if __name__ == "__main__":
    unittest.main()
