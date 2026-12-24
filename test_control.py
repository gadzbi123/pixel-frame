import http.client
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from PIL import Image

import control
from control import Ask

SCENES = ("woodland", "meadow", "pond", "winter", "christmas", "harbour", "waterfall", "seaside", "reef", "red-kite")


class UnderstandingTests(unittest.TestCase):
    def check(self, text, *asks, whole=True):
        self.assertEqual(control.understand(text, SCENES), ([Ask(*ask) for ask in asks], whole), text)

    def test_english_and_polish(self):
        self.check("Show the harbour!", ("show", "harbour"))
        self.check("Pokaż wodospad", ("show", "waterfall"))
        self.check("show me the red kite", ("show", "red-kite"))
        self.check("make it snow", ("weather", "snow"))
        self.check("niech pada śnieg", ("weather", "snow"))
        self.check("Następny obraz, proszę.", ("next",))
        self.check("stay on this one", ("stay",))
        self.check("back to normal", ("normal",))
        self.check("no rain", ("weather", "clear"))
        self.check("don't change", ("stay",))

    def test_several_things_at_once(self):
        self.check("the harbour at night in the rain", ("show", "harbour"), ("time", "night"), ("weather", "rain"))
        self.check("jezioro we mgle", ("show", "pond"), ("weather", "fog"))

    def test_painting_takes_the_rest_of_the_sentence(self):
        self.check("Please paint a snowy fjord at night.", ("paint", "a snowy fjord at night"))
        self.check("namaluj mi zamek nad jeziorem", ("paint", "zamek nad jeziorem"))

    def test_what_it_does_not_know_it_says(self):
        self.check("something calm with water", whole=False)
        self.check("don't show the harbour", ("show", "harbour"), whole=False)
        self.check("rain or snow", ("weather", "rain"), ("weather", "snow"), whole=False)
        self.check("", whole=False)

    def test_every_other_name_belongs_to_one_meaning(self):
        phrases = [phrase for text in control.PHRASES.values() for phrase in text.split("|")]
        phrases += [phrase for text in control.SCENE_WORDS.values() for phrase in text.split("|")]
        self.assertEqual([phrase for phrase in phrases if phrases.count(phrase) > 1], [])
        self.assertEqual([phrase for phrase in phrases if control.plain(phrase) != phrase], [])


class WithControl(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for name in SCENES:
            Image.new("RGB", (64, 36), "teal").save(self.folder/f"{name}.png")
        self.scenes = {name: self.folder/f"{name}.png" for name in SCENES}
        self.control = control.Control(lambda: self.scenes, self.folder)


class ControlTests(WithControl):
    def test_a_plain_request_does_not_need_claude(self):
        with patch.object(control, "ask_claude", side_effect=AssertionError):
            self.assertEqual(self.control.say("harbour, please"), "Harbour coming up.")
        self.assertEqual(self.control.waiting(), [Ask("show", "harbour")])
        self.assertEqual(self.control.waiting(), [])

    def test_a_free_sentence_goes_to_claude(self):
        with patch.object(control, "ask_claude", return_value=([Ask("show", "pond")], "A quiet pond.")):
            self.assertEqual(self.control.say("something calm with water"), "A quiet pond.")
        self.assertEqual(self.control.waiting(), [Ask("show", "pond")])

    def test_without_claude_a_half_understood_no_does_nothing(self):
        with patch.object(control, "ask_claude", return_value=None):
            self.assertIn("did not get that", self.control.say("do not show the harbour"))
            self.assertEqual(self.control.waiting(), [])
            self.control.say("the lovely harbour")
            self.assertEqual(self.control.waiting(), [Ask("show", "harbour")])

    def test_only_what_the_frame_can_do_gets_through(self):
        for ask in (Ask("show", "atlantis"), Ask("weather", "frogs"), Ask("time", ""), Ask("run", "ls"), Ask("next", "x"),
                    Ask("paint", " ")):
            self.assertEqual(self.control.do(ask), "The frame cannot do that.")
        self.assertEqual(self.control.waiting(), [])

    def test_claude_gets_no_tools_and_its_answer_is_checked(self):
        answer = {"structured_output": {"reply": "Here.", "asks": [{"kind": "show", "value": "pond"},
                                                                   {"kind": "show", "value": "/etc/passwd"}]}}
        with patch.object(control, "command", return_value="claude"), patch("subprocess.run") as run:
            run.return_value.stdout = json.dumps(answer)
            self.assertEqual(control.ask_claude("calm", SCENES, "{}"), ([Ask("show", "pond")], "Here."))
            words = run.call_args.args[0]
            self.assertEqual(words[words.index("--tools") + 1], "")
            run.return_value.stdout = "nonsense"
            self.assertIsNone(control.ask_claude("calm", SCENES, "{}"))

    def test_a_painted_picture_lands_in_the_folder(self):
        def codex(words, **_):
            nonlocal limit
            if limit:
                return CompletedProcess(words, 1, "", "WARN x\nERROR: You’ve hit your usage limit. Upgrade to Plus to "
                                        "continue (https://x), or try again at Jan 5th.\n")
            Image.new("RGB", (1672, 941), "navy").save(Path(words[words.index("-C") + 1])/"picture.png")
            return CompletedProcess(words, 0, "", "")
        limit = False
        with patch.object(control, "command", return_value="codex"), patch("subprocess.run", side_effect=codex), \
                patch.object(control, "CACHE", self.folder/"cache"):
            self.control.say("paint a foggy fjord with a red cabin")
            for _ in range(200):
                if not self.control.painting:
                    break
                time.sleep(.02)
        self.assertEqual(self.control.trouble, "")
        with Image.open(self.folder/"foggy-fjord-red.png") as image:
            self.assertEqual(image.size, (1672, 941))
        self.assertEqual((self.folder/"foggy-fjord-red.prompt.txt").read_text(), "a foggy fjord with a red cabin\n")
        limit = True
        with patch.object(control, "command", return_value="codex"), patch("subprocess.run", side_effect=codex), \
                self.assertRaisesRegex(RuntimeError, "usage limit. You can try again at Jan 5th.$"):
            control.paint("a castle", self.folder, ())

    def test_one_painting_at_a_time_and_a_failure_is_told(self):
        go = threading.Event()

        def slow(*_):
            go.wait(5)
            raise RuntimeError("no picture came back")
        with patch.object(control, "paint", side_effect=slow):
            self.control.say("paint a castle")
            self.assertIn("Still painting", self.control.say("paint a bridge"))
            go.set()
            for _ in range(200):
                if not self.control.painting:
                    break
                time.sleep(.02)
        self.assertIn("castle", self.control.trouble)

    def test_names_for_paintings_are_safe_and_new(self):
        self.assertEqual(control.file_name("../../etc/Łódź at the Harbour!", ()), "etc-lodz-harbour")
        self.assertEqual(control.file_name("harbour", SCENES), "harbour-2")
        self.assertEqual(control.file_name("???", ()), "picture")
        self.assertEqual(control.file_name("lava glow", ()), "lava-glow-2")


class PageTests(WithControl):
    def setUp(self):
        super().setUp()
        cache = patch.object(control, "CACHE", self.folder/"cache")
        cache.start()
        self.addCleanup(cache.stop)
        self.server = control.serve(self.control, 0, Image.open, lambda: Image.new("RGB", (96, 54)))
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def ask(self, method, path, body=None, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        self.addCleanup(connection.close)
        connection.request(method, path, None if body is None else json.dumps(body),
                           {name.replace("_", "-"): value for name, value in headers.items()})
        answer = connection.getresponse()
        return answer.status, answer.read()

    def test_the_page_its_state_and_its_pictures(self):
        self.assertIn(b"Pixel Frame", self.ask("GET", "/")[1])
        self.assertEqual(json.loads(self.ask("GET", "/state")[1])["scenes"], list(SCENES))
        for path in ("/screen.jpg", "/thumb/harbour", "/thumb/red-kite"):
            status, body = self.ask("GET", path)
            self.assertEqual((status, body[:2]), (200, b"\xff\xd8"), path)
        for path in ("/thumb/..%2F..%2Fsecret", "/thumb/nothing", "/pixel_frame.py"):
            self.assertEqual(self.ask("GET", path)[0], 404, path)

    def test_asking_from_the_page(self):
        status, body = self.ask("POST", "/say", {"text": "harbour at night"}, Content_Type="application/json")
        self.assertEqual((status, json.loads(body)["reply"]), (200, "Harbour coming up. Night falls."))
        self.ask("POST", "/do", {"kind": "next"}, Content_Type="application/json")
        self.assertEqual(self.control.waiting(), [Ask("show", "harbour"), Ask("time", "night"), Ask("next")])

    def test_other_websites_cannot_use_it(self):
        ask = {"kind": "next"}
        for headers in ({"Content_Type": "text/plain"}, {"Content_Type": "application/json", "Origin": "https://evil.example"},
                        {"Content_Type": "application/json", "Host": "evil.example"}):
            self.assertEqual(self.ask("POST", "/do", ask, **headers)[0], 403, headers)
        self.assertEqual(self.ask("GET", "/state", Host="evil.example")[0], 403)
        same = {"Host": "frame.tail.ts.net:8443", "Origin": "https://frame.tail.ts.net:8443"}
        self.assertEqual(self.ask("POST", "/do", ask, Content_Type="application/json", **same)[0], 200)

    def test_nonsense_is_refused(self):
        for body in ([], {"text": 5, "x": 1}["x"], {"value": "x"}, {"text": "x"*5000}):
            self.assertEqual(self.ask("POST", "/do", body, Content_Type="application/json")[0], 400)


if __name__ == "__main__":
    unittest.main()
