"""Offline tests for the admin API: a real Store and Brain behind a canned model."""

from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import io
import json
import re
import socket
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp.test_utils import TestClient, TestServer

from fakes.pdf import tiny_pdf

from xiaobrain.admin import (
    MAX_ASK_CHARS,
    MAX_BODY_BYTES,
    MAX_NOTE_CHARS,
    MAX_SAY_CHARS,
    MAX_UPLOAD_BYTES,
    PAGE_POLICY,
    RUNNING,
    SERVER_OPTIONS,
    bound_port,
    create_app,
    start_admin,
    stop_admin,
)
from xiaobrain.admin_page import PAGE
from xiaobrain.brain import Brain, MemoryEdit, MemoryUpdate
from xiaobrain.config import Settings
from xiaobrain.llm.base import LLM, ChatMessage, LLMError, SystemBlock
from xiaobrain.speaker.base import Speaker, Utterance
from xiaobrain.store import Store, now_ms
from xiaobrain.text import estimate_tokens, for_speech

TOKEN = "s3cret-admin-token"
BOUNDARY = "----xiaobrainTestBoundary"


class FakeLLM(LLM):
    """Says one canned thing and keeps what it was shown."""

    provider = "fake"
    model = "fake-model"

    def __init__(self) -> None:
        self.last_usage: dict[str, Any] = {}
        self.reply = "今天是星期五。祝你周末愉快！"
        self.fail: LLMError | None = None
        #: Seconds a distillation takes, so that two of them can overlap.
        self.delay = 0.0
        #: Seconds before the first words of a reply.
        self.thinking = 0.0
        self.systems: list[list[SystemBlock]] = []
        self.messages: list[list[ChatMessage]] = []
        self.prompts: list[str] = []
        self.update = MemoryUpdate(summary="", add=[], update=[], remove=[])

    async def stream(self, system, messages):
        self.systems.append(system)
        self.messages.append(messages)
        if self.fail:
            raise self.fail
        await asyncio.sleep(self.thinking)
        for start in range(0, len(self.reply), 5):
            yield self.reply[start : start + 5]

    async def extract(self, system, prompt, schema):
        self.prompts.append(prompt)
        await asyncio.sleep(self.delay)
        if self.fail:
            raise self.fail
        return self.update

    async def close(self) -> None:
        pass


class FakeSpeaker(Speaker):
    """Records what it was told to say."""

    def __init__(self) -> None:
        self.said: list[str] = []
        self.fail: Exception | None = None

    async def start(self) -> None:
        pass

    async def listen(self) -> Utterance:
        raise EOFError

    async def say(self, text: str) -> bool:
        if self.fail:
            raise self.fail
        if not for_speech(text):
            return False  # as the real speaker: nothing in it for a voice
        self.said.append(text)
        return True

    async def interrupt(self) -> None:
        pass

    async def wake(self) -> None:
        pass

    async def close(self) -> None:
        pass

    def describe(self) -> dict[str, Any]:
        return {"speaker": "客厅的小爱", "hardware": "LX06", "last_error": ""}


def browser_form(*parts: tuple[str, str | None, bytes]) -> dict[str, Any]:
    """A multipart upload the way a browser writes it: names as raw UTF-8.

    Each part is ``(field, filename or None, content)``. Returns the request
    options for ``AdminCase.call``.
    """
    body = b""
    for field, filename, content in parts:
        disposition = f'form-data; name="{field}"'
        if filename is not None:
            disposition += f'; filename="{filename}"'
        body += f"--{BOUNDARY}\r\nContent-Disposition: {disposition}\r\n".encode()
        if filename is not None:
            body += b"Content-Type: application/octet-stream\r\n"
        body += b"\r\n" + content + b"\r\n"
    body += f"--{BOUNDARY}--\r\n".encode()
    content_type = f"multipart/form-data; boundary={BOUNDARY}"
    return {"data": body, "headers": {"Content-Type": content_type}}


class AdminCase(unittest.IsolatedAsyncioTestCase):
    """The admin app, served on an ephemeral local port over a temp directory."""

    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.settings = Settings(data_dir=tmp.name, timezone="UTC", admin_token=TOKEN)
        self.store = Store(self.settings.db_path)
        self.addCleanup(self.store.close)
        self.llm = FakeLLM()
        self.brain = Brain(self.settings, self.store, self.llm)
        self.speaker = FakeSpeaker()
        self.engine: dict[str, Any] = {"state": "listening", "last_error": ""}
        self.client = await self.serve(self.speaker, lambda: self.engine)

    async def serve(self, speaker: Speaker | None = None, status=None) -> TestClient:
        app = create_app(self.settings, self.store, self.brain, speaker, status)
        server = TestServer(app)  # 127.0.0.1, port 0
        # Connections are treated as by the real server (`start_admin`).
        await server.start_server(**SERVER_OPTIONS)
        client = TestClient(server)
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return client

    async def call(
        self,
        method: str,
        path: str,
        *,
        token: str | None = TOKEN,
        client: TestClient | None = None,
        **options: Any,
    ) -> tuple[int, Any]:
        """One request; returns the status and the decoded JSON body."""
        headers = dict(options.pop("headers", {}))
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        request = (client or self.client).request(
            method, path, headers=headers, **options
        )
        async with request as response:
            return response.status, await response.json()

    async def raw(self, request: bytes) -> tuple[int, bytes]:
        """Send bytes that a client library would tidy up or refuse to send."""
        reader, writer = await asyncio.open_connection(
            self.client.host, self.client.port
        )
        try:
            writer.write(request)
            await writer.drain()
            reply = await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()
        return int(reply.split(b" ", 2)[1]), reply

    def api_routes(self) -> list[tuple[str, str]]:
        return [
            (route.method, route.resource.canonical)
            for route in self.client.app.router.routes()
            if route.resource.canonical.startswith("/api/")
        ]


class OpenRoutesTests(AdminCase):
    async def test_healthz_needs_no_token(self):
        async with self.client.get("/healthz") as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(await response.json(), {"ok": True})
        async with self.client.head("/healthz") as response:
            self.assertEqual(response.status, 200)

    async def test_page_is_served_without_a_token(self):
        async with self.client.get("/") as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.content_type, "text/html")
            self.assertEqual(response.charset, "utf-8")
            self.assertEqual(await response.text(), PAGE)
            self.assertEqual(response.headers["Content-Security-Policy"], PAGE_POLICY)
            self.assertEqual(response.headers["Cache-Control"], "no-store")

    async def test_page_calls_only_routes_that_exist(self):
        calls = re.findall(r'api\("([A-Z]+)", [`"](api/[^`"?]*)', PAGE)
        self.assertGreaterEqual(len(calls), 12)
        routes = self.api_routes()
        for method, path in calls:
            canonical = "/" + re.sub(r"\$\{[^}]*\}", "{id}", path)
            self.assertIn((method, canonical), routes)

    async def test_unknown_path_and_wrong_method_are_json_errors(self):
        async with self.client.get("/nothing-here") as response:
            self.assertEqual(response.status, 404)
            self.assertEqual(await response.json(), {"error": "Not Found"})
        async with self.client.post("/healthz") as response:
            self.assertEqual(response.status, 405)
            self.assertEqual(await response.json(), {"error": "Method Not Allowed"})
            self.assertIn("GET", response.headers["Allow"])
        self.assertEqual(
            await self.call("PATCH", "/api/status"),
            (405, {"error": "Method Not Allowed"}),
        )
        self.assertEqual(
            await self.call("GET", "/api/nothing-here"), (404, {"error": "Not Found"})
        )


class PageTests(unittest.TestCase):
    """What can be said about the page without opening it in a browser."""

    def test_page_is_one_self_contained_document(self):
        self.assertTrue(PAGE.startswith("<!doctype html>"))
        self.assertIn('<meta name="viewport"', PAGE)
        self.assertNotRegex(PAGE, r"https?:|//\w|\bsrc=|<link\b|@import|url\(")
        self.assertLess(len(PAGE.splitlines()), 400)

    def test_page_has_every_section(self):
        for words in (
            "Admin token",
            "<h2>Ask</h2>",
            "<h2>Documents</h2>",
            'type="file"',
            "<h2>Memory</h2>",
            "Distill now",
            "<h2>Conversation</h2>",
            "Refresh",
        ):
            self.assertIn(words, PAGE)

    def test_page_never_builds_html_from_data(self):
        for unsafe in (
            "innerHTML",
            "outerHTML",
            "insertAdjacentHTML",
            "document.write",
        ):
            self.assertNotIn(unsafe, PAGE)
        self.assertIn("textContent", PAGE)

    def test_policy_allows_the_inline_blocks_and_nothing_else(self):
        for tag in ("script", "style"):
            (inline,) = re.findall(rf"<{tag}>(.*?)</{tag}>", PAGE, re.DOTALL)
            digest = base64.b64encode(hashlib.sha256(inline.encode()).digest())
            self.assertIn(f"{tag}-src 'sha256-{digest.decode()}';", PAGE_POLICY)
        self.assertIn("default-src 'none'", PAGE_POLICY)
        self.assertIn("connect-src 'self'", PAGE_POLICY)
        self.assertNotIn("unsafe", PAGE_POLICY)
        # A hash covers neither of these, so the page must not rely on them.
        self.assertNotRegex(PAGE, r"\son\w+\s*=|\sstyle\s*=|javascript:")


class AuthTests(AdminCase):
    async def test_missing_or_wrong_token_is_401(self):
        for value in (
            None,
            "",
            "Bearer",
            "Bearer ",
            "Bearer wrong",
            f"Bearer {TOKEN}x",
            f"Bearer {TOKEN[:-1]}",
            f"Bearer {TOKEN.upper()}",
            f"Basic {TOKEN}",
            TOKEN,
        ):
            with self.subTest(authorization=value):
                headers = {} if value is None else {"Authorization": value}
                status, data = await self.call(
                    "GET", "/api/status", token=None, headers=headers
                )
                self.assertEqual(status, 401)
                self.assertEqual(list(data), ["error"])
        async with self.client.get("/api/status") as response:
            self.assertEqual(response.headers["WWW-Authenticate"], "Bearer")

    async def test_right_token_is_accepted(self):
        for value in (f"Bearer {TOKEN}", f"bearer {TOKEN}", f"BEARER   {TOKEN}"):
            with self.subTest(authorization=value):
                status, data = await self.call(
                    "GET", "/api/status", token=None, headers={"Authorization": value}
                )
                self.assertEqual(status, 200)
                self.assertIn("stats", data)

    async def test_every_api_route_needs_the_token(self):
        routes = self.api_routes()
        self.assertGreaterEqual(len(routes), 14)
        for method, path in routes + [("GET", "/api/nothing"), ("POST", "/api/")]:
            with self.subTest(method=method, path=path):
                status, data = await self.call(
                    method, path.replace("{id}", "1"), token=None, json={"text": "x"}
                )
                self.assertEqual(status, 401)
                self.assertEqual(list(data), ["error"])
        self.assertEqual((self.llm.systems, self.speaker.said), ([], []))
        self.assertEqual(sum(self.store.stats().values()), 0)

    async def test_no_request_target_slips_past_the_token_check(self):
        for target in (
            "/api%2Fstatus",
            "/%61pi/status",
            "//api/status",
            "/api//status",
            "/api/../api/status",
            "/healthz/../api/status",
            "/./api/status",
            "/API/status",
            "/api/status/",
            "/api/status?x=/healthz",
            "/api/status#/healthz",
            "http://x/api/status",
        ):
            with self.subTest(target=target):
                status, reply = await self.raw(
                    f"GET {target} HTTP/1.1\r\nHost: x\r\n"
                    "Connection: close\r\n\r\n".encode()
                )
                self.assertIn(status, (400, 401, 404))
                self.assertNotIn(b"stats", reply)
        # The same kind of request does get through with the token.
        status, reply = await self.raw(
            "GET /%61pi/status HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
            f"Authorization: Bearer {TOKEN}\r\n\r\n".encode()
        )
        self.assertEqual(status, 200)
        self.assertIn(b"stats", reply)

    async def test_odd_bytes_in_the_header_are_just_a_wrong_token(self):
        status, _ = await self.raw(
            b"GET /api/status HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
            b"Authorization: Bearer \xff\xfe\xed\xa0\x80\r\n\r\n"
        )
        self.assertEqual(status, 401)

    async def test_token_may_be_any_text(self):
        # Not ASCII, and with the stray whitespace a secrets file can add.
        self.settings.admin_token = "  芝麻开门 ключ\n"
        status, _ = await self.call("GET", "/api/status", token="芝麻开门 ключ")
        self.assertEqual(status, 200)
        status, _ = await self.call("GET", "/api/status", token="芝麻开门")
        self.assertEqual(status, 401)
        status, _ = await self.call("GET", "/api/status", token=TOKEN)
        self.assertEqual(status, 401)

    async def test_api_is_refused_while_no_token_is_configured(self):
        for configured in ("", "   "):
            self.settings.admin_token = configured
            for method, path in self.api_routes() + [("GET", "/api/nothing")]:
                for token in (None, "", "anything", TOKEN):
                    with self.subTest(method=method, path=path, token=token):
                        status, data = await self.call(
                            method, path.replace("{id}", "1"), token=token
                        )
                        self.assertEqual(status, 403)
                        self.assertIn("admin_token is not configured", data["error"])
        async with self.client.get("/healthz") as response:
            self.assertEqual(response.status, 200)
        async with self.client.get("/") as response:
            self.assertEqual(response.status, 200)

    async def test_a_word_or_a_short_token_does_not_open_the_api(self):
        # `off` was meant as a switch, and five characters are guessed in a
        # moment: with either the API stays off, also for the caller who
        # sends exactly that text.
        reasons = {
            "off": "reads as a switch",
            "FALSE": "reads as a switch",
            "0": "reads as a switch",
            "yes": "reads as a switch",
            "abc12": "shorter than 8 characters",
            "1234567": "shorter than 8 characters",
        }
        for configured, reason in reasons.items():
            self.settings.admin_token = configured
            for method, path in [("GET", "/api/status"), ("POST", "/api/ask")]:
                for token in (None, configured, configured.lower(), TOKEN):
                    with self.subTest(configured=configured, path=path, token=token):
                        status, data = await self.call(method, path, token=token)
                        self.assertEqual(status, 403)
                        self.assertIn("The admin API is switched off", data["error"])
                        self.assertIn(reason, data["error"])
                        # The reason is public; what was configured is not.
                        self.assertNotIn(repr(configured), data["error"])
        async with self.client.get("/healthz") as response:
            self.assertEqual(response.status, 200)

    async def test_api_is_refused_when_the_token_is_not_text(self):
        # What a YAML file makes of an unquoted `admin_token: 1234` or `off`.
        for configured in (1234, False, True, 0, None, ["a"]):
            self.settings.admin_token = configured  # type: ignore[assignment]
            for token in (None, "1234", "False", "True", "0", "None", str(configured)):
                with self.subTest(configured=configured, token=token):
                    status, data = await self.call("GET", "/api/status", token=token)
                    self.assertEqual(status, 403)
                    self.assertIn("in quotes", data["error"])


class DocumentTests(AdminCase):
    RULES = "# 家规\n\n周五晚上吃饺子。Bedtime is 21:30 on school nights."

    async def test_upload_as_json_then_list_fetch_and_delete(self):
        status, doc = await self.call(
            "POST", "/api/documents", json={"name": "家规.md", "text": self.RULES}
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            {key: value for key, value in doc.items() if key != "added_ms"},
            {
                "id": 1,
                "name": "家规.md",
                "est_tokens": estimate_tokens(self.RULES),
                "chars": len(self.RULES),
            },
        )
        self.assertAlmostEqual(doc["added_ms"], now_ms(), delta=5000)

        status, listing = await self.call("GET", "/api/documents")
        self.assertEqual(status, 200)
        self.assertEqual(
            listing,
            {
                "documents": [doc],  # no text in the list
                "total_tokens": doc["est_tokens"],
                "token_budget": self.settings.document_token_budget,
            },
        )
        status, full = await self.call("GET", "/api/documents/1")
        self.assertEqual((status, full), (200, {**doc, "text": self.RULES}))

        self.assertEqual(
            await self.call("DELETE", "/api/documents/1"), (200, {"ok": True})
        )
        status, listing = await self.call("GET", "/api/documents")
        self.assertEqual((listing["documents"], listing["total_tokens"]), ([], 0))

    async def test_upload_as_multipart_file(self):
        # A browser's upload: Chinese file name, and the mark Notepad prepends.
        content = b"\xef\xbb\xbf" + "周五晚上吃饺子。\n".encode()
        status, doc = await self.call(
            "POST", "/api/documents", **browser_form(("file", "菜单.txt", content))
        )
        self.assertEqual((status, doc["name"]), (200, "菜单.txt"))
        status, full = await self.call("GET", f"/api/documents/{doc['id']}")
        self.assertEqual(full["text"], "周五晚上吃饺子。")

        # An explicit name wins over the file name.
        form = browser_form(("name", None, "晚餐".encode()), ("file", "b.txt", b"soup"))
        status, doc = await self.call("POST", "/api/documents", **form)
        self.assertEqual((status, doc["name"], doc["chars"]), (200, "晚餐", 4))

        # What a script sends with aiohttp or curl -F file=@notes.md.
        form = aiohttp.FormData()
        form.add_field("file", b"plain notes", filename="notes.md")
        status, doc = await self.call("POST", "/api/documents", data=form)
        self.assertEqual((status, doc["name"]), (200, "notes.md"))
        self.assertEqual(self.store.stats()["documents"], 3)

    async def test_same_name_replaces_the_document(self):
        for text in ("first version", "second version"):
            status, doc = await self.call(
                "POST", "/api/documents", json={"name": "notes", "text": text}
            )
            self.assertEqual(status, 200)
        status, listing = await self.call("GET", "/api/documents")
        self.assertEqual(len(listing["documents"]), 1)
        status, full = await self.call("GET", f"/api/documents/{doc['id']}")
        self.assertEqual(full["text"], "second version")

    async def test_over_the_token_budget_is_413(self):
        self.settings.document_token_budget = 50
        status, data = await self.call(
            "POST", "/api/documents", json={"name": "big", "text": "word " * 100}
        )
        self.assertEqual(status, 413)
        self.assertIn("exceeds the budget of 50", data["error"])
        # The budget is for all documents together.
        for name, expected in (("one", 200), ("two", 413)):
            form = browser_form(("file", name, b"word " * 30))
            status, data = await self.call("POST", "/api/documents", **form)
            self.assertEqual(status, expected)
        self.assertEqual([doc.name for doc in self.store.documents()], ["one"])

    async def test_a_megabyte_or_two_is_taken(self):
        # More than aiohttp accepts by default, and enough to spill to a temp file.
        self.settings.document_token_budget = 10**9
        text = "一二三四五六七八九十" * 50_000  # 1.5 MB as UTF-8
        form = browser_form(("file", "long.txt", text.encode()))
        as_json = json.dumps({"name": "long.json", "text": text}).encode()
        for body, headers in ((form["data"], form["headers"]), (as_json, {})):
            # A file object, as aiohttp asks for a body this large.
            status, doc = await self.call(
                "POST", "/api/documents", data=io.BytesIO(body), headers=headers
            )
            self.assertEqual((status, doc["chars"]), (200, 500_000))
        self.assertEqual([doc.text for doc in self.store.documents()], [text, text])

    async def test_bodies_over_the_size_limits_are_413(self):
        self.settings.document_token_budget = 10**9
        text = "a" * (MAX_BODY_BYTES + 1)
        as_json = json.dumps({"name": "huge", "text": text}).encode()

        async def in_pieces():  # without a Content-Length to judge by
            for start in range(0, len(as_json), 1 << 16):
                yield as_json[start : start + (1 << 16)]

        for body in (io.BytesIO(as_json), in_pieces()):
            status, data = await self.call("POST", "/api/documents", data=body)
            self.assertEqual(
                (status, data), (413, {"error": "The request is larger than 4 MB."})
            )
        self.assertEqual(self.store.documents(), [])
        # A file may be larger than that: a PDF is mostly layout and pictures.
        form = browser_form(("file", "big.txt", text.encode()))
        status, data = await self.call(
            "POST",
            "/api/documents",
            data=io.BytesIO(form["data"]),
            headers=form["headers"],
        )
        self.assertEqual(status, 200, data)
        form = browser_form(("file", "huge.txt", b"a" * (MAX_UPLOAD_BYTES + 1)))
        status, data = await self.call(
            "POST",
            "/api/documents",
            data=io.BytesIO(form["data"]),
            headers=form["headers"],
        )
        self.assertEqual(status, 413)
        self.assertIn("larger than 20 MB", data["error"])
        self.assertEqual([doc.name for doc in self.store.documents()], ["big.txt"])

    async def test_a_pdf_that_expands_beyond_the_budget_is_refused_early(self):
        self.settings.document_token_budget = 50
        form = browser_form(("file", "manual.pdf", tiny_pdf("x" * 500)))
        status, data = await self.call("POST", "/api/documents", **form)
        self.assertEqual(status, 413)
        self.assertIn("more text than can be kept", data["error"])
        self.assertEqual(self.store.documents(), [])

    async def test_a_text_file_far_over_the_budget_is_refused_before_it_is_measured(
        self,
    ):
        # Twelve megabytes of Chinese text: decoding it and counting its
        # characters one by one took half a gigabyte, enough to get a small
        # host's whole service killed. It is refused by its size alone.
        book = ("很久很久以前，有一个小村庄。" * 300_000).encode()
        self.assertGreater(len(book), 12_000_000)
        form = browser_form(("file", "book.txt", book))
        started = time.perf_counter()
        status, data = await self.call(
            "POST",
            "/api/documents",
            data=io.BytesIO(form["data"]),
            headers=form["headers"],
        )
        self.assertEqual(status, 413)
        self.assertIn("more text than can be kept", data["error"])
        self.assertLess(time.perf_counter() - started, 3.0)
        self.assertEqual(self.store.documents(), [])

    async def test_names_and_notes_have_a_length_limit(self):
        long_name = "名" * (MAX_NOTE_CHARS + 1)
        form = browser_form(("file", long_name + ".txt", "内容".encode()))
        requests = (
            ("/api/documents", {"json": {"name": long_name, "text": "内容"}}),
            ("/api/documents", form),
            ("/api/memories", {"json": {"text": "记" * (MAX_NOTE_CHARS + 1)}}),
        )
        for path, options in requests:
            status, data = await self.call("POST", path, **options)
            self.assertEqual(status, 413, data)
        self.assertEqual((self.store.documents(), self.store.memories()), ([], []))

    async def test_bytes_that_are_not_utf8_text_are_415(self):
        uploads = {
            "latin-1": ("café.txt", "café au lait".encode("latin-1")),
            "gbk": ("笔记.txt", "周五晚上吃饺子".encode("gbk")),
            "utf-16": ("notes.txt", "hello".encode("utf-16")),
            "utf-16 without a mark": ("notes.txt", "hello".encode("utf-16-le")),
            "png": ("photo.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"),
            "no file name": (None, b"\xff\xfe\xfd"),
            "no file name, utf-16": (None, "hello".encode("utf-16-le")),
        }
        for label, (filename, content) in uploads.items():
            with self.subTest(label):
                form = browser_form(("file", filename, content))
                status, data = await self.call("POST", "/api/documents", **form)
                self.assertEqual(status, 415)
                self.assertIn("Only UTF-8 text", data["error"])
                self.assertIn(".txt, .md, .csv, .json or .pdf", data["error"])
        self.assertEqual(self.store.documents(), [])

    async def test_pdf_upload_stores_its_text(self):
        form = browser_form(("file", "bins.pdf", tiny_pdf("Bins go out on Tuesday")))
        status, data = await self.call("POST", "/api/documents", **form)
        self.assertEqual(status, 200, data)
        self.assertEqual(
            [(d.name, d.text) for d in self.store.documents()],
            [("bins.pdf", "Bins go out on Tuesday")],
        )
        problems = {
            "a scan": (tiny_pdf(), "no text in it"),
            "a damaged file": (
                b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj",
                "could not be read",
            ),
        }
        for label, (content, message) in problems.items():
            with self.subTest(label):
                form = browser_form(("file", "paper.pdf", content))
                status, data = await self.call("POST", "/api/documents", **form)
                self.assertEqual(status, 415)
                self.assertIn(message, data["error"])
        self.assertEqual(len(self.store.documents()), 1)

    async def test_bad_uploads_are_400(self):
        requests: dict[str, dict[str, Any]] = {
            "no name": {"json": {"text": "x"}},
            "no text": {"json": {"name": "x"}},
            "blank text": {"json": {"name": "x", "text": " \n "}},
            "text is not a string": {"json": {"name": "x", "text": 5}},
            "not an object": {"json": ["name", "text"]},
            "not json": {"data": b"name=x&text=y"},
            "not utf-8": {"data": b'{"name": "x", "text": "\xff"}'},
            "empty body": {"data": b""},
            "half an emoji": {"data": b'{"name": "x", "text": "\\ud83d"}'},
            "form without a file": browser_form(("name", None, b"x")),
            "empty file": browser_form(("file", "empty.txt", b"")),
            "blank file": browser_form(("file", "blank.txt", b" \n\n")),
            "file without any name": browser_form(("file", None, b"some text")),
            "two names": browser_form(
                ("name", "a.txt", b"a"), ("file", "b.txt", b"some text")
            ),
            "broken form": {
                "data": b"--nonsense",
                "headers": {
                    "Content-Type": f"multipart/form-data; boundary={BOUNDARY}"
                },
            },
            "form without a boundary": {
                "data": b"x",
                "headers": {"Content-Type": "multipart/form-data"},
            },
        }
        for label, options in requests.items():
            with self.subTest(label):
                status, data = await self.call("POST", "/api/documents", **options)
                self.assertEqual(status, 400)
                self.assertTrue(data["error"])
        self.assertEqual(self.store.documents(), [])

    async def test_unknown_document_is_404_and_bad_id_is_400(self):
        for method in ("GET", "DELETE"):
            status, data = await self.call(method, "/api/documents/7")
            self.assertEqual(
                (status, data), (404, {"error": "There is no document 7."})
            )
            for ident in ("abc", "1.5", "-1", "+1", "1_0", "１", "9" * 30):
                with self.subTest(method=method, ident=ident):
                    status, data = await self.call(method, f"/api/documents/{ident}")
                    self.assertEqual(status, 400)
                    self.assertIn("whole number", data["error"])

    async def test_uploaded_document_reaches_the_model(self):
        fact = "The guest wifi password is tangerine-42."
        await self.call(
            "POST",
            "/api/documents",
            **browser_form(("file", "wifi.txt", fact.encode())),
        )
        status, _ = await self.call("POST", "/api/ask", json={"text": "wifi?"})
        self.assertEqual(status, 200)
        stable = self.llm.systems[-1][0].text
        self.assertIn(f'<document name="wifi.txt">\n{fact}\n</document>', stable)

        await self.call("DELETE", "/api/documents/1")
        await self.call("POST", "/api/ask", json={"text": "and now?"})
        self.assertNotIn("tangerine", "".join(b.text for b in self.llm.systems[-1]))


class MemoryTests(AdminCase):
    async def test_add_edit_and_delete(self):
        status, memory = await self.call(
            "POST", "/api/memories", json={"text": "  奶奶对花生过敏。 "}
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            (memory["id"], memory["text"], memory["origin"]),
            (1, "奶奶对花生过敏。", "manual"),
        )
        self.assertEqual(
            set(memory), {"id", "text", "origin", "created_ms", "updated_ms"}
        )
        status, listing = await self.call("GET", "/api/memories")
        self.assertEqual(
            (status, listing), (200, {"memories": [memory], "enabled": True})
        )

        status, edited = await self.call(
            "PUT", "/api/memories/1", json={"text": "奶奶对花生和虾过敏。"}
        )
        self.assertEqual((status, edited["text"]), (200, "奶奶对花生和虾过敏。"))
        self.assertEqual((edited["id"], edited["origin"]), (1, "manual"))
        self.assertGreaterEqual(edited["updated_ms"], memory["updated_ms"])
        status, listing = await self.call("GET", "/api/memories")
        self.assertEqual(listing["memories"], [edited])

        self.assertEqual(
            await self.call("DELETE", "/api/memories/1"), (200, {"ok": True})
        )
        status, listing = await self.call("GET", "/api/memories")
        self.assertEqual(listing["memories"], [])

    async def test_unknown_memory_is_404_and_bad_input_is_400(self):
        gone = (404, {"error": "There is no memory 9."})
        self.assertEqual(
            await self.call("PUT", "/api/memories/9", json={"text": "x"}), gone
        )
        self.assertEqual(await self.call("DELETE", "/api/memories/9"), gone)
        await self.call("POST", "/api/memories", json={"text": "kept"})
        bad: list[tuple[str, str, dict[str, Any]]] = [
            ("POST", "/api/memories", {"json": {}}),
            ("POST", "/api/memories", {"json": {"text": "   "}}),
            ("POST", "/api/memories", {"json": {"text": ["a"]}}),
            ("POST", "/api/memories", {"data": b"{"}),
            ("POST", "/api/memories", {"data": b'{"text": "half an emoji \\ud83d"}'}),
            ("PUT", "/api/memories/1", {"json": {"text": ""}}),
            ("PUT", "/api/memories/1", {"json": "text"}),
            ("PUT", "/api/memories/one", {"json": {"text": "x"}}),
            ("PUT", "/api/memories/consolidate", {"json": {"text": "x"}}),
            ("DELETE", "/api/memories/1.0", {}),
        ]
        for method, path, options in bad:
            with self.subTest(method=method, path=path, options=options):
                status, data = await self.call(method, path, **options)
                self.assertEqual(status, 400)
                self.assertTrue(data["error"])
        self.assertEqual([m.text for m in self.store.memories()], ["kept"])

    async def test_manual_memory_reaches_the_model(self):
        await self.call("POST", "/api/memories", json={"text": "奶奶对花生过敏。"})
        status, _ = await self.call("POST", "/api/ask", json={"text": "晚饭吃什么"})
        self.assertEqual(status, 200)
        self.assertIn("- 奶奶对花生过敏。", self.llm.systems[-1][1].text)

        await self.call("PUT", "/api/memories/1", json={"text": "奶奶爱吃花生。"})
        await self.call("POST", "/api/ask", json={"text": "再想想"})
        remembered = self.llm.systems[-1][1].text
        self.assertIn("- 奶奶爱吃花生。", remembered)
        self.assertNotIn("过敏", remembered)

    async def test_listing_says_when_memory_is_switched_off(self):
        self.settings.memory_enabled = False
        status, listing = await self.call("GET", "/api/memories")
        self.assertEqual((status, listing), (200, {"memories": [], "enabled": False}))

    async def test_consolidate_distills_the_session(self):
        await self.call("POST", "/api/memories", json={"text": "家里有一只猫。"})
        await self.call("POST", "/api/ask", json={"text": "记住，我叫小明"})
        self.llm.update = MemoryUpdate(
            summary="小明介绍了自己。", add=["家里有人叫小明。"], update=[], remove=[]
        )
        status, data = await self.call("POST", "/api/memories/consolidate")
        self.assertEqual((status, data), (200, self.report(distilled=1)))
        self.assertIn("记住，我叫小明", self.llm.prompts[-1])
        self.assertIn("[1] 家里有一只猫。", self.llm.prompts[-1])

        status, listing = await self.call("GET", "/api/memories")
        self.assertEqual(
            [(m["text"], m["origin"]) for m in listing["memories"]],
            [("家里有一只猫。", "manual"), ("家里有人叫小明。", "auto")],
        )
        # Nothing is left to distill.
        self.assertEqual(
            await self.call("POST", "/api/memories/consolidate"),
            (200, self.report()),
        )
        # The next conversation starts with what was distilled.
        await self.call("POST", "/api/ask", json={"text": "我叫什么"})
        remembered = self.llm.systems[-1][1].text
        self.assertIn("- 家里有人叫小明。", remembered)
        self.assertIn("小明介绍了自己。", remembered)
        self.assertEqual(len(self.llm.messages[-1]), 1)  # a new session

    async def test_two_consolidations_at_once_do_not_save_memories_twice(self):
        await self.call("POST", "/api/ask", json={"text": "记住，我叫小明"})
        self.llm.update = MemoryUpdate(
            summary="小明介绍了自己。", add=["家里有人叫小明。"], update=[], remove=[]
        )
        self.llm.delay = 0.05  # a model call takes long enough to overlap
        replies = await asyncio.gather(
            self.call("POST", "/api/memories/consolidate"),
            self.call("POST", "/api/memories/consolidate"),
        )
        self.assertEqual(
            sorted(data["distilled"] for _, data in replies), [0, 1], replies
        )
        self.assertEqual(
            [memory.text for memory in self.store.memories()], ["家里有人叫小明。"]
        )
        self.assertEqual(len(self.llm.prompts), 1)

    async def test_consolidate_reports_a_session_it_could_not_distill(self):
        await self.call("POST", "/api/ask", json={"text": "你好"})
        self.llm.fail = LLMError("the model is unreachable")
        with self.assertLogs("xiaobrain.brain", "WARNING"):
            status, data = await self.call("POST", "/api/memories/consolidate")
        self.assertEqual((status, data), (200, self.report(failed=1)))

    async def test_consolidate_tells_a_failure_from_what_it_left_alone(self):
        # Neither of these is a failure, and the log has nothing about them.
        await self.call("POST", "/api/ask", json={"text": "你好"})
        self.settings.memory_enabled = False
        self.assertEqual(
            await self.call("POST", "/api/memories/consolidate"),
            (200, self.report(memory_enabled=False)),
        )
        self.settings.memory_enabled = True
        self.llm.thinking = 0.2  # an answer that is still being given
        asking = asyncio.create_task(
            self.call("POST", "/api/ask", json={"text": "讲个故事"})
        )
        await asyncio.sleep(0.05)
        self.assertEqual(
            await self.call("POST", "/api/memories/consolidate"),
            (200, self.report(in_use=1)),
        )
        await asking
        self.assertEqual(self.llm.prompts, [])

    async def test_a_memory_edited_while_distilling_keeps_the_edit(self):
        await self.call("POST", "/api/memories", json={"text": "主人住在上海"})
        await self.call("POST", "/api/memories", json={"text": "主人养了一只狗"})
        await self.call("POST", "/api/ask", json={"text": "我搬家了"})
        self.llm.delay = 0.2
        self.llm.update = MemoryUpdate(
            summary="主人搬家了。",
            add=[],
            update=[MemoryEdit(id=1, text="主人住在北京")],
            remove=[2],
        )
        distilling = asyncio.create_task(self.call("POST", "/api/memories/consolidate"))
        await asyncio.sleep(0.05)  # the model is at work on the old list
        status, _ = await self.call(
            "PUT", "/api/memories/1", json={"text": "主人住在北京朝阳区"}
        )
        self.assertEqual(status, 200)
        status, _ = await self.call(
            "PUT", "/api/memories/2", json={"text": "主人养了一只猫"}
        )
        self.assertEqual(status, 200)
        self.assertEqual(await distilling, (200, self.report(distilled=1)))
        self.assertEqual(
            [memory.text for memory in self.store.memories()],
            ["主人住在北京朝阳区", "主人养了一只猫"],
        )

    @staticmethod
    def report(distilled=0, failed=0, in_use=0, memory_enabled=True):
        return {
            "memory_enabled": memory_enabled,
            "distilled": distilled,
            "failed": failed,
            "in_use": in_use,
        }


class ConversationTests(AdminCase):
    async def test_ask_replies_and_logs_both_turns(self):
        status, data = await self.call(
            "POST", "/api/ask", json={"text": "  今天星期几？ "}
        )
        self.assertEqual((status, data), (200, {"reply": self.llm.reply}))
        (message,) = self.llm.messages[-1]
        self.assertEqual(message.role, "user")
        self.assertTrue(message.text.endswith("] 今天星期几？"), message.text)

        status, data = await self.call("GET", "/api/turns")
        self.assertEqual(status, 200)
        asked, answered = data["turns"]
        self.assertEqual(
            {key: asked[key] for key in ("role", "text", "interrupted")},
            {"role": "user", "text": "今天星期几？", "interrupted": False},
        )
        self.assertEqual(
            {key: answered[key] for key in ("role", "text", "interrupted")},
            {"role": "assistant", "text": self.llm.reply, "interrupted": False},
        )
        self.assertEqual(
            set(asked), {"id", "session_id", "ts_ms", "role", "text", "interrupted"}
        )
        self.assertEqual(asked["session_id"], answered["session_id"])
        self.assertLess(asked["id"], answered["id"])
        self.assertAlmostEqual(asked["ts_ms"], now_ms(), delta=5000)
        self.assertEqual(self.store.recent_turns()[0].meta["source"], "admin")

    async def test_follow_up_continues_the_conversation(self):
        await self.call("POST", "/api/ask", json={"text": "first"})
        await self.call("POST", "/api/ask", json={"text": "second"})
        self.assertEqual(
            [message.role for message in self.llm.messages[-1]],
            ["user", "assistant", "user"],
        )

    async def test_model_failure_is_502_with_its_message(self):
        self.llm.fail = LLMError("Claude is rate limiting this key; try again shortly.")
        status, data = await self.call("POST", "/api/ask", json={"text": "hello"})
        self.assertEqual(
            (status, data),
            (502, {"error": "Claude is rate limiting this key; try again shortly."}),
        )
        # The question stays on record.
        status, data = await self.call("GET", "/api/turns")
        self.assertEqual(
            [(turn["role"], turn["text"]) for turn in data["turns"]],
            [("user", "hello")],
        )

    async def test_ask_needs_text(self):
        for options in (
            {"json": {}},
            {"json": {"text": " "}},
            {"data": b"hello"},
            {"data": b'{"text": "half an emoji \\ud83d"}'},
        ):
            with self.subTest(options=options):
                status, data = await self.call("POST", "/api/ask", **options)
                self.assertEqual(status, 400)
                self.assertTrue(data["error"])
        self.assertEqual(self.llm.systems, [])

    async def test_turns_mark_interruptions_and_honour_limit(self):
        session = self.store.open_session(now_ms(), 60_000)
        for number in range(3):
            self.store.add_turn(session, "user", f"question {number}")
            self.store.add_turn(
                session,
                "assistant",
                f"answer {number}",
                meta={"interrupted": number == 2},
            )
        status, data = await self.call("GET", "/api/turns", params={"limit": "2"})
        self.assertEqual(
            [(turn["text"], turn["interrupted"]) for turn in data["turns"]],
            [("question 2", False), ("answer 2", True)],
        )
        status, data = await self.call("GET", "/api/turns")
        self.assertEqual(len(data["turns"]), 6)
        for path in ("/api/turns", "/api/utterances"):
            for limit in ("1", "500"):
                status, _ = await self.call("GET", path, params={"limit": limit})
                self.assertEqual(status, 200)
            for limit in (
                "0",
                "501",
                "-1",
                "1.5",
                "abc",
                "",
                "1_0",
                "+5",
                "５",
                "9" * 4400,
            ):
                with self.subTest(path=path, limit=limit):
                    status, data = await self.call("GET", path, params={"limit": limit})
                    self.assertEqual(status, 400)
                    self.assertIn("1 to 500", data["error"])

    async def test_utterances(self):
        self.store.log_utterance(1000, "打开客厅的灯", "好的", "native", {"raw": 1})
        self.store.log_utterance(2000, "讲个笑话", "", "model")
        heard = [
            {
                "id": 1,
                "ts_ms": 1000,
                "query": "打开客厅的灯",
                "native_answer": "好的",
                "route": "native",
            },
            {
                "id": 2,
                "ts_ms": 2000,
                "query": "讲个笑话",
                "native_answer": "",
                "route": "model",
            },
        ]
        self.assertEqual(
            await self.call("GET", "/api/utterances"), (200, {"utterances": heard})
        )
        self.assertEqual(
            await self.call("GET", "/api/utterances?limit=1"),
            (200, {"utterances": heard[1:]}),
        )


class SpeakerTests(AdminCase):
    async def test_say_makes_the_speaker_talk(self):
        status, data = await self.call("POST", "/api/say", json={"text": " 测试一下 "})
        self.assertEqual((status, data), (200, {"ok": True}))
        self.assertEqual(self.speaker.said, ["测试一下"])
        self.assertEqual(self.store.stats()["turns"], 0)  # not a conversation

    async def test_say_tells_when_there_was_nothing_to_say(self):
        # Marks, a link or an emoji are left out of what a voice says; with
        # nothing else in the text, "ok" would be a wrong answer.
        for text in ("……", "https://www.mi.com/service", "😊", "？"):
            with self.subTest(text):
                status, data = await self.call("POST", "/api/say", json={"text": text})
                self.assertEqual(status, 400)
                self.assertIn("nothing in that for a voice to say", data["error"])
        self.assertEqual(self.speaker.said, [])

    async def test_say_reports_why_the_speaker_did_not(self):
        for failure, shown in (
            (RuntimeError("The speaker refused the request."), "refused the request"),
            (TimeoutError(), "TimeoutError"),
        ):
            self.speaker.fail = failure
            with self.assertLogs("xiaobrain.admin", "WARNING"):
                status, data = await self.call(
                    "POST", "/api/say", json={"text": "测试"}
                )
            self.assertEqual(status, 502)
            self.assertIn(shown, data["error"])

    async def test_say_without_a_speaker_is_503(self):
        client = await self.serve()
        status, data = await self.call(
            "POST", "/api/say", client=client, json={"text": "测试"}
        )
        self.assertEqual(status, 503)
        self.assertIn("No speaker", data["error"])

    async def test_say_needs_text(self):
        status, data = await self.call("POST", "/api/say", json={"text": ""})
        self.assertEqual(status, 400)
        self.assertEqual(self.speaker.said, [])

    async def test_what_is_said_or_asked_has_a_length_limit(self):
        # The speaker would be busy for minutes, and a question is sent along
        # with every later one of its conversation.
        status, data = await self.call(
            "POST", "/api/say", json={"text": "说" * (MAX_SAY_CHARS + 1)}
        )
        self.assertEqual(status, 413)
        self.assertIn(f"the most is {MAX_SAY_CHARS}", data["error"])
        status, data = await self.call(
            "POST", "/api/ask", json={"text": "问" * (MAX_ASK_CHARS + 1)}
        )
        self.assertEqual(status, 413)
        self.assertEqual((self.speaker.said, self.llm.messages), ([], []))
        status, _ = await self.call(
            "POST", "/api/say", json={"text": "说" * MAX_SAY_CHARS}
        )
        self.assertEqual(status, 200)


class StatusTests(AdminCase):
    async def test_status(self):
        self.engine = {"state": "listening", "answered": 1, "last_error": ""}
        await self.call("POST", "/api/ask", json={"text": "你好"})
        await self.call("POST", "/api/memories", json={"text": "家里有一只猫。"})
        async with self.client.get(
            "/api/status", headers={"Authorization": f"Bearer {TOKEN}"}
        ) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
            # Chinese is sent as itself, not as \u escapes.
            self.assertIn("客厅的小爱", await response.text())
            data = await response.json()
        self.assertEqual(
            data,
            {
                "provider": "claude",
                "model": self.settings.model,
                "assistant_name": "Claude",
                "mode": "all",
                "stats": {
                    "sessions": 1,
                    "turns": 2,
                    "memories": 1,
                    "documents": 0,
                    "utterances": 0,
                },
                "speaker": {
                    "speaker": "客厅的小爱",
                    "hardware": "LX06",
                    "last_error": "",
                },
                "engine": {"state": "listening", "answered": 1, "last_error": ""},
            },
        )
        self.assertEqual(data["stats"], self.store.stats())

    async def test_status_without_speaker_or_engine(self):
        client = await self.serve()
        status, data = await self.call("GET", "/api/status", client=client)
        self.assertEqual(status, 200)
        self.assertEqual((data["speaker"], data["engine"]), (None, None))

    async def test_status_takes_whatever_the_engine_reports(self):
        self.engine = {
            "error": ValueError("lost the speaker"),
            "token_path": Path("/data/mi.token"),
            "device": "\udcff",
        }
        status, data = await self.call("GET", "/api/status")
        self.assertEqual(status, 200)
        self.assertEqual(
            data["engine"],
            {
                "error": "lost the speaker",
                "token_path": "/data/mi.token",
                "device": "\udcff",
            },
        )

    async def test_a_crash_is_a_json_500_and_is_logged(self):
        def broken() -> dict[str, Any]:
            raise RuntimeError("the engine fell over")

        client = await self.serve(status=broken)
        with self.assertLogs("xiaobrain.admin", "ERROR") as logs:
            status, data = await self.call("GET", "/api/status", client=client)
        self.assertEqual(status, 500)
        self.assertEqual(data, {"error": "Internal error: the engine fell over"})
        self.assertIn("GET '/api/status' failed", logs.output[0])


class StartAdminTests(AdminCase):
    async def start(self) -> str:
        """Start the real server on a free port; returns its base URL."""
        self.settings.admin_port = 0
        app = create_app(self.settings, self.store, self.brain)
        with self.assertLogs("xiaobrain.admin", "INFO") as logs:
            runner = await start_admin(app, self.settings)
        self.runner = runner
        self.addAsyncCleanup(runner.cleanup)
        url = f"http://127.0.0.1:{bound_port(runner)}"
        self.assertEqual(
            logs.output, [f"INFO:xiaobrain.admin:Admin page and API on {url}"]
        )
        return url

    async def test_port_zero_binds_a_free_port_and_logs_it(self):
        url = await self.start()
        self.assertNotEqual(url, "http://127.0.0.1:0")
        async with aiohttp.ClientSession() as session:
            async with session.get(url + "/healthz") as response:
                self.assertEqual(await response.json(), {"ok": True})
            async with session.get(url + "/api/status") as response:
                self.assertEqual(response.status, 401)

    async def test_compressed_bodies_are_not_inflated(self):
        # Four megabytes that travel as a few kilobytes: inflating them is
        # work on the loop that listens to the speaker, for anyone who asks.
        url = await self.start()
        bomb = gzip.compress(json.dumps({"text": "a" * (4 << 20)}).encode())
        self.assertLess(len(bomb), 10_000)
        packed = {"Content-Encoding": "gzip", "Content-Type": "application/json"}
        auth = {"Authorization": f"Bearer {TOKEN}"}
        async with aiohttp.ClientSession() as session:
            for headers, expected in ((packed, 401), ({**packed, **auth}, 415)):
                async with session.post(
                    url + "/api/ask", data=bomb, headers=headers
                ) as response:
                    self.assertEqual(response.status, expected)
                    reply = await response.json()
            self.assertEqual(reply, {"error": "Send the request body uncompressed."})
        self.assertEqual(self.llm.messages, [])

    async def test_stopping_lets_a_request_finish(self):
        url = await self.start()
        self.llm.thinking = 0.2
        auth = {"Authorization": f"Bearer {TOKEN}"}
        async with aiohttp.ClientSession() as session:
            asking = asyncio.create_task(
                session.post(url + "/api/ask", json={"text": "你好"}, headers=auth)
            )
            while not self.runner.app[RUNNING]:
                await asyncio.sleep(0.01)
            await stop_admin(self.runner, grace=5)
            response = await asking
            self.assertEqual(response.status, 200)
            self.assertEqual((await response.json())["reply"], self.llm.reply)
        self.assertEqual(
            [t.role for t in self.store.recent_turns()], ["user", "assistant"]
        )

    async def test_stopping_ends_a_request_that_takes_too_long(self):
        url = await self.start()
        self.llm.thinking = 60
        auth = {"Authorization": f"Bearer {TOKEN}"}
        async with aiohttp.ClientSession() as session:
            asking = asyncio.create_task(
                session.post(url + "/api/ask", json={"text": "你好"}, headers=auth)
            )
            while not self.runner.app[RUNNING]:
                await asyncio.sleep(0.01)
            started = asyncio.get_running_loop().time()
            await stop_admin(self.runner, grace=0.1)
            self.assertLess(asyncio.get_running_loop().time() - started, 2)
            # Nothing is running any more: the caller may close the store and
            # the model client, which the request was using.
            self.assertEqual(self.runner.app[RUNNING], set())
            self.assertEqual([t.role for t in self.store.recent_turns()], ["user"])
            with self.assertRaises(aiohttp.ClientError):
                await asking

    async def test_service_log_gets_changes_and_failures_only(self):
        url = await self.start()
        auth = {"Authorization": f"Bearer {TOKEN}"}
        requests = (
            ("GET", "/healthz", {}, 200),
            ("GET", "/", {}, 200),
            ("GET", "/wp-login.php", {}, 404),
            ("GET", "/api/status", auth, 200),
            ("GET", "/api/status", {}, 401),
            ("POST", "/api/memories", auth, 400),
            ("DELETE", "/api/memories/1", auth, 404),
        )
        with self.assertLogs("xiaobrain.admin", "INFO") as logs:
            async with aiohttp.ClientSession() as session:
                for method, path, headers, expected in requests:
                    request = session.request(method, url + path, headers=headers)
                    async with request as response:
                        self.assertEqual(response.status, expected, path)
            for _ in range(200):  # a line is written once the reply is out
                if len(logs.output) >= 3:
                    break
                await asyncio.sleep(0.005)
        self.assertEqual(
            [
                re.sub(r"^.*?:127\.0\.0\.1 | in \d+ ms$", "", line)
                for line in logs.output
            ],
            [
                "GET '/api/status' -> 401",
                "POST '/api/memories' -> 400",
                "DELETE '/api/memories/1' -> 404",
            ],
        )

    async def test_a_taken_port_is_an_oserror(self):
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))
            taken.listen()
            self.settings.admin_port = taken.getsockname()[1]
            app = create_app(self.settings, self.store, self.brain)
            cleaned: list[bool] = []

            async def note(app) -> None:
                cleaned.append(True)

            app.on_cleanup.append(note)
            with self.assertRaises(OSError):
                await start_admin(app, self.settings)
            self.assertEqual(cleaned, [True])  # nothing is left half started


if __name__ == "__main__":
    unittest.main()
