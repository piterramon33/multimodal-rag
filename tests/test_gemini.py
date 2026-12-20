"""Gemini provider: request translation, usage, errors and provider choice. No network."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from mmrag import gemini, providers
from mmrag.answer import ANSWER_SCHEMA, Evidence, ModelAnswerer, OfflineAnswerer, get_answerer
from mmrag.describe import ModelDescriber, get_describer
from mmrag.gemini import GeminiClient
from mmrag.llm import LLMError
from mmrag.models import FIGURE, Element

PNG = b"\x89PNG fake"


class FakeOpenAI:
    def __init__(self, text, finish="stop", total=None):
        self.requests = []
        self.text, self.finish, self.total = text, finish, total
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **params):
        self.requests.append(params)
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason=self.finish, message=SimpleNamespace(content=self.text))],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=50, total_tokens=self.total or 1050),
        )


def _figure():
    return Element("d-p001-figure1", "d", "d.pdf", 1, FIGURE, (0, 0, 1, 1), "Figure 1: Shares",
                   caption="Figure 1: Shares", summary="Pie chart.")


@pytest.fixture
def no_keys(monkeypatch):
    for name in ("GEMINI_API_KEY", "MMRAG_LLM", "MMRAG_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(providers, "credentials_present", lambda: False)
    return monkeypatch


def test_answer_sends_the_image_as_a_data_url_and_asks_for_the_schema(no_keys):
    client = FakeOpenAI(json.dumps({"answer": "38% work in Engineering.", "value": "38%", "sources": ["S1"],
                                    "insufficient": False}), total=1250)
    answer = ModelAnswerer(GeminiClient(client=client)).answer(
        "What share work in Engineering?", [Evidence("S1", _figure(), image=PNG)])
    request = client.requests[0]
    assert request["model"] == "gemini-3.5-flash-lite"
    assert request["messages"][0]["role"] == "system"
    parts = request["messages"][1]["content"]
    assert [p["type"] for p in parts] == ["text", "image_url", "text"]
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert request["response_format"]["json_schema"]["schema"] == ANSWER_SCHEMA
    assert answer.value == "38%" and answer.source_ids == ["d-p001-figure1"]
    # 200 thinking tokens appear only in the total and are billed as output.
    assert answer.usage.output_tokens == 250
    assert answer.cost_usd == pytest.approx((1000 * 0.30 + 250 * 2.50) / 1_000_000)


def test_describer_works_with_gemini():
    client = FakeOpenAI("Pie chart; Engineering 38%.")
    describer = ModelDescriber(GeminiClient(client=client))
    assert describer.describe(PNG, _figure(), "") == "Pie chart; Engineering 38%."
    assert "response_format" not in client.requests[0] and describer.usage.calls == 1


@pytest.mark.parametrize("text, finish", [("partial", "length"), (None, "stop"), ("", "content_filter")])
def test_cut_off_or_empty_replies_are_errors(text, finish):
    with pytest.raises(LLMError):
        GeminiClient(client=FakeOpenAI(text, finish)).complete("s", [{"type": "text", "text": "q"}])


def test_an_openai_key_is_never_sent_to_google(no_keys):
    no_keys.setenv("OPENAI_API_KEY", "not-for-google")
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiClient()


@pytest.fixture
def local_api():
    """The real OpenAI SDK talking to a local server that replies with a canned status and body."""
    openai = pytest.importorskip("openai")
    servers = []

    def start(status, body):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        sdk = openai.OpenAI(api_key="test", base_url=f"http://127.0.0.1:{server.server_port}/", max_retries=0)
        return GeminiClient(client=sdk, model="gemini-3.5-flash-lite"), seen

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_a_real_sdk_request_round_trips(local_api):
    client, seen = local_api(200, {
        "id": "1", "object": "chat.completion", "created": 1, "model": "gemini-3.5-flash-lite",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}})
    text, used = client.complete("s", [{"type": "text", "text": "q"}], schema=ANSWER_SCHEMA)
    assert text == "ok" and (used.input_tokens, used.output_tokens) == (10, 1)
    path, body = seen[0]
    assert path == "/chat/completions" and body["response_format"]["type"] == "json_schema"


@pytest.mark.parametrize("status, text, expected", [
    (400, "Please pass a valid API key", "credentials were rejected"),  # what Google really returns
    (400, "Invalid image", "HTTP 400"),
    (404, "models/x is not found", "configured model id"),
    (429, "Quota exceeded", "quota"),
    (503, "Overloaded", "HTTP 503"),
])
def test_api_errors_become_readable_messages(local_api, status, text, expected):
    client, _ = local_api(status, [{"error": {"code": status, "message": text, "status": "X"}}])
    with pytest.raises(LLMError, match=expected):
        client.complete("s", [{"type": "text", "text": "q"}])


def test_provider_choice(no_keys):
    assert providers.resolve_provider() == "offline"
    assert isinstance(get_answerer(), OfflineAnswerer)
    no_keys.setattr(providers, "gemini_credentials_present", lambda: True)
    assert providers.resolve_provider() == "gemini"
    no_keys.setattr(providers, "credentials_present", lambda: True)
    assert providers.resolve_provider() == "claude"
    assert providers.resolve_provider("gemini") == "gemini"
    no_keys.setenv("MMRAG_LLM", "offline")
    assert providers.resolve_provider() == "offline"
    with pytest.raises(ValueError):
        providers.resolve_provider("gemni")


def test_gemini_is_wired_into_describer_and_answerer(no_keys):
    pytest.importorskip("openai")
    no_keys.setenv("GEMINI_API_KEY", "test-value")
    assert get_answerer("gemini").name == get_describer("gemini").name == gemini.DEFAULT_GEMINI_MODEL
