import asyncio

import httpx

from jarvis.tools.web import WebFetchTool, WebSearchTool
from jarvis.tools.base import ToolContext

CTX = ToolContext()


def _html_page():
    return """<html><head><title>Example Page</title>
    <style>body{color:red}</style></head>
    <body>
      <script>alert('evil')</script>
      <h1>Welcome</h1>
      <p>Jarvis test paragraph.</p>
    </body></html>"""


def _mock_transport(handler):
    return httpx.MockTransport(handler)


def test_fetch_extracts_text_and_strips_scripts():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, html=_html_page())

    tool = WebFetchTool(transport=_mock_transport(handler), allow_private=True)
    report = asyncio.run(tool.execute({"url": "https://example.com/page"}, CTX))
    assert report.ok
    output = report.result.output
    assert "Welcome" in output and "Jarvis test paragraph." in output
    assert "alert" not in output and "color:red" not in output
    assert "UNTRUSTED_EXTERNAL_CONTENT" in output


def test_fetch_blocks_private_hosts():
    tool = WebFetchTool(allow_private=False)
    report = asyncio.run(tool.execute({"url": "http://127.0.0.1:9000/secret"}, CTX))
    assert report.status == "FAILED"
    assert report.error.kind == "permission"


def test_fetch_http_error_maps_to_failure():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    tool = WebFetchTool(transport=_mock_transport(handler), allow_private=True)
    report = asyncio.run(tool.execute({"url": "https://example.com/missing"}, CTX))
    assert report.status == "FAILED"


def test_search_parses_ddg_fixture():
    fixture_html = """
    <div class="result">
      <a class="result__a" href="https://example.com/a?uddg=https%3A%2F%2Fsite.org%2Fone">First Result</a>
      <a class="result__snippet" href="#">Snippet one text</a>
    </div>
    <div class="result">
      <a class="result__a" href="https://example.com/b?uddg=https%3A%2F%2Fsite.org%2Ftwo">Second Result</a>
      <a class="result__snippet" href="#">Snippet two text</a>
    </div>"""
    parsed = WebSearchTool._parse_ddg_html(fixture_html, max_results=5)
    assert len(parsed) == 2
    assert parsed[0]["title"] == "First Result"
    assert parsed[0]["url"] == "https://site.org/one"
    assert parsed[1]["snippet"] == "Snippet two text"


def test_search_reports_zero_results_honestly():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, html="<html><body><p>nothing here</p></body></html>")

    tool = WebSearchTool(transport=_mock_transport(handler))
    report = asyncio.run(tool.execute({"query": "obscure query"}, CTX))
    assert report.result.evidence["count"] == 0
    assert "(no results found)" in report.result.output


def test_search_tavily_payload_and_parse():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["json"] = request.read().decode()
        return httpx.Response(
            200,
            json={"results": [{"title": "T", "url": "https://t.example", "content": "C"}]},
        )

    tool = WebSearchTool(tavily_api_key="tvly-test", transport=_mock_transport(handler))
    report = asyncio.run(tool.execute({"query": "hello"}, CTX))
    assert report.result.evidence["provider"] == "tavily"
    assert "api.tavily.com" in captured["url"]
