"""Live-check server: input validation and request guards (no models, no network)."""
import json
import threading
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer

import pytest

from app import server


def test_validate_limits():
    ok = server.validate({"question": " Is X  Y? ", "snippets": ["a  b", " "], "type": "bogus", "generator": "x",
                          "judge": "x"})
    assert ok["question"] == "Is X Y?" and ok["snippets"] == ["a b"]
    assert ok["type"] == "summary" and ok["generator"] == "llama3.1:8b" and ok["judge_model"]
    for bad in ({}, {"question": "q"}, {"question": "q", "snippets": []}, {"question": "q" * 601, "snippets": ["s"]},
                {"question": "q", "snippets": ["s" * 4001]}, {"question": "q", "snippets": ["s"], "answer": "a" * 4001}):
        with pytest.raises(ValueError):
            server.validate(bad)


@pytest.fixture(scope="module")
def srv():
    s = ThreadingHTTPServer(("127.0.0.1", 0), partial(server.Handler, directory=str(server.SITE)))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()


def _post(url, data, headers):
    req = urllib.request.Request(url + "/api/check", data=data, headers=headers, method="POST")
    try:
        return urllib.request.urlopen(req, timeout=5).status
    except urllib.error.HTTPError as e:
        return e.code


def test_guards(srv):
    assert _post(srv, b"x", {"Content-Type": "text/plain"}) == 415
    assert _post(srv, b"{}", {"Content-Type": "application/json", "Origin": "https://evil.example"}) == 403
    assert _post(srv, b"{}", {"Content-Type": "application/json", "Host": "evil.example"}) == 403
    assert _post(srv, json.dumps({"question": ""}).encode(), {"Content-Type": "application/json"}) == 400
