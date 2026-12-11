#!/usr/bin/env python3
"""End-to-end test of the SM89 HTTP server against the real shards.

    python3 tests/test_server.py <shard1.gguf> [shard2.gguf ...]

With no shard arguments it defaults to the split UD-Q4_K_S GGUFs under
~/models/Qwen4-35B-A3B/. Starts build/sm89-inspect (serve subcommand; override
with $SM89_BIN) on port 8093 ($SM89_TEST_PORT), waits for /health, checks
/v1/models, then one tiny OpenAI chat completion and one Anthropic message
(max_tokens=4 each), plus cheap error-path checks (400 malformed JSON,
404 unknown route). The server is always killed on exit.

Loading the real 35B model on CPU needs ~20 GB RAM (mmap pages are shared
only with a process mapping the same GGUF files) and 4 generated tokens can
take minutes, so every timeout is 600 s and each phase reports its timing.
Set SM89_HEALTH_ONLY=1 to skip generation (health/models/error checks only,
e.g. under RAM pressure from other services) and SM89_TEST_STREAM=1 to also
exercise both streaming modes (two extra short generations).
"""

import glob
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = os.environ.get("SM89_BIN") or str(ROOT / "build" / "sm89-inspect")
PORT = int(os.environ.get("SM89_TEST_PORT", "8093"))
BASE = f"http://127.0.0.1:{PORT}"
HEALTH_TIMEOUT_S = 600
REQUEST_TIMEOUT_S = 600


def log(msg):
    print(f"[test_server] {msg}", flush=True)


def request(method, path, payload=None, raw=None, timeout=30):
    """-> (status, parsed_json_or_text)."""
    if raw is not None:
        data = raw
    elif payload is not None:
        data = json.dumps(payload).encode()
    else:
        data = None
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
            return resp.status, _parse(body)
    except urllib.error.HTTPError as e:
        return e.code, _parse(e.read().decode("utf-8", "replace"))


def _parse(body):
    try:
        return json.loads(body)
    except ValueError:
        return body


def elapsed_since(t0):
    return f"{time.monotonic() - t0:.1f}s"


def wait_for_health(proc):
    t0 = time.monotonic()
    deadline = t0 + HEALTH_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode} (see stderr above)")
        try:
            status, body = request("GET", "/health", timeout=5)
            if status == 200 and body == {"status": "ok"}:
                log(f"health ok after {elapsed_since(t0)}")
                return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError(f"server did not answer /health within {HEALTH_TIMEOUT_S}s")


def check_models():
    t0 = time.monotonic()
    status, body = request("GET", "/v1/models")
    assert status == 200, f"/v1/models status {status}: {body!r}"
    ids = [m.get("id") for m in body.get("data", [])]
    assert "sm89-qwen4" in ids, f"/v1/models ids {ids}"
    entry = next(m for m in body["data"] if m.get("id") == "sm89-qwen4")
    log(f"/v1/models ok ({elapsed_since(t0)}), entry={entry}")


def check_error_paths():
    status, body = request("POST", "/v1/chat/completions", raw=b"{not json")
    assert status == 400, f"malformed JSON: expected 400, got {status}: {body!r}"
    status, body = request("GET", "/no-such-route")
    assert status == 404, f"unknown route: expected 404, got {status}: {body!r}"
    log("error paths ok (400 malformed JSON, 404 unknown route)")


def check_chat():
    t0 = time.monotonic()
    status, body = request(
        "POST",
        "/v1/chat/completions",
        {
            "model": "sm89-qwen4",
            "messages": [{"role": "user", "content": "Say hi in one short sentence."}],
            "max_tokens": 4,
            "temperature": 0,
        },
        timeout=REQUEST_TIMEOUT_S,
    )
    assert status == 200, f"chat completion status {status}: {body!r}"
    choice = body["choices"][0]
    text = choice["message"]["content"]
    assert isinstance(text, str) and text, f"chat content empty: {body!r}"
    usage = body["usage"]
    assert usage["prompt_tokens"] > 0, f"usage {usage}"
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"], f"usage {usage}"
    log(f"chat completion ok ({elapsed_since(t0)}): finish={choice['finish_reason']} "
        f"usage={usage} text={text!r}")


def check_messages():
    t0 = time.monotonic()
    status, body = request(
        "POST",
        "/v1/messages",
        {
            "model": "sm89-qwen4",
            "max_tokens": 4,
            "messages": [{"role": "user", "content": "Say hi in one short sentence."}],
        },
        timeout=REQUEST_TIMEOUT_S,
    )
    assert status == 200, f"messages status {status}: {body!r}"
    assert body["content"] and body["content"][0]["type"] == "text", f"content shape: {body!r}"
    text = body["content"][0]["text"]
    assert isinstance(text, str) and text, f"messages text empty: {body!r}"
    assert body["stop_reason"] in ("end_turn", "max_tokens"), f"stop_reason {body.get('stop_reason')}"
    assert body["usage"]["input_tokens"] > 0 and body["usage"]["output_tokens"] >= 0, body["usage"]
    log(f"anthropic messages ok ({elapsed_since(t0)}): stop={body['stop_reason']} "
        f"usage={body['usage']} text={text!r}")


def check_streams():
    """Both SSE modes (opt-in via SM89_TEST_STREAM=1): 4 tokens each."""
    t0 = time.monotonic()
    status, raw = request(
        "POST",
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 4, "stream": True},
        timeout=REQUEST_TIMEOUT_S,
    )
    # request() JSON-parses when possible; SSE bodies stay text.
    assert status == 200 and isinstance(raw, str) and "data: [DONE]" in raw, f"openai stream: {raw!r}"
    assert '"finish_reason":"' in raw.replace(" ", ""), f"openai stream finish: {raw!r}"
    log(f"openai stream ok ({elapsed_since(t0)})")

    t0 = time.monotonic()
    status, raw = request(
        "POST",
        "/v1/messages",
        {"max_tokens": 4, "messages": [{"role": "user", "content": "Say hi."}], "stream": True},
        timeout=REQUEST_TIMEOUT_S,
    )
    assert status == 200 and isinstance(raw, str), f"anthropic stream: {raw!r}"
    for needle in ("event: message_start", "content_block_delta", "event: message_stop"):
        assert needle in raw, f"anthropic stream missing {needle}: {raw!r}"
    log(f"anthropic stream ok ({elapsed_since(t0)})")


def default_shards():
    pattern = str(Path.home() / "models/Qwen4-35B-A3B/UD-Q4_K_S/*-of-*.gguf")
    return sorted(glob.glob(pattern))


def main():
    shards = sys.argv[1:] or default_shards()
    if not shards:
        log("no shards given and none found under ~/models/Qwen4-35B-A3B/UD-Q4_K_S/")
        return 2
    if not Path(BIN).exists():
        log(f"binary not found: {BIN} (run `make` first, or set SM89_BIN)")
        return 2
    for shard in shards:
        if not Path(shard).exists():
            log(f"shard not found: {shard}")
            return 2

    log(f"starting {BIN} serve {' '.join(shards)} --port {PORT}")
    proc = subprocess.Popen([BIN, "serve", *shards, "--port", str(PORT)])
    overall = time.monotonic()
    try:
        wait_for_health(proc)
        check_models()
        check_error_paths()
        if os.environ.get("SM89_HEALTH_ONLY") == "1":
            log("SM89_HEALTH_ONLY=1: skipping generation checks")
        else:
            check_chat()
            check_messages()
            if os.environ.get("SM89_TEST_STREAM") == "1":
                check_streams()
        log(f"all checks passed in {elapsed_since(overall)}")
        return 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=15)
        log(f"server stopped (exit {proc.returncode})")


if __name__ == "__main__":
    sys.exit(main())
