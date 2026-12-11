#!/usr/bin/env python3
"""Greedy token-agreement parity: SM89 vs Basalt oracle on :8090.

Reads SM89-generated token ids (one per line, from test_model stdout),
detokenizes the prompt ids via Basalt /detokenize, asks Basalt for a greedy
completion (temperature 0) of the same prompt, retokenizes the completion
via /tokenize, and reports position-wise token agreement.

Primary path follows the spec: POST /chat/completions with the detokenized
prompt text as the user message. Because that wraps the prompt in Basalt's
chat template (SM89's test_model prompts raw ids), a second raw-text call
to /completions is also made and reported; the raw path is the closer
like-for-like. Oracle calls: 1 detokenize + 1 tokenize + up to 2 completions.
Read-only; never stops/restarts anything.

Usage:
  parity_check.py --ids-file sm89_ids.txt [--prompt-ids 9707 187 319 13563]
                  [--max-tokens 24] [--base http://127.0.0.1:8090]
  cat sm89_ids.txt | parity_check.py -
"""
import argparse
import json
import sys
import urllib.request


def post(base, path, body, timeout=300):
    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def read_ids(spec):
    text = sys.stdin.read() if spec == "-" else open(spec).read()
    ids = []
    for tok in text.replace(",", " ").split():
        try:
            ids.append(int(tok))
        except ValueError:
            continue  # tolerate test_model's stderr-free stdout noise lines
    return ids


def agreement(mine, theirs):
    n = min(len(mine), len(theirs))
    if n == 0:
        return 0.0, None, 0
    agree = sum(1 for a, b in zip(mine[:n], theirs[:n]) if a == b)
    first_diff = next((i for i in range(n) if mine[i] != theirs[i]), None)
    return 100.0 * agree / n, first_diff, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True, help="file with SM89 ids, or - for stdin")
    ap.add_argument("--prompt-ids", type=int, nargs="+", default=[9707, 187, 319, 13563])
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--base", default="http://127.0.0.1:8090")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    mine = read_ids(args.ids_file)
    if not mine:
        print("parity_check: no SM89 ids parsed", file=sys.stderr)
        return 2

    detok = post(args.base, "/detokenize", {"tokens": args.prompt_ids})
    prompt_text = detok.get("content", "")
    print(f"prompt_ids={args.prompt_ids} detokenized={prompt_text!r}")
    print(f"sm89_ids({len(mine)})={mine}")

    model = args.model
    if model is None:
        try:
            with urllib.request.urlopen(args.base.rstrip("/") + "/v1/models", timeout=30) as r:
                model = json.loads(r.read().decode())["data"][0]["id"]
        except Exception:
            model = "basalt-qwen4"

    results = {}

    chat = None
    last_exc = None
    for path in ("/v1/chat/completions", "/chat/completions"):
        try:
            chat = post(args.base, path, {
                "model": model,
                "messages": [{"role": "user", "content": prompt_text}],
                "temperature": 0,
                "max_tokens": args.max_tokens,
            })
            break
        except Exception as e:  # noqa: BLE001 - try the alternate mount once
            last_exc = e
    if chat is None:
        raise last_exc
    msg = chat["choices"][0]["message"]
    chat_text = msg.get("content") or msg.get("reasoning_content") or ""
    if msg.get("content") is None:
        print("note: Basalt chat returned reasoning_content only (thinking mode); "
              "agreement vs raw SM89 completion is expected to be low by construction")
    chat_ids = post(args.base, "/tokenize", {"content": chat_text})["tokens"]
    results["chat"] = chat_ids
    print(f"basalt chat text={chat_text!r}")
    print(f"basalt chat ids({len(chat_ids)})={chat_ids}")

    try:
        comp = None
        for path in ("/v1/completions", "/completions"):
            try:
                comp = post(args.base, path, {
                    "model": model,
                    "prompt": prompt_text,
                    "temperature": 0,
                    "max_tokens": args.max_tokens,
                })
                break
            except Exception:
                comp = None
        if comp is None:
            raise RuntimeError("no completions endpoint")
        comp_text = comp["choices"][0]["text"]
        comp_ids = post(args.base, "/tokenize", {"content": comp_text})["tokens"]
        results["raw-completions"] = comp_ids
        print(f"basalt raw text={comp_text!r}")
        print(f"basalt raw ids({len(comp_ids)})={comp_ids}")
    except Exception as e:  # raw endpoint optional; chat path is the spec path
        print(f"raw /completions unavailable: {e}", file=sys.stderr)

    for name, theirs in results.items():
        pct, first_diff, n = agreement(mine, theirs)
        print(f"[{name}] agreement={pct:.1f}% over {n} positions, first_diff={first_diff}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
