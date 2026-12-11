#!/usr/bin/env python3
"""SM89 vs Basalt-Ada parity harness (the 75% milestone gate).

Tier A (raw token ids, the only like-for-like comparison):
  Basalt has no /v1/completions; its stdin oracle does greedy raw-id
  generation: `bin/basalt --serve ...` then `GEN 140 temperature=0 <ids>`
  -> `T <id>` lines. SM89 side is `test_model` with the same prompt ids.
  Basalt oracle needs the GPU -> capture goldens only in an approved
  test window (daily Basalt stopped). Compare mode is GPU-optional.

Tier B (HTTP chat): same /v1/chat/completions temp=0 payloads to both
servers, text compared exactly (reasoning_content + content). Known by
construction to diverge until SM89's server replicates Basalt's chat
template behavior (effort sentence, thinking modes, vision) — the
harness reports it honestly per-probe instead of hiding it.

Speed: Basalt timings.predicted_per_second (x3 median, idle-checked);
SM89 spec-prompt 140-token wall-time diff.

Usage:
  run_parity.py tier-a-capture-basalt [--oracle-cmd ...]
  run_parity.py tier-a-sm89 [--sm89-bin build/test_model] [--speed]
  run_parity.py tier-b [--basalt-url http://127.0.0.1:8090]
                      [--sm89-url http://127.0.0.1:8092] [--vision] [--longctx]
  run_parity.py speed [--basalt-url ...] [--sm89-bin ...]

SM89_THREADS defaults to 12 (P-cores x HT on the 13650HX). SM89_GPU and
other env are inherited by the SM89 subprocess.
"""
import argparse
import base64
import io
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
GOLDEN = os.path.join(HERE, "golden")
SPEC_PROMPT = [9707, 187, 319, 13563]
SHARDS = [
    os.path.expanduser("~/models/Qwen4-35B-A3B/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"),
    os.path.expanduser("~/models/Qwen4-35B-A3B/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf"),
]
BASALT_BIN = os.path.expanduser("~/engines/basalt-ada/bin/basalt")
BASALT_PACK = os.path.expanduser("~/engines/basalt-ada/models/Qwen4-35B-A3B-UD-Q4_K_S.basalt")
BASALT_PROF = os.path.expanduser("~/engines/basalt-ada/models/qwen4-coding.prof")


def post_json(url, payload, timeout=1200):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


# ---------------- Tier A ----------------

def tier_a_capture_basalt(args):
    os.makedirs(GOLDEN, exist_ok=True)
    # Pinned-placement oracle (scout protocol): --spec 0 gives T=1 windows
    # (no cross-token window coupling), adapt-swaps 0 freezes placement.
    # Daily config is --spec 8 + adaptive swaps; matching THAT frozen
    # realization additionally requires Basalt's exact held table (see
    # README) — this pinned capture is the achievable like-for-like target.
    cmd = args.oracle_cmd or [
        BASALT_BIN, "--serve", "--model", BASALT_PACK,
        "--spec", "0", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
        "--max-context", "262144", "--kv", "q4_0",
        "--prefill", "4096", "--route-tail-skip", "3",
        "--expert-profile-save", BASALT_PROF,
        "--vram-reserve-mib", "128", "--ram-reserve-mib", "512",
    ]
    print("Basalt oracle (REQUIRES GPU-FREE test window):", " ".join(cmd), file=sys.stderr)
    prompt = ",".join(str(i) for i in SPEC_PROMPT)
    inp = f"GEN 140 temperature=0 {prompt}\nQUIT\n"
    t0 = time.time()
    p = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=1800)
    ids = []
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.startswith("T "):
            ids.append(int(line.split()[1]))
    print(f"captured {len(ids)} ids in {time.time()-t0:.1f}s", file=sys.stderr)
    out = os.path.join(GOLDEN, "spec140.txt")
    with open(out, "w") as f:
        f.write("\n".join(str(i) for i in ids) + "\n")
    meta = {"cmd": cmd, "n_ids": len(ids), "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    with open(os.path.join(GOLDEN, "spec140.meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"golden -> {out}")
    return 0 if ids else 1


def sm89_ids(bin_path, max_new):
    env = dict(os.environ, SM89_THREADS=os.environ.get("SM89_THREADS", "12"))
    cmd = [bin_path, SHARDS[0], SHARDS[1]] + [str(i) for i in SPEC_PROMPT] + [str(max_new)]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env=env)
    wall = time.time() - t0
    ids = []
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.isdigit():
            ids.append(int(line))
    return ids, wall


def tier_a_sm89(args):
    golden_path = os.path.join(GOLDEN, "spec140.txt")
    ids140, wall140 = sm89_ids(args.sm89_bin, 140)
    print(f"SM89 generated {len(ids140)} ids, wall {wall140:.1f}s")
    rc = 0
    if os.path.exists(golden_path):
        with open(golden_path) as f:
            golden = [int(x) for x in f.read().split() if x.strip()]
        n = min(len(golden), len(ids140))
        first_diff = next((i for i in range(n) if golden[i] != ids140[i]), None)
        agree = sum(1 for i in range(n) if golden[i] == ids140[i])
        print(f"vs golden: {agree}/{n} tokens agree"
              + ("" if first_diff is None else f", first diff at index {first_diff} "
                 f"(golden {golden[first_diff]} vs sm89 {ids140[first_diff]})"))
        rc = 0 if first_diff is None and len(ids140) == len(golden) else 1
    else:
        print(f"NO GOLDEN at {golden_path} — run tier-a-capture-basalt in a GPU test window first")
        rc = 2
    if args.speed:
        _, wall1 = sm89_ids(args.sm89_bin, 1)
        rate = 139 / max(wall140 - wall1, 1e-9)
        print(f"SM89 spec decode: {rate:.1f} tok/s (139 tok / {wall140 - wall1:.1f}s diff)")
    return rc


# ---------------- Tier B ----------------

def make_vision_png_b64():
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (1920, 1080), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 959, 539], fill=(255, 0, 0))          # red top-left quadrant
    d.ellipse([1200, 340, 1600, 740], fill=(0, 0, 255))      # blue circle centre-right
    d.text((40, 1000), "SM89 1080P", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def extract_text(resp):
    try:
        m = resp["choices"][0]["message"]
    except Exception:
        return f"<unparseable: {json.dumps(resp)[:200]}>"
    return (m.get("reasoning_content") or "") + (m.get("content") or "")


def tier_b_capture_basalt(args):
    with open(os.path.join(HERE, "probes.json")) as f:
        probes = json.load(f)["probes"]
    only = set(args.only.split(",")) if args.only else None
    out = {}
    for probe in probes:
        if only and probe["name"] not in only:
            continue
        if probe.get("vision"):
            print(f"[skip] {probe['name']}: vision capture needs --vision payload generation; "
                  f"use tier-b --vision against a live Basalt instead")
            continue
        payload = dict(probe["payload"], model="basalt-qwen4")
        t0 = time.time()
        r = post_json(args.basalt_url + "/v1/chat/completions", payload)
        print(f"captured {probe['name']} in {time.time()-t0:.1f}s "
              f"usage={r.get('usage')} timings_pps={(r.get('timings') or {}).get('predicted_per_second')}")
        out[probe["name"]] = {"text": extract_text(r), "usage": r.get("usage"),
                              "timings": r.get("timings")}
    path = os.path.join(GOLDEN, "tierb_basalt.json")
    os.makedirs(GOLDEN, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"golden -> {path}")
    return 0


def tier_b(args):
    with open(os.path.join(HERE, "probes.json")) as f:
        probes = json.load(f)["probes"]
    results = {}
    for probe in probes:
        name = probe["name"]
        payload = dict(probe["payload"])
        if probe.get("vision"):
            if not args.vision:
                print(f"[skip] {name}: pass --vision to include")
                continue
            url = "data:image/png;base64," + make_vision_png_b64()
            payload = json.loads(json.dumps(payload).replace("__VISION_DATA_URL__", url))
        outs = {}
        for label, base, model in (("basalt", args.basalt_url, "basalt-qwen4"),
                                   ("sm89", args.sm89_url, "sm89-qwen4")):
            p = dict(payload, model=model)
            try:
                outs[label] = post_json(base + "/v1/chat/completions", p)
            except Exception as e:
                outs[label] = {"error": str(e)}
        tb, ts = extract_text(outs["basalt"]), extract_text(outs["sm89"])
        ok = tb == ts
        results[name] = ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name} "
              f"(basalt {len(tb)} chars, sm89 {len(ts)} chars)")
        if not ok:
            print(f"  basalt: {tb[:160]!r}")
            print(f"  sm89:   {ts[:160]!r}")
        ub, us = outs["basalt"].get("usage"), outs["sm89"].get("usage")
        if ub or us:
            print(f"  usage basalt={ub} sm89={us}")
    if args.longctx:
        results["longctx-182k"] = longctx_probe(args)
    npass = sum(1 for v in results.values() if v)
    print(f"Tier B: {npass}/{len(results)} probes token-identical")
    return 0 if npass == len(results) and results else 1


def longctx_probe(args):
    # Deterministic filler with canaries at ~10%/50%/90% depth. Token count
    # is calibrated against Basalt /tokenize so prompt_tokens lands in
    # [181000, 183000] (recorded against the capture-time KV ceiling:
    # fresh ceiling was 219392; aged states wall at ~174K — treat a
    # refusal at capture time as environment state, not divergence).
    lines = []
    for i in range(200):
        lines.append(f"Line {i:06d}: the archive note describes river gauges, "
                     f"harbor schedules, and quarterly inventory counts for depot {i % 37}.")
    block = "\n".join(lines) + "\n"
    canaries = {0.10: "CANARY-ALPHA-7391", 0.50: "CANARY-BRAVO-2058", 0.90: "CANARY-CHARLIE-8842"}

    def build(reps):
        text = block * reps
        for frac, can in canaries.items():
            pos = int(len(text) * frac)
            text = text[:pos] + f"\n{can}: verified marker line for parity probe.\n" + text[pos:]
        return text

    def tok_count(text):
        r = post_json(args.basalt_url + "/tokenize", {"content": text}, timeout=600)
        toks = r.get("tokens") or r.get("input_ids") or r.get("ids") or []
        return len(toks)

    reps = 200
    cnt = tok_count(build(reps))
    if cnt > 0:
        reps = max(1, round(reps * 182000 / cnt))
    text = build(reps)
    print(f"longctx: reps={reps} basalt tokenize count={tok_count(text)}")
    outs = {}
    for label, base, model in (("basalt", args.basalt_url, "basalt-qwen4"),
                               ("sm89", args.sm89_url, "sm89-qwen4")):
        try:
            outs[label] = post_json(base + "/v1/chat/completions", {
                "model": model,
                "messages": [{"role": "user", "content":
                              text + "\nQuestion: Reproduce the three lines containing CANARY "
                                     "exactly, in order, and nothing else."}],
                "temperature": 0, "enable_thinking": False, "max_tokens": 128})
        except Exception as e:
            outs[label] = {"error": str(e)}
    tb, ts = extract_text(outs["basalt"]), extract_text(outs["sm89"])
    ok = tb == ts and "CANARY-ALPHA" in tb
    print(f"[{'PASS' if ok else 'FAIL'}] longctx-182k basalt={tb[:120]!r} sm89={ts[:120]!r}")
    return ok


# ---------------- Speed ----------------

def speed(args):
    try:
        st = get_json(args.basalt_url + "/v1/status")
        inflight = st.get("activity", {}).get("in_flight", "?")
    except Exception as e:
        inflight = f"unknown ({e})"
    print(f"Basalt in_flight={inflight} (must be 0 for valid timing)")
    rates = []
    for _ in range(3):
        r = post_json(args.basalt_url + "/v1/chat/completions", {
            "model": "basalt-qwen4",
            "messages": [{"role": "user", "content":
                          "Write a detailed explanation of photosynthesis, about 600 words."}],
            "temperature": 0, "enable_thinking": False, "max_tokens": 512})
        t = r.get("timings") or {}
        print(f"  basalt timings: predicted_per_second={t.get('predicted_per_second')} "
              f"cache_n={t.get('cache_n')} predicted_n={t.get('predicted_n')}")
        if t.get("predicted_per_second"):
            rates.append(float(t["predicted_per_second"]))
    if rates:
        print(f"Basalt decode median: {statistics.median(rates):.1f} tok/s")
    _, wall140 = sm89_ids(args.sm89_bin, 140)
    _, wall1 = sm89_ids(args.sm89_bin, 1)
    print(f"SM89 spec decode: {139 / max(wall140 - wall1, 1e-9):.1f} tok/s "
          f"(wall140={wall140:.1f}s wall1={wall1:.1f}s)")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tier-a-capture-basalt").add_argument("--oracle-cmd", nargs="+", default=None)
    p = sub.add_parser("tier-a-sm89")
    p.add_argument("--sm89-bin", default=os.path.join(REPO, "build/test_model"))
    p.add_argument("--speed", action="store_true")
    p = sub.add_parser("tier-b")
    p.add_argument("--basalt-url", default="http://127.0.0.1:8090")
    p.add_argument("--sm89-url", default="http://127.0.0.1:8092")
    p.add_argument("--vision", action="store_true")
    p.add_argument("--longctx", action="store_true")
    p = sub.add_parser("tier-b-capture-basalt")
    p.add_argument("--basalt-url", default="http://127.0.0.1:8090")
    p.add_argument("--only", default=None, help="comma-separated probe names")
    p = sub.add_parser("speed")
    p.add_argument("--basalt-url", default="http://127.0.0.1:8090")
    p.add_argument("--sm89-bin", default=os.path.join(REPO, "build/test_model"))
    args = ap.parse_args()
    fn = {"tier-a-capture-basalt": tier_a_capture_basalt,
          "tier-a-sm89": tier_a_sm89,
          "tier-b": tier_b,
          "tier-b-capture-basalt": tier_b_capture_basalt,
          "speed": speed}[args.cmd]
    sys.exit(fn(args))


if __name__ == "__main__":
    main()
