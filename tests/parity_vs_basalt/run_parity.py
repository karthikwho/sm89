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
import hashlib
import io
import json
import os
import shutil
import statistics
import struct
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


# ---------------- Held-table derivation ----------------
# Basalt pinned placement (scout-verified): with fixed --expert-cache N,
# no adaptive swaps and no elastic KV, held = first n_sized (layer,expert)
# pairs of the frozen expert profile, where n_sized is the longest prefix
# whose cumulative padded blob sizes fit budget = N * align256(max_blob).
# Blob = gate+up+down summed per expert (one slot per expert unit).

def layer_blob_bytes():
    """Per-layer expert blob bytes (gate+up+down) for this pack."""
    try:
        sys.path.insert(0, os.path.expanduser("~/llama.cpp/gguf-py"))
        from gguf import GGUFReader
        rowbytes = {8: (34, 32), 12: (144, 256), 13: (176, 256), 23: (136, 256)}
        types = {}
        for shard in SHARDS:
            r = GGUFReader(shard)
            for t in r.tensors:
                parts = t.name.split(".")
                if len(parts) >= 3 and parts[2] in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
                    types[t.name] = int(str(t.tensor_type))
        blobs = []
        for l in range(40):
            total = 0
            for kind, cols, rows_per_exp in (("ffn_gate_exps", 2048, 512),
                                             ("ffn_up_exps", 2048, 512),
                                             ("ffn_down_exps", 512, 2048)):
                tt = types[f"blk.{l}.{kind}.weight"]
                bb, per = rowbytes[tt]
                total += bb * (cols // per) * rows_per_exp
            blobs.append(total)
        return blobs
    except Exception as e:
        print(f"warning: GGUF blob derivation failed ({e}); using scout-verified table",
              file=sys.stderr)
        return [1835008] * 8 + [1900544] * 32


def parse_profile(path):
    with open(path, "rb") as f:
        data = f.read()
    version, nl, ne, want, n_ranked = struct.unpack_from("<5I", data, 0)
    pairs = []
    off = 20
    for _ in range(n_ranked):
        lay, exp = struct.unpack_from("<HH", data, off)
        off += 4
        pairs.append((lay, exp))
    return {"version": version, "n_layers": nl, "n_expert": ne, "want": want,
            "n_ranked": n_ranked, "pairs": pairs, "sha256": hashlib.sha256(data).hexdigest()}


def derive_held(prof_path, expert_cache_n):
    prof = parse_profile(prof_path)
    blobs = layer_blob_bytes()
    pad = lambda b: (b + 255) // 256 * 256
    slot_bytes = pad(max(blobs))
    budget = expert_cache_n * slot_bytes
    total = 0
    n_sized = 0
    for (lay, exp) in prof["pairs"]:
        sz = pad(blobs[lay])
        if total + sz > budget:
            break
        total += sz
        n_sized += 1
    held = prof["pairs"][:n_sized]
    per_layer = [0] * prof["n_layers"]
    for lay, _ in held:
        per_layer[lay] += 1
    return {"prof": prof, "slot_bytes": slot_bytes, "budget": budget,
            "n_sized": n_sized, "bytes": total, "held": held, "per_layer": per_layer}


def derive_held_cmd(args):
    os.makedirs(GOLDEN, exist_ok=True)
    r = derive_held(args.prof, args.expert_cache)
    out = args.out or os.path.join(GOLDEN, f"held_cache{args.expert_cache}.txt")
    with open(out, "w") as f:
        for lay, exp in r["held"]:
            f.write(f"{lay} {exp}\n")
    per = r["per_layer"]
    print(f"prof {args.prof} sha256={r['prof']['sha256'][:16]} "
          f"nl={r['prof']['n_layers']} ne={r['prof']['n_expert']} ranked={r['prof']['n_ranked']}")
    print(f"--expert-cache {args.expert_cache}: slot_bytes={r['slot_bytes']} "
          f"budget={r['budget']} -> n_sized={r['n_sized']} bytes={r['bytes']} "
          f"({r['bytes']/2**30:.4f} GiB) per-layer min={min(per)} max={max(per)}")
    print(f"held -> {out}")
    print("verify at oracle capture: startup log 'expert cache S slots' / "
          "'token graph hit path: R resident experts' must equal n_sized")
    return 0


# ---------------- Tier A ----------------

def tier_a_capture_basalt(args):
    os.makedirs(GOLDEN, exist_ok=True)
    # Pinned-placement oracle (scout recipe): frozen profile copy + fixed
    # --expert-cache N + adapt off + --spec 0 (T=1 windows, no cross-token
    # coupling) + small context (no elastic KV shrink). Held table derived
    # offline by derive-held must match the startup log slot count.
    cache_n = args.expert_cache
    frozen_prof = os.path.join(GOLDEN, "frozen.prof")
    shutil.copyfile(BASALT_PROF, frozen_prof)
    held = derive_held(frozen_prof, cache_n)
    held_path = os.path.join(GOLDEN, f"held_cache{cache_n}.txt")
    with open(held_path, "w") as f:
        for lay, exp in held["held"]:
            f.write(f"{lay} {exp}\n")
    print(f"predicted n_sized={held['n_sized']} bytes={held['bytes']} "
          f"(prof sha256={held['prof']['sha256'][:16]}) -> {held_path}", file=sys.stderr)
    cmd = args.oracle_cmd or [
        BASALT_BIN, "--serve", "--model", BASALT_PACK,
        "--expert-profile", frozen_prof,
        "--expert-cache", str(cache_n),
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--adapt-every", "0",
        "--route-tail-skip", "3",
        "--spec", "0",
        "--max-context", "16384", "--kv", "q4_0",
        "--prefill", "4096",
        "--vram-reserve-mib", "128",
        "--resident-experts",
        "--reproducible",
        "--dump-routing", os.path.join(GOLDEN, "routing_dump.bin"),
        "--exp", "concur9_logit_hash=1",
    ]
    print("Basalt oracle (REQUIRES GPU-FREE test window):", " ".join(cmd), file=sys.stderr)
    prompt = ",".join(str(i) for i in SPEC_PROMPT)
    t0 = time.time()
    # Interactive drive: wait for READY, then GEN (a one-shot piped
    # GEN+QUIT races the serve loop and captures nothing).
    import queue
    import re
    import threading
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines_q: "queue.Queue[str]" = queue.Queue()

    def reader():
        try:
            for line in proc.stdout:
                lines_q.put(line)
        except Exception:
            pass
        lines_q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    log_lines = []
    ids = []
    try:
        # Phase 1: until READY.
        while True:
            line = lines_q.get(timeout=240)
            if line is None:
                raise RuntimeError("oracle exited before READY")
            log_lines.append(line)
            if line.startswith("READY"):
                break
        proc.stdin.write(f"GEN 140 temperature=0 {prompt}\n")
        proc.stdin.flush()
        # Phase 2: until DONE.
        while True:
            line = lines_q.get(timeout=240)
            if line is None:
                break
            log_lines.append(line)
            s = line.strip()
            if s.startswith("DONE") or len(ids) >= 140:
                break
            if s.startswith("T "):
                ids.append(int(s.split()[1]))
    except Exception as e:
        print(f"oracle drive error: {e!r} (ids so far: {len(ids)})", file=sys.stderr)
    finally:
        try:
            with open(os.path.join(GOLDEN, "spec140.oracle.log"), "w") as f:
                f.writelines(log_lines[-300:])
        except Exception:
            pass
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
        except Exception:
            pass
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.terminate()
    log = "".join(log_lines)
    m = re.search(r"expert cache (\d+) slots", log) or re.search(r"token graph hit path: (\d+) resident experts", log)
    logged = int(m.group(1)) if m else None
    print(f"captured {len(ids)} ids in {time.time()-t0:.1f}s; logged slots={logged} "
          f"predicted={held['n_sized']} match={logged == held['n_sized']}", file=sys.stderr)
    if logged is not None and logged != held["n_sized"]:
        print("WARNING: slot mismatch — held table for this capture is NOT verified; "
              "truncate held file to logged count before SM89 compare", file=sys.stderr)
    out = os.path.join(GOLDEN, "spec140.txt")
    with open(out, "w") as f:
        f.write("\n".join(str(i) for i in ids) + "\n")
    meta = {"cmd": cmd, "n_ids": len(ids), "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "expert_cache": cache_n, "predicted_n_sized": held["n_sized"],
            "logged_slots": logged, "prof_sha256": held["prof"]["sha256"],
            "held_file": os.path.basename(held_path)}
    with open(os.path.join(GOLDEN, "spec140.meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"golden -> {out}")
    return 0 if ids else 1


def sm89_ids(bin_path, max_new, route_tail_skip=None, held_file=None,
             float_acts=False, route_from_pos=None):
    env = dict(os.environ, SM89_THREADS=os.environ.get("SM89_THREADS", "12"))
    if route_tail_skip is not None:
        env["SM89_ROUTE_TAIL_SKIP"] = str(route_tail_skip)
    if held_file is not None:
        env["SM89_ROUTE_HELD_FILE"] = held_file
    if float_acts:
        env["SM89_FLOAT_ACTS"] = "1"
        # Tier-A recipe purity: adaptive pinning / GPU decode attention
        # change expert/KV path mix vs the pinned oracle; keep off here.
        env.setdefault("SM89_ADAPT_PIN", "0")
        env.setdefault("SM89_GPU_ATTN_DECODE", "0")
    if route_from_pos is not None:
        env["SM89_ROUTE_FROM_POS"] = str(route_from_pos)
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
    ids140, wall140 = sm89_ids(args.sm89_bin, 140, args.route_tail_skip, args.held_file,
                               args.float_acts, args.route_from_pos)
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
        _, wall1 = sm89_ids(args.sm89_bin, 1, args.route_tail_skip, args.held_file,
                            args.float_acts, args.route_from_pos)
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
    only = set(args.only.split(",")) if args.only else None
    for probe in probes:
        if only and probe["name"] not in only:
            continue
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


# ---------------- Routing diff ----------------

def routing_diff(args):
    """Compare Basalt binary routing dump vs SM89 text routing dump.

    Basalt records: {int32 layer, int32 k, k int32 ids, k float weights}
    in execution order (serve path weights are unit/zero — ids only).
    SM89 lines: `R pos=P layer=L ids=... wts=...` (dropped shown as -1,
    matching Basalt's post-skip ids). Basalt record segments are grouped
    into positions by layer resets to 0; alignment offset (first Basalt
    position's absolute pos) is auto-detected by best agreement.
    """
    with open(args.basalt_dump, "rb") as f:
        data = f.read()
    records = []  # (layer, [ids])
    off = 0
    while off + 8 <= len(data):
        lay, k = struct.unpack_from("<ii", data, off)
        off += 8
        ids = list(struct.unpack_from(f"<{k}i", data, off)) if k > 0 else []
        off += 4 * k + 4 * k
        records.append((lay, ids))
    # Segment Basalt records into positions (layer sequence resets to 0).
    segments = []
    cur = []
    for lay, ids in records:
        if lay == 0 and cur:
            segments.append(cur)
            cur = []
        cur.append((lay, ids))
    if cur:
        segments.append(cur)
    # SM89 map.
    sm = {}
    with open(args.sm89_dump) as f:
        for line in f:
            if not line.startswith("R pos="):
                continue
            parts = line.split()
            pos = int(parts[1].split("=")[1])
            lay = int(parts[2].split("=")[1])
            idstr = [p for p in parts if p.startswith("ids=")][0][4:]
            sm[(pos, lay)] = [int(x) for x in idstr.split(",")] if idstr else []
    if not segments:
        print("no Basalt records parsed")
        return 1
    best = None
    sm_positions = sorted({p for p, _ in sm})
    for base in sm_positions:
        tot = agree = 0
        first_bad = None
        for s_idx, seg in enumerate(segments):
            pos = base + s_idx
            for lay, bids in seg:
                sids = sm.get((pos, lay))
                if sids is None:
                    continue
                for a, b in zip(bids, sids):
                    tot += 1
                    if a == b:
                        agree += 1
                    elif first_bad is None:
                        first_bad = (pos, lay, bids, sids)
        if best is None or agree > best[0]:
            best = (agree, tot, base, first_bad)
    agree, tot, base, first_bad = best
    print(f"Basalt records={len(records)} segments={len(segments)} "
          f"SM89 positions={sm_positions[:3]}..{sm_positions[-1:] if sm_positions else []}")
    print(f"best alignment: Basalt segment0 = SM89 pos {base}: ids agree {agree}/{tot}")
    if first_bad:
        pos, lay, bids, sids = first_bad
        print(f"first routing diff at pos={pos} layer={lay}:\n  basalt={bids}\n  sm89  ={sids}")
    # Per-position agreement at best alignment (first 3 positions detailed).
    for s_idx, seg in enumerate(segments[:3]):
        pos = base + s_idx
        a = t = 0
        for lay, bids in seg:
            sids = sm.get((pos, lay), [])
            for x, y in zip(bids, sids):
                t += 1
                a += x == y
        print(f"  pos {pos}: {a}/{t} ids agree")
    # LH logit hashes from oracle log, if present.
    logp = os.path.join(GOLDEN, "spec140.oracle.log")
    if os.path.exists(logp):
        with open(logp) as f:
            lhs = [l.strip() for l in f if l.startswith("LH ")]
        print(f"oracle LH lines: {len(lhs)} (first: {lhs[0] if lhs else '-'})")
    return 0 if agree == tot and tot > 0 else 1


def stream_eq(args):
    payload = {"model": "sm89-qwen4",
               "messages": [{"role": "user", "content":
                             "What is the capital of France? Answer in one short sentence."}],
               "temperature": 0, "max_tokens": 64, "enable_thinking": False}
    non = post_json(args.sm89_url + "/v1/chat/completions", payload)
    text_non = extract_text(non)
    req = urllib.request.Request(
        args.sm89_url + "/v1/chat/completions",
        data=json.dumps(dict(payload, stream=True)).encode(),
        headers={"Content-Type": "application/json"})
    text_stream = ""
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
                d = chunk["choices"][0].get("delta") or {}
                text_stream += (d.get("reasoning_content") or "") + (d.get("content") or "")
            except Exception:
                pass
    ok = text_non == text_stream
    print(f"[{'PASS' if ok else 'FAIL'}] stream-eq sm89 self-consistency")
    print(f"  nonstream={text_non!r}\n  stream   ={text_stream!r}")
    golden_path = os.path.join(GOLDEN, "tierb_basalt.json")
    if os.path.exists(golden_path):
        with open(golden_path) as f:
            gold = json.load(f).get("france-off", {}).get("text", "")
        print(f"  vs basalt golden: {'MATCH' if text_non == gold else 'DIFF'} (golden={gold!r})")
        ok = ok and text_non == gold
    return 0 if ok else 1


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
    pc = sub.add_parser("tier-a-capture-basalt")
    pc.add_argument("--oracle-cmd", nargs="+", default=None)
    pc.add_argument("--expert-cache", type=int, default=1129)
    pd = sub.add_parser("derive-held")
    pd.add_argument("--prof", default=BASALT_PROF)
    pd.add_argument("--expert-cache", type=int, default=1129)
    pd.add_argument("--out", default=None)
    p = sub.add_parser("tier-a-sm89")
    p.add_argument("--sm89-bin", default=os.path.join(REPO, "build/test_model"))
    p.add_argument("--speed", action="store_true")
    p.add_argument("--route-tail-skip", type=int, default=None)
    p.add_argument("--held-file", default=None)
    p.add_argument("--float-acts", action="store_true",
                   help="SM89_FLOAT_ACTS=1 (float activations; required for Tier-A identity)")
    p.add_argument("--route-from-pos", default="0",
                   help="SM89_ROUTE_FROM_POS (GEN oracle applies tail-skip from pos 0)")
    p = sub.add_parser("tier-b")
    p.add_argument("--basalt-url", default="http://127.0.0.1:8090")
    p.add_argument("--sm89-url", default="http://127.0.0.1:8092")
    p.add_argument("--vision", action="store_true")
    p.add_argument("--longctx", action="store_true")
    p.add_argument("--only", default=None, help="comma-separated probe names")
    p = sub.add_parser("tier-b-capture-basalt")
    p.add_argument("--basalt-url", default="http://127.0.0.1:8090")
    p.add_argument("--only", default=None, help="comma-separated probe names")
    pr = sub.add_parser("routing-diff")
    pr.add_argument("--basalt-dump", required=True)
    pr.add_argument("--sm89-dump", required=True)
    ps = sub.add_parser("stream-eq")
    ps.add_argument("--sm89-url", default="http://127.0.0.1:8092")
    p = sub.add_parser("speed")
    p.add_argument("--basalt-url", default="http://127.0.0.1:8090")
    p.add_argument("--sm89-bin", default=os.path.join(REPO, "build/test_model"))
    args = ap.parse_args()
    fn = {"tier-a-capture-basalt": tier_a_capture_basalt,
          "derive-held": derive_held_cmd,
          "tier-a-sm89": tier_a_sm89,
          "tier-b": tier_b,
          "tier-b-capture-basalt": tier_b_capture_basalt,
          "routing-diff": routing_diff,
          "stream-eq": stream_eq,
          "speed": speed}[args.cmd]
    sys.exit(fn(args))


if __name__ == "__main__":
    main()
