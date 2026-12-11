#!/usr/bin/env python3
"""Minimal GGUF header inspector: metadata + tensor directory (names/types/shapes).

Phase 0 tool for SM89: proves we can parse the model file format ourselves.
Tensor *data* is not read. Usage: gguf_dump.py <file.gguf> [--max-tensors N]
"""
import struct
import sys
from collections import Counter

TYPES = {
    0: ("u8", "<B"), 1: ("i8", "<b"), 2: ("u16", "<H"), 3: ("i16", "<h"),
    4: ("u32", "<I"), 5: ("i32", "<i"), 6: ("f32", "<f"), 7: ("bool", "<B"),
    8: ("str", None), 9: ("array", None), 10: ("u64", "<Q"), 11: ("i64", "<q"),
    12: ("f64", "<d"),
}
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 30: "BF16", 31: "Q4_K_R", 32: "IQ4_NL",
}


def read_str(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def read_value(f, t: int):
    if t == 8:
        return read_str(f)
    if t == 9:
        (et,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        return [read_value(f, et) for _ in range(n)]
    fmt = TYPES[t][1]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def main() -> int:
    path = sys.argv[1]
    max_show = 15
    if "--max-tensors" in sys.argv:
        max_show = int(sys.argv[sys.argv.index("--max-tensors") + 1])
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"bad magic {magic!r}"
        (version,) = struct.unpack("<I", f.read(4))
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        print(f"file: {path}")
        print(f"gguf_version={version} tensors={n_tensors} metadata_kv={n_kv}")
        meta = {}
        for _ in range(n_kv):
            key = read_str(f)
            (t,) = struct.unpack("<I", f.read(4))
            meta[key] = read_value(f, t)
        for key in ("general.architecture", "general.name", "general.file_type",
                    "general.alignment", "qwen2.block_count", "qwen2.expert_count"):
            if key in meta:
                v = meta[key]
                print(f"{key} = {str(v)[:80]}")
        types = Counter()
        for i in range(n_tensors):
            name = read_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            (tt,) = struct.unpack("<I", f.read(4))
            (off,) = struct.unpack("<Q", f.read(8))
            types[GGML_TYPES.get(tt, f"type{tt}")] += 1
            if i < max_show:
                print(f"  tensor[{i}] {name} dims={dims} type={GGML_TYPES.get(tt, tt)} off={off}")
        if n_tensors > max_show:
            print(f"  ... ({n_tensors - max_show} more)")
        print("tensor type histogram:", dict(types.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
