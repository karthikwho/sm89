# Contributing to SM89

SM89 is a from-scratch inference engine for one specific rig (RTX 4050 Laptop,
`sm_89`, i7-13650HX, Qwen4-35B-A3B). Contributions are welcome — with one
caveat that shapes everything below: **generality is not a goal.** Changes that
add support for other GPUs, other models, or other operating systems will
usually be declined; changes that make SM89 faster or more correct *on the
target rig* are exactly what we want.

## Ground rules

1. **Parity before speed.** Any kernel or routing change must keep greedy
   (temperature 0) token agreement with the reference engine on the parity
   suite. Lossy optimizations (e.g. expert skipping) need their measured
   quality cost recorded in the PR.
2. **Measure, then keep.** Performance claims need before/after numbers from
   the bench tools in `tools/`, run on the target rig, in the PR description.
3. **Small, focused PRs.** One change per PR. No drive-by refactors.
4. **No new dependencies** without discussion. The core is C++20 + CUDA only;
   Python is for tooling/tests.
5. **Sign-off:** append `Signed-off-by: Your Name <email>` (DCO) to commits.

## Development setup

```sh
git clone https://github.com/karthikwho/sm89
cd sm89
make            # builds sm89-inspect + tests (CPU-only phases)
make test       # unit tests (self-contained, no model file needed)
```

Phase 3+ adds CUDA: `make cuda` builds the device kernels (requires the CUDA
toolkit, `sm_89`).

## Tests

- `tests/` — C++ unit tests with synthetic GGUF fixtures (no model download
  needed; CI runs these).
- Parity tests against the reference engine live in `tests/parity/` and need
  a local Qwen4 GGUF; they are run manually and reported in PRs.

## Code style

- C++20, `-Wall -Wextra` clean. Idiomatic, boring code over clever code.
- Kernels: state the data layout and block sizes in a comment at the top.
- Comments explain *why*, not *what*; the spec in `docs/SPEC.md` is the
  authority for design decisions — update it when you change them.

## Reporting bugs

Use the issue templates. For crashes/hangs include: exact command line,
`nvidia-smi` output, and the tail of the server log. For quality regressions
include the prompt, parameters (temperature/top-p), and the reference output.
