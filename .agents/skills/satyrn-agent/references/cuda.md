# satyrn-agent: CUDA and native builds

## The flag that gates the toolchain

`devenv.nix` adds the pinned CUDA 12.9 toolchain only when `DS4_CUDA=1`. Its
closure is about 1.5 GiB, and every Linux CI job enters the same shell, so the
default stays CUDA-free. Do not add CUDA to the default shell.

Run CUDA builds and tests through the wrapper that sets the flag:

```bash
tools/ds4-cuda.sh make -C .ds4/tree CUDA_ARCH=sm_86 test-qwen35-cuda-quant
```

## What portable results do not prove

The portable shell and model-free Python suites run everywhere. They do not prove
native inference or live patched-engine parity. Model-free coverage does not prove
live DFlash parity. When a claim needs native or live evidence, run the real
patched-engine suite and name the machine it ran on.

`tests/e2e/README.md` covers scenario-driven model-free E2E and the separate real
patched-engine suite, including how to add live corpus cases and how to review
inline-snapshot files.

See `docs/development.md` for native builds and backend selection.
