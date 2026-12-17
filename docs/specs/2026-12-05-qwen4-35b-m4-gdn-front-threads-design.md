# Qwen4 M4 Max GDN front thread-count design

## Intent

Adopt the measured GDN front thread count only if its small end-to-end effect is
consistent in production. This is a host-geometry change, not a new kernel.

**Status:** Accepted and promoted on M4 Max as patch 0054. Numerical and dispatch gates passed; seven-pair ABBA passed at both contexts. The final current-HEAD llama.cpp comparison won 7/7 at 2048 with a +4.77% median and 5/7 at 8192, which remains mixed with no superiority claim. Full evidence is in `$E/performance/gdn-front-threads/VALIDATION.md`.

The shared verify entry point uses the same GDN front accessor. Its arithmetic and
existing exact tests are unchanged; performance claims remain limited to the
measured decode path.

## Evidence and approaches

At 2048 tokens, two fresh timeline runs per arm produced these median encoder
times:

- 128 threads: 646.71 µs;
- current 256 threads: 424.21 µs;
- 512 threads: 380.75 µs;
- 1024 threads: 382.01 µs.

The recurrent scan NSG=1/2/4/8 remained approximately 310–312 µs and is not
changed. The front candidate is 512. The alternative is to retain 256 if the
production gate fails. No new shader or arithmetic is introduced.

## Selected design

Change only the no-override M4 Max GDN front default from 256 to 512.
`DS4_QWEN4_GDN_FRONT_THREADS` retains explicit 256 rollback and all other values.
The existing `ds4_gpu_env_u64(name, default, 96,1024)` fallback/clamp and dispatch
`/32*32` rounding remain unchanged; a below-minimum value intentionally falls
back to the device default. M5 and other devices keep their current defaults. The existing independent
GDN front tests and full native suite must pass unchanged.

Add a test-first accessor/assertion only if needed to distinguish the default
from an ignored environment variable. Actual timeline records must show `n_dispatch=1`, `tg=16x1x1`, and 512 threads
in the candidate or 256 in rollback, with the unchanged kernel name.

## Numerical gate

The shader and operation order are unchanged. Run existing independent GDN
kernel tests and a fixed full-model comparison. Require identical token IDs, all
248,320 logits byte-identical, argmax 4105, KL 0, and maximum difference 0.

## Performance gate

Because the measured kernel improvement is about 43 µs/token, the end-to-end
effect is expected to be below the 1% bar used for new arithmetic kernels. Before
production measurement, this host-only small-change gate is explicitly set to:

- at least 0.2% median improvement at each of 2048 and 8192;
- at least 6/7 candidate wins at each context in seven fresh-process ABBA pairs;
- no discarded outliers and `gen_steady_tps` as authority.

If either context misses, keep 256. After adoption, run fresh llama.cpp pairs;
claim a robust 2048 win only if the final pair distribution supports it. Complete
all standard gates, ds4-eval/regrade, reviews, and draft-PR evidence. Preserve the
approved parity policy and external-MTP limitation.
