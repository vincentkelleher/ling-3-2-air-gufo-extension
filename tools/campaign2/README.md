# The campaign-2 measurement loop

Small shell/Python wrappers that every number in `notes/optimization-plan.md` under "Campaign 2" was
taken with. They lived in scratch (`~/ling32-work/campaign`) during the campaign; they are here so a
later session can reproduce a measurement instead of re-inventing it.

They are written for **this box's paths** and assume:

- the devshell container of `~/ling32-work/gufo-src-0381` (Gufo 0.38.1) with `~/ling32-work` on `/work`
  and `~/Models` on `/models`,
- a build tree at `/work/ext-hip-0381` configured from `/work/gufo-src-0381` with
  `GUFO_EXTENSION_DIRS=/work/ext-build-0381` and `BUILD_TESTING=ON`, and the extension repo synced into
  `/work/ext-build-0381`,
- the fixtures `pp2048.txt` (3 381 prefill rows), `p1_real_1.txt`, `llama-greedy` and `venv2` in
  `~/ling32-work`.

| script | what it does |
| --- | --- |
| `pod.sh <script> [args]` | runs `/work/campaign2/<script>` in the devshell; `NOGPU=1` for host-only work; passes `EXTRA_ENV`, `LING3_PREFILL_CHUNK`, `LING3_CHUNK_SIZE`, `LING3_PROMPT_FILE` through |
| `sync.sh` | host-side rsync of the repo into `/work/ext-build-0381` (rsync is not in the devshell) |
| `build.sh` | rebuilds the extension test targets and checks the marker literal, so a stale binary cannot be measured |
| `mkbin.sh <name>` | sync + build + save `forward_test` as `bins/<name>.bin`, for a cross-binary A/B |
| `bench_ab.py` / `ab.sh` | interleaved A/B of two binaries **or one binary with two knob settings** (`--env-a/--env-b`), medians and per-run wins |
| `bench.sh <label>` | one arm: decode at three depths plus pp2048 prefill, from `tools/bench_report.py` |
| `gate.sh` | ctest, golden set, operator suite — the correctness gate |
| `bitident.sh <KNOB> <off>` | a knob's two settings against each other on logits and tokens |
| `xbin_logits.sh <A> <B>` | two binaries on the same prompt, logits compared bit for bit (how a change with no knob proves exactness) |
| `kern_trace.sh <bin> <out>` / `kmd.py` | per-kernel time from `rocprofv3`, and a kernel's VGPR/scratch/LDS from a host binary's embedded code objects |
| `stage.sh` | one prefill pass with `LING3_MOE_TIMING`/`LING3_MLA_TIMING` |
| `bench_compile.sh` | builds the four standalone benches (`gemm_bench`, `expert_gemm_bench`, `mla_bench`, `kda_bench`) so a kernel change cannot silently break them |
| `opgpu_env.sh`, `ppl.sh`, `mtp.sh`, `imgbench.sh`, `fusebisect.sh` | the operator suite / perplexity / MTP / image-prefill / knob-bisection runs |

The container's `${HOME}/.cache/nix` is bind-mounted from `~/ling32-work/nix-cache`. Without it every
`nix develop` re-unpacks the flake's git inputs from github inside a throw-away container, and when the
network stalls the run hangs before the first kernel (seen twice, 10+ minutes of no output). With it
the devshell evaluates in ~13 s and needs no network.

Three traps worth knowing, all hit during the campaign: `set -u` scripts must `unset LING3_PROMPT_FILE`
when it is empty (the harness then tries to open `""`), and the operator suite has to compile the
translation units only — `src/hip/gemm_wmma.hip`, `wmma_iu8.hip` and `wmma_f16.hip` are include-only
headers, so `src/hip/*.hip` does not build; and `bench_ab.py` pinned `LING3_CONTEXT=4096`, which faults a
depth-8192 arm inside `MlaAppendKernel` -- `--context 16384` is required for that depth.
