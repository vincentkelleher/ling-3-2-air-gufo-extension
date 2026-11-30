# Local build and module install (verified 2026-11-25)

Host: Strix Halo (Ryzen AI MAX+ 395, gfx1151), 128 GiB unified memory.

Gufo base: `v0.38.1` (`512920a`), extension API **0.3.58**. The extension also
builds against `v0.36.0` (`4a7d8c6`, API 0.3.42), which was the base until
2026-11-30; that build is still on disk as `runtime/gufo.bak-0360`.

## Toolchain

Builds run in the Nix devshell of the pinned Gufo checkout, inside a
`nixos/nix` container (the same shape the in-tree work on this box uses):

```sh
podman run --rm --security-opt label=disable \
  -e NIX_CONFIG=$'experimental-features = nix-command flakes\nsandbox = false' \
  -v gufo-nix:/nix -v ~/ling32-work:/work -v ~/Models:/models:ro \
  -w /work/gufo-src docker.io/nixos/nix:latest \
  sh -c 'nix develop --accept-flake-config -c <command>'
```

The devshell provides CMake 4.4.4, Ninja 1.13.2, hipcc (ROCm 7.16, clang 24,
TheRock 10.1) and targets `gfx1151`.

## Configure and build

```sh
cmake -S /work/gufo-src -B /work/ext-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=OFF -DENGINE_ENABLE_HIP=ON \
  -DGUFO_EXTENSION_DIRS=/work/ext-build -DGUFO_EXTENSIONS=ling3_air
cmake --build /work/ext-hip --target gufo --parallel 20
```

Result: `/work/ext-hip/gufo` (extension compiled in) and
`/work/ext-hip/sdk` (the extension SDK from the same build).

## Module install into a fresh prefix

```sh
export GUFO_SDK_DIR=/work/ext-hip/sdk GUFO_EXTENSIONS_DIR=/work/ext-store
/work/ext-hip/gufo extension install /work/ext-build --yes --replace-builtin
/work/ext-hip/gufo extension list            # ling3_air 0.1.0 [installed, ready]
/work/ext-hip/gufo diagnose --section extensions --json
```

`--replace-builtin` is needed only because this development binary already has
ling3_air compiled in; a stock Gufo 0.36.0 takes the module with a plain
`install`. Both were checked: the module is built from the extension source by
Gufo itself (CMake configure + Ninja in `.staging`), and the installed module is
what `diagnose` then reports (`source: module:.../gufo-ext-ling3_air.so`).

## Re-validated 2026-11-27 (after the engine and kernel work)

Rebuilt the HIP library and the module from the current tree against Gufo 0.36.0
(extension API 0.3.42) and installed it into a fresh store:

    Installed ling3_air 0.1.0 (/work/ext-build, sha256 fe341482b423)
    diagnose --section extensions --json ->
      "builtExtensions": [{"name": "ling3_air", "version": "0.1.0",
       "source": "module:/work/ext-store2/ling3_air/modules/...so"}]

So the module route still works with the integer-dot kernels, the explicit
stream and the zero-copy engine: `gufo extension install` compiles the
repository, and the installed module is what `diagnose` reports.

## Re-validated on Gufo v0.38.1 (2026-11-30)

Built the extension against the current release, `v0.38.1` (`512920a`,
extension API **0.3.58**), and deployed it: the runtime is now the 0.38.1 binary
with the module built by that same binary, replacing the 0.36.0 pair (kept at
`runtime/gufo.bak-0360`).

**The API grew, it did not change.** Diffing `include/gufo/ext` between the two
releases finds no removed declaration: `registry.hpp` gained
`AddRerankProvider`, and the new surface is additive (`rerank.hpp`,
`safetensors.hpp`, `experimental/expert_stream.hpp`,
`experimental/rocblas_gemm.hpp`, the `families/qwen/*` headers). The extension
compiles unchanged — 16 new 0.3.x revisions, zero source edits.

Two build-harness details worth keeping:

- `version.txt` and the git tag do not decide the binary's version string:
  `GUFO_RELEASE_VERSION` is a cache variable that defaults to `development`.
  Configure with `-DGUFO_RELEASE_VERSION=0.38.1` or `gufo --version` says
  "development (unknown)".
- `tests/models/deepseek_v4_flash/CMakeLists.txt` and
  `tests/models/qwen38_flash_next/CMakeLists.txt` are added unconditionally by
  0.38.1's root `CMakeLists.txt`, so `-DGUFO_EXTENSIONS=ling3_air` fails at
  configure (`declared target gufo_deepseek_v4_flash was not defined`). They are
  wrapped in `if(TARGET ...)` in the build checkout only; no extension source
  changed.

Commands (same shape as above, `BUILD=/work/ext-hip-0381`,
`REPO=/work/ext-build-0381`, Gufo checkout `gufo-src-0381`):

    cmake -S /work/gufo-src-0381 -B /work/ext-hip-0381 -G Ninja \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=ON -DENGINE_ENABLE_HIP=ON \
      -DGUFO_RELEASE_VERSION=0.38.1 \
      -DGUFO_EXTENSION_DIRS=/work/ext-build-0381 -DGUFO_EXTENSIONS=ling3_air
    cmake --build /work/ext-hip-0381 --parallel 20 --target gufo
    # the 12 ling3_air targets also build; ctest needs the model paths:
    LING3_GGUF=.../Ling-3.2-air-Q4_K_M-00001-of-00003.gguf \
    LING3_MMPROJ=.../mmproj-Ling-3.2-air-bf16.gguf \
      ctest --test-dir /work/ext-hip-0381 -R '^ling3_air' --output-on-failure
    GUFO_SDK_DIR=/work/ext-hip-0381/sdk GUFO_EXTENSIONS_DIR=/work/ext-store-0381 \
      /work/ext-hip-0381/gufo extension install /work/ext-build-0381 --yes --replace-builtin

Result: `100% tests passed out of 12` (the vision-preprocess and vision-encoder
fixtures at their default `/work/*.bin` paths, mmproj and model mounted),
`Installed ling3_air 0.1.0 (/work/ext-build-0381, sha256 a497f16a753d)`,
module file `ba47f0cb...so`, `diagnose` reporting `module:/ext/ling3_air/...`
with `extensionApiVersion: 0.3.58`.

Performance is unchanged. Paired A/B on the same fixture and chunk width
(3 381 prefill rows, `LING3_PREFILL_CHUNK=1 LING3_CHUNK_SIZE=1024`, medians of
3, GPU exclusive, interleaved old/new/old/new):

| build | prefill tok/s (median of 6) | decode depth 0 | decode depth 512 |
| --- | --- | --- | --- |
| 0.36.0 forward_test | 830.5, 830.3 | 26.15 | 25.77 |
| 0.38.1 forward_test | 830.7, 829.9 | 26.14 | 25.74 |

and `tg128` 26.07 tok/s on the 0.38.1 binary. Live through llama-swap the
deployed model answers in 5.5 s cold (container start + 74.87 GiB load) and
26.3 tok/s decode on the "Paris" probe, with `/ready` 200.
