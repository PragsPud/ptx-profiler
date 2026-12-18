# PTX Profiler

A fast, zero-dependency, single-file C++17 static profiler for NVIDIA PTX assembly. It parses `.ptx` files from `nvcc`, Triton, Clang, or OpenCL and reports per-kernel compute throughput (including Tensor Core FLOPs), memory traffic across address spaces, register spills, loop bodies, and static Roofline Arithmetic Intensity.

## Features

- **Brace-aware, comment-stripping lexer:** Properly handles C/C++ comments, `.loc`/`.file` debug directives, scope blocks, `.entry` kernels, and `.func` device helpers.
- **Full precision & Tensor Core support:** Separates FP64, FP32/TF32, FP16/BF16 (scalar and packed `x2`), FP8, SFU (`ex2`, `rcp`, `sin`, `sqrt`, `tanh`), and exact `mma`/`wgmma`/`wmma` FLOPs ($2MNK$ per warp or warpgroup) plus `ldmatrix`/`stmatrix`.
- **Memory & spill tracking:** Breaks down byte traffic across Global, Cached/Const (`ld.global.nc`, `ldu`, `ld.const`), Shared (CTA/Cluster), **Local (register spills)**, Generic (unresolved pointers), and `cp.async` transfers.
- **Modern GPU instructions:** Tracks atomics (`atom`/`red`), barriers/fences (`bar`/`mbarrier`/`fence`), warp communications (`shfl`/`vote`/`redux`/`match`), texture/surface ops, and video SIMD.
- **Loop & resource visibility:** Detects backward-branch loop back-edges, counts instructions inside loop bodies, estimates virtual `.reg` pressure, and parses static `.shared`/`.local` allocations.
- **Zero silent drops:** Unrecognized PTX opcodes are reported explicitly under `Unknown Ops` instead of being ignored.
- **Machine-readable output:** Export directly to `--csv` or `--json` for Roofline plotting or CI regression checks.

## Download

Pre-built standalone binaries for **Windows (x64)**, **Linux (x64)**, and **macOS (Apple Silicon + Intel universal)** are published on the [Releases](../../releases) page via GitHub Actions. No Visual Studio or runtime redistributables required.

## Usage

### 1. Generate a `.ptx` file

```bash
# From CUDA
nvcc -ptx -O3 -arch=sm_89 my_kernel.cu -o my_kernel.ptx

```

### 2. Run the profiler

```bash
# Compact Roofline summary table
./ptx_profiler tests/fixtures/sample_kernels.ptx

# Full per-kernel breakdown sorted by FLOPs
./ptx_profiler tests/fixtures/sample_kernels.ptx --detailed --sort flops

# Include device .func routines
./ptx_profiler my_kernel.ptx --include-funcs

# Export for plotting or scripting
./ptx_profiler my_kernel.ptx --csv > profile.csv
./ptx_profiler my_kernel.ptx --json > profile.json

```

### CLI Options

| Flag | Description |
| --- | --- |
| `-d`, `--detailed` | Print per-kernel precision, Tensor Core, memory, virtual register, spill, and loop breakdowns |
| `-f`, `--include-funcs` | Include `.func` device helpers (default: `.entry` kernels only) |
| `--csv` | Output metrics as CSV |
| `--json` | Output metrics as JSON (includes `unknown_ops`) |
| `--sort <key>` | Sort kernels by `flops`, `insts`, `mem`, `ai`, or `spills` |
| `--pause` | Wait for Enter before exiting (useful if double-clicked on Windows) |

## Example Output

Running `./ptx_profiler tests/fixtures/sample_kernels.ptx`:

```text
PTX Target: sm_89 | ISA: 8.4 | Addr: 64-bit | Functions: 3

Kernel Name                     |  Insts |   FLOPs (Tensor  SFU) |    Int |    Bit |   Sync |  GMem B |  SMem B | Spill B |   AI (F/B) | Loops
--------------------------------|--------|-----------------------|--------|--------|--------|---------|---------|---------|------------|------
saxpy_f32                       |     18 |       2 (     0    0) |      5 |      1 |      0 |      12 |       0 |       0 |       0.17 |     0
gemm_mma_f16                    |     17 |     128 (   128    0) |      1 |      1 |      3 |      32 |      40 |       0 |       4.00 |     1
softmax_spill_demo              |     11 |       4 (     0    2) |      0 |      0 |      1 |       8 |       0 |       8 |       0.50 |     0

```

With `--detailed`:

```text
========================================================================
KERNEL: gemm_mma_f16
Bounds: .maxntid 128, 1, 1
  Instructions : 17 (Predicated: 1, Branches: 2, Calls: 0)
  Loops        : 1 back-edges (10 insts inside loop bodies)
  Virtual Regs : ~27 (32-bit equiv), 2 pred | Static Smem: 8192 B | Static Local: 0 B
  FLOPs        : 128 [FP64: 0, FP32/TF32: 0, FP16/BF16: 0, FP8: 0, SFU: 0]
  Tensor Core  : 1 insts (128 FLOPs/thread, 4096 FLOPs/warp-or-warpgroup)
  Other Compute: Int=1, Bit/Cmp=1, Copy/Cvt=5, Sync/Warp=3, Atomic=0, Tex/Surf=0, Async=1
  Memory (B/th): Global(Ld=16, Cached=0, St=16) | Shared(Ld=24, St=16) | Local/Spill(Ld=0, St=0) | Generic(Ld=0, St=0)
  Roofline AI  : 4.000 FLOP/Byte (static 1-iter)

```

## Building & Running Tests Locally

### Linux / macOS

```bash
# Run unit & fixture tests
g++ -O2 -std=c++17 -Wall -Wextra tests/unit_tests.cpp -o run_tests && ./run_tests

# Build optimized binary
g++ -O3 -std=c++17 -Wall -Wextra ptx_profiler.cpp -o ptx_profiler

```

### Windows (MSVC Developer Prompt)

```cmd
cl /nologo /O2 /W4 /EHsc /std:c++17 tests\unit_tests.cpp /Fe:run_tests.exe && run_tests.exe
cl /nologo /O2 /W4 /EHsc /std:c++17 /MT ptx_profiler.cpp /Fe:ptx_profiler.exe

```

## Caveats (Static PTX vs. Runtime Hardware)

* **Virtual ISA vs. SASS:** `ptxas` optimizes PTX heavily (dead-code elimination, instruction fusion, register reuse, and resolving generic pointers). Virtual register counts are an upper-bound proxy; use `nvcc --ptxas-options=-v` for physical register and hardware spill counts.
* **Static 1-iteration estimates:** Non-unrolled loops are flagged under `Loops` and `insts_in_loops`, but static analysis cannot know runtime trip counts, branch divergence, or cache hit rates. Pair this tool with **NVIDIA Nsight Compute (`ncu`)** for dynamic hardware measurements.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
