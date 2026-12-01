# XPU Component Acceptance Test Scopes

This directory defines component-specific UT (`ut.yml`) and E2E (`config.yaml`) acceptance scopes for Intel XPU stack upgrades, sized so each component completes within 6 hours on a single Intel Arc Pro B60 GPU (`ZE_AFFINITY_MASK=0`).

## Components and Wall-Clock Budget (1 B60 GPU)

| Component | Directory | Focus (Functional + Performance) | UT Files (Cases) | E2E Models (inf / train) | E2E Cases (acc + perf) | Measured 1-B60 Time |
|---|---|---|---:|---:|---:|---:|
| oneDNN | `onednn/` | Eager + Inductor Conv1d/2d/3d, Deconv, grouped/depthwise/dilated conv, GEMM/BMM/Linear, FP8 `_scaled_mm`, INT8 `_int_mm`, INT4 WoQ GEMM, LSTM, SDPA, `mkldnn` post-op fusions, AOTInductor `extern_kernels` | 12 (6,944) | 59 / 49 | 216 | ~4.5h (UT 1.0h + E2E 3.5h) |
| Triton-XPU | `triton-xpu/` | `@triton.jit` kernels, heuristics, syntax, wrapper, helpers, kernel benchmark/autotune, FlexAttention & FlexDecoding `tl.dot` templates, regional Inductor, Inductor XPU codegen & OpInfo | 12 (3,823) | 47 / 36 | 166 | ~5.0h (UT 2.6h + E2E 2.4h) |
| Driver | `driver/` | Level-Zero UMD/KMD runtime, streams, events, caching & pinned host allocators, DMA copy, IGC SPIR-V JIT & AOT binary execution, PTI/`ze_tracer` hardware kernel profiling | 19 (1,478) | 39 / 29 | 136 | ~3.5h (UT 1.5h + E2E 2.0h) |
| oneAPI | `oneapi/` | DPC++ AOTInductor packaging & ABI runtime, `libsycl`/`libur` ATen SYCL native kernels (ops, ufuncs, reductions, sort/topk, fused optim, autograd), oneMKL (BLAS/LAPACK/FFT), SYCL-TLA FlashAttention | 13 (27,874) | 37 / 30 | 134 | ~4.2h (UT 2.1h + E2E 2.1h) |
| OMIX | `omix/` | Deduplicated union of `driver` + `oneapi` (`driver` UMD/IGC/PTI + `oneapi` DPC++/SYCL/UR/oneMKL/SYCL-TLA) | 31 (28,935) | 49 / 38 | 174 | ~5.2h (UT 2.6h + E2E 2.6h) |

## Deduplication Rules

1. **CPU test classes excluded**: Inductor, AOT, pattern-matcher, NN, and autograd UT entries use `select` in `ut.yml` to run only XPU/GPU test classes (`TestInductorOpInfoXPU`, `GPUTests`, `AOTInductorTestABICompatibleGpu`, `TestAOTInductorPackage_xpu`, `TestPatternMatcherGenericXPU`, `TestNNDeviceTypeXPU`, `TestAutogradDeviceTypeXPU`).
2. **Duplicate wrappers and reference sweeps removed**:
   - `test_aot_inductor.py` runs `AOTInductorTestABICompatibleGpu` without repeating the identical 408 cases under `AOTInductorTestDualWrapper`.
   - `test_ops_xpu.py` runs `test_compare_cpu`, `test_out_`, `test_noncontiguous_samples`, and `test_backward`, omitting slow pure-Python `_refs` decomposition (`test_python_ref`) and meta-only `TestFakeTensorXPU` checks.
   - `test_unary_ufuncs_xpu.py` and `test_binary_ufuncs_xpu.py` filter out duplicate `__refs_` aliases and emulated `float64`/`complex128` sweeps.
   - `test_torchinductor_opinfo.py` covers `float16`, `int32`, `bool`, and `nextafter` on XPU without repeating `float64`/`int64` sweeps.
3. **Architecture-deduplicated E2E models**: Every model is selected from `.ci/benchmarks/p0/config.yaml` (inference `bfloat16`, training `amp_fp16`, `accuracy` + `performance`), keeping one representative per distinct operator/graph pattern instead of running redundant architecture clones (such as multiple ResNet, BERT, BART, DeiT, GNN, or SAM variants).
4. **Cross-component deduplication for OMIX**: `omix/ut.yml` and `omix/config.yaml` are the exact deduplicated union of `driver` and `oneapi`, saving ~2.5 hours of duplicate AOT UT and shared E2E runs on 1 B60 GPU.

## Usage

### Unit Tests

```bash
python .ci/benchmarks/p0/run_ut.py \
  --config .ci/benchmarks/acceptance/<component>/ut.yml \
  --pytorch-root /path/to/pytorch \
  --xpu-ops-root /path/to/torch-xpu-ops \
  --output-dir ./ut_log/junit
```

Inspect the expanded pytest commands without executing tests:

```bash
python .ci/benchmarks/p0/run_ut.py \
  --config .ci/benchmarks/acceptance/<component>/ut.yml \
  --pytorch-root /path/to/pytorch \
  --dry-run
```

### E2E Benchmarks (`accuracy` + `performance`)

From the PyTorch checkout with `.github/scripts/run_benchmarks/` staged as `./run_e2e` and `.ci/benchmarks/` staged under `./benchmarks/dynamo/`:

```bash
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python -m run_e2e \
  --task-file ./benchmarks/dynamo/acceptance/<component>/config.yaml \
  --suite huggingface,timm_models,torchbench \
  --scenario accuracy,performance
```
