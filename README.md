# 🔥 ROCm Kernel Optimizer

AMD ROCm GPU kernel optimization toolkit — automatically tune matrix multiplication, convolution, and reduction kernels for maximum throughput on MI250X/MI300X accelerators.

## Features

- **Auto-Tuning**: Exhaustive search over tile sizes, workgroup configs, and memory layouts
- **Matrix GEMM**: Optimized SGEMM/DGEMM/HGEMM with shared memory tiling
- **Convolution**: Winograd, implicit GEMM, and direct convolution kernels
- **Reduction**: Parallel reduction with warp-level primitives
- **Profiling**: Integrated ROCm profiler (rocprof) analysis
- **Benchmark Suite**: Compare against rocBLAS, MIOpen baselines

## Supported Hardware

| GPU | Architecture | Memory | Peak FP32 |
|-----|-------------|--------|-----------|
| MI250X | CDNA2 | 128GB HBM2e | 47.9 TFLOPS |
| MI300X | CDNA3 | 192GB HBM3 | 163.4 TFLOPS |
| RX 7900 XTX | RDNA3 | 24GB GDDR6 | 61.4 TFLOPS |

## Quick Start

```bash
pip install -r requirements.txt

# Auto-tune matrix multiplication
python tune_gemm.py --size 4096 --dtype fp16 --iterations 100

# Benchmark all kernels
python benchmark_all.py --output report.html

# Profile a specific kernel
python profile_kernel.py --kernel conv2d --batch 32
```

## Example Output

```
=== GEMM Auto-Tuning (4096x4096, FP16) ===
Tile Size  | Workgroup | Shared Mem | TFLOPS | Bandwidth
-----------|-----------|------------|--------|----------
64x64x32   | 16x16     | 64KB       | 42.3   | 892 GB/s
128x128x32 | 16x16     | 128KB      | 45.1   | 945 GB/s
256x128x16 | 32x8      | 96KB       | 47.2   | 989 GB/s  ← BEST
128x256x16 | 8x32      | 96KB       | 46.8   | 981 GB/s
```

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Config      │────▶│  Kernel      │────▶│  Profiler    │
│  Generator   │     │  Compiler    │     │  (rocprof)   │
└──────────────┘     └──────────────┘     └──────┬──────┘
                                                  │
┌──────────────┐     ┌──────────────┐            │
│  Report      │◀────│  Auto-Tuner  │◀───────────┘
│  Generator   │     │  (Grid Search)│
└──────────────┘     └──────────────┘
```

## License

MIT
