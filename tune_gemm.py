#!/usr/bin/env python3
"""
ROCm GEMM Auto-Tuner — Find optimal tile sizes for matrix multiplication.
Generates HIP kernels and benchmarks them across configurations.
"""
import argparse
import itertools
import time
import json
import numpy as np
from kernels.gemm_kernel import GemmKernel
from kernels.config_space import GEMMConfig

def generate_configs(dtype: str) -> list:
    """Generate all tile size configurations to search."""
    tile_m = [64, 128, 256]
    tile_n = [64, 128, 256]
    tile_k = [16, 32, 64]
    wg_x = [8, 16, 32]
    wg_y = [8, 16, 32]
    
    configs = []
    for tm, tn, tk, wx, wy in itertools.product(tile_m, tile_n, tile_k, wg_x, wg_y):
        # Filter invalid configs
        if wx * wy > 1024:
            continue
        if tm % wx != 0 or tn % wy != 0:
            continue
        
        shared_mem = (tm * tk + tk * tn) * (2 if dtype == "fp16" else 4)
        if shared_mem > 65536:
            continue
        
        configs.append(GEMMConfig(
            tile_m=tm, tile_n=tn, tile_k=tk,
            workgroup_x=wx, workgroup_y=wy,
            dtype=dtype,
        ))
    
    return configs

def benchmark_config(kernel: GemmKernel, config: GEMMConfig, size: int, iterations: int) -> dict:
    """Benchmark a single GEMM configuration."""
    # Generate random matrices
    if config.dtype == "fp16":
        a = np.random.randn(size, size).astype(np.float16)
        b = np.random.randn(size, size).astype(np.float16)
    elif config.dtype == "bf16":
        a = np.random.randn(size, size).astype(np.float32)  # BF16 stored as FP32
        b = np.random.randn(size, size).astype(np.float32)
    else:
        a = np.random.randn(size, size).astype(np.float32)
        b = np.random.randn(size, size).astype(np.float32)
    
    # Warmup
    for _ in range(5):
        kernel.run(a, b, config)
    
    # Benchmark
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        kernel.run(a, b, config)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
    
    avg_time = np.mean(times)
    flops = 2 * size ** 3
    tflops = flops / avg_time / 1e12
    
    return {
        "config": config.to_dict(),
        "avg_time_ms": round(avg_time * 1000, 3),
        "tflops": round(tflops, 2),
        "p50_ms": round(np.percentile(times, 50) * 1000, 3),
        "p99_ms": round(np.percentile(times, 99) * 1000, 3),
    }

def main():
    parser = argparse.ArgumentParser(description="ROCm GEMM Auto-Tuner")
    parser.add_argument("--size", type=int, default=4096, help="Matrix size")
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp16")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=str, default="tuning_results.json")
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print(f"  ROCm GEMM Auto-Tuner")
    print(f"  Matrix: {args.size}x{args.size} | dtype: {args.dtype}")
    print(f"{'='*60}\n")
    
    configs = generate_configs(args.dtype)
    print(f"Configurations to test: {len(configs)}\n")
    
    kernel = GemmKernel()
    results = []
    
    for i, config in enumerate(configs):
        result = benchmark_config(kernel, config, args.size, args.iterations)
        results.append(result)
        
        if (i + 1) % 10 == 0:
            best = max(results, key=lambda r: r["tflops"])
            print(f"  [{i+1}/{len(configs)}] Current best: {best['tflops']} TFLOPS")
    
    # Sort by TFLOPS
    results.sort(key=lambda r: r["tflops"], reverse=True)
    
    print(f"\n{'='*60}")
    print(f"  Top {args.top_k} Configurations:")
    print(f"{'='*60}")
    for i, r in enumerate(results[:args.top_k]):
        cfg = r["config"]
        print(f"  #{i+1}: {cfg['tile_m']}x{cfg['tile_n']}x{cfg['tile_k']} "
              f"wg={cfg['workgroup_x']}x{cfg['workgroup_y']} "
              f"→ {r['tflops']} TFLOPS ({r['avg_time_ms']}ms)")
    
    # Save results
    with open(args.output, "w") as f:
        json.dump({"size": args.size, "dtype": args.dtype, "results": results}, f, indent=2)
    print(f"\n✅ Results saved to {args.output}")

if __name__ == "__main__":
    main()
