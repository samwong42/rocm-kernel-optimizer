"""GEMM kernel — Matrix multiplication with configurable tile sizes."""
import numpy as np
from .config_space import GEMMConfig

class GemmKernel:
    """GPU kernel for matrix multiplication (C = A @ B).
    
    Uses shared memory tiling for optimal memory bandwidth.
    Falls back to NumPy if no GPU available.
    """
    
    def __init__(self):
        self.use_gpu = self._check_gpu()
    
    def _check_gpu(self) -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
    
    def run(self, a: np.ndarray, b: np.ndarray, config: GEMMConfig) -> np.ndarray:
        if self.use_gpu:
            return self._run_gpu(a, b, config)
        return self._run_cpu(a, b, config)
    
    def _run_gpu(self, a: np.ndarray, b: np.ndarray, config: GEMMConfig) -> np.ndarray:
        import torch
        device = torch.device("cuda")
        
        a_t = torch.from_numpy(a).to(device)
        b_t = torch.from_numpy(b).to(device)
        
        # In real implementation, this would launch custom HIP kernel
        # For now, use torch.mm as placeholder
        c_t = torch.mm(a_t, b_t)
        torch.cuda.synchronize()
        
        return c_t.cpu().numpy()
    
    def _run_cpu(self, a: np.ndarray, b: np.ndarray, config: GEMMConfig) -> np.ndarray:
        # Tiled matrix multiplication on CPU (simulation)
        m, k = a.shape
        k2, n = b.shape
        c = np.zeros((m, n), dtype=a.dtype)
        
        for i in range(0, m, config.tile_m):
            for j in range(0, n, config.tile_n):
                for p in range(0, k, config.tile_k):
                    i_end = min(i + config.tile_m, m)
                    j_end = min(j + config.tile_n, n)
                    p_end = min(p + config.tile_k, k)
                    c[i:i_end, j:j_end] += a[i:i_end, p:p_end] @ b[p:p_end, j:j_end]
        
        return c
    
    def generate_hip_source(self, config: GEMMConfig) -> str:
        """Generate HIP kernel source code for the given configuration."""
        return f"""
#include <hip/hip_runtime.h>

// GEMM kernel — Tile: {config.tile_m}x{config.tile_n}x{config.tile_k}
// Workgroup: {config.workgroup_x}x{config.workgroup_y}
// dtype: {config.dtype}

#define TILE_M {config.tile_m}
#define TILE_N {config.tile_n}
#define TILE_K {config.tile_k}
#define WG_X {config.workgroup_x}
#define WG_Y {config.workgroup_y}

__global__ void gemm_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
) {{
    __shared__ float As[TILE_M][TILE_K];
    __shared__ float Bs[TILE_K][TILE_N];
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x * TILE_N;
    int by = blockIdx.y * TILE_M;
    
    float sum = 0.0f;
    
    for (int t = 0; t < K; t += TILE_K) {{
        // Load tiles into shared memory
        if (by + ty < M && t + tx < K)
            As[ty][tx] = A[(by + ty) * K + t + tx];
        else
            As[ty][tx] = 0.0f;
        
        if (t + ty < K && bx + tx < N)
            Bs[ty][tx] = B[(t + ty) * N + bx + tx];
        else
            Bs[ty][tx] = 0.0f;
        
        __syncthreads();
        
        // Compute partial dot product
        for (int k = 0; k < TILE_K; k++)
            sum += As[ty][k] * Bs[k][tx];
        
        __syncthreads();
    }}
    
    // Write result
    if (by + ty < M && bx + tx < N)
        C[(by + ty) * N + bx + tx] = sum;
}}
"""
