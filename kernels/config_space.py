"""Configuration space for kernel auto-tuning."""
from dataclasses import dataclass, asdict

@dataclass
class GEMMConfig:
    tile_m: int = 128
    tile_n: int = 128
    tile_k: int = 32
    workgroup_x: int = 16
    workgroup_y: int = 16
    dtype: str = "fp16"
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @property
    def shared_memory_bytes(self) -> int:
        element_size = 2 if self.dtype in ["fp16", "bf16"] else 4
        return (self.tile_m * self.tile_k + self.tile_k * self.tile_n) * element_size
    
    @property
    def total_threads(self) -> int:
        return self.workgroup_x * self.workgroup_y

@dataclass
class ConvConfig:
    tile_x: int = 64
    tile_y: int = 64
    tile_c: int = 16
    workgroup_x: int = 16
    workgroup_y: int = 16
    algorithm: str = "implicit_gemm"  # direct, winograd, implicit_gemm
    
    def to_dict(self) -> dict:
        return asdict(self)
