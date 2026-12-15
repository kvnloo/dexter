"""Optimization switches for one Octave candidate. Defaults reproduce upstream exactly."""

from dataclasses import dataclass, fields

import mlx.core as mx

DTYPES = {"bf16": mx.bfloat16, "fp16": mx.float16, "fp32": mx.float32}


@dataclass(frozen=True)
class Tuning:
    dtype: str = "bf16"
    compile: bool = False          # C1: mx.compile vision blocks and decoder layers
    fused_proj: bool = False       # C2: one matmul for GDN qkv+z+b+a, attention q+k+v, MLP gate+up
    gdn_kernel: str = "serial"     # C3: serial (upstream) | tiled (k/q/v/decay/beta staged per threadgroup)
    quant_bits: int = 0            # C4: 0 = off, 8 or 4 = nn.quantize on the Linear layers
    quant_group: int = 64
    parallel_decode: bool = False  # C5: decode the two JPEGs of a fire concurrently

    @classmethod
    def from_dict(cls, raw: dict) -> "Tuning":
        names = {f.name for f in fields(cls)}
        unknown = set(raw) - names
        if unknown:
            raise ValueError(f"unknown tuning keys {sorted(unknown)}")
        tuning = cls(**raw)
        if tuning.dtype not in DTYPES or tuning.gdn_kernel not in ("serial", "tiled"):
            raise ValueError(f"bad tuning {tuning}")
        if tuning.quant_bits not in (0, 4, 8):
            raise ValueError(f"bad quant bits {tuning.quant_bits}")
        return tuning

    @property
    def mx_dtype(self) -> mx.Dtype:
        return DTYPES[self.dtype]


CURRENT = Tuning()


def set_current(tuning: Tuning) -> None:
    global CURRENT
    CURRENT = tuning
