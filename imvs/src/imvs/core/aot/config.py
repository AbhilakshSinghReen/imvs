"""R50-AOTL inference config.

Values copied from the original configs.pre_ytb_dav + configs.models.r50_aotl
(see tests/golden/config.json for the full dump). Only the fields inference
reads are kept; training-only fields (dropouts, drop-path, freeze settings)
have no effect in eval mode and are omitted.
"""
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class AOTConfig:
    encoder_dim: Tuple[int, ...] = (256, 512, 1024, 1024)  # 4x, 8x, 16x, 16x
    embedding_dim: int = 256
    lstt_num: int = 3
    self_heads: int = 8
    att_heads: int = 8
    # The checkpoint has 10 ID slots + background. Single-object inference
    # only ever uses slot 1, but the layer shapes must match the weights.
    max_obj_num: int = 10
    align_corners: bool = True
    long_term_mem_gap: int = 5
    max_long_edge: float = 480 * 1.3 * 800. / 480.  # 1040, as in tools/aot_service.py
    stride: int = 16
