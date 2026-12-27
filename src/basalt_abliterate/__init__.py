"""In-place, reversible Rank-2 abliteration patcher for DeepSeek-V4.1-Flash-1214 .basalt packs."""
from __future__ import annotations

__version__ = "1.0.0"

from .codecs import SUPPORTED_TYPES, dequantize_tensor, quantize_tensor
from .container import BasaltPack, open_pack
from .patcher import (
    InspectReport,
    PatchResult,
    RestoreResult,
    SelfTestReport,
    apply_patch,
    default_edit_path,
    inspect_pack,
    restore_patch,
    selftest_pack,
)

__all__ = [
    "__version__",
    "SUPPORTED_TYPES",
    "BasaltPack",
    "InspectReport",
    "PatchResult",
    "RestoreResult",
    "SelfTestReport",
    "apply_patch",
    "default_edit_path",
    "dequantize_tensor",
    "inspect_pack",
    "open_pack",
    "quantize_tensor",
    "restore_patch",
    "selftest_pack",
]
