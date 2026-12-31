"""In-place, reversible low-rank abliteration patcher for .basalt model packs."""
from __future__ import annotations

__version__ = "1.1.0"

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
from .registry import ModelProfile, get_profile, list_profiles, match_profile

__all__ = [
    "__version__",
    "SUPPORTED_TYPES",
    "BasaltPack",
    "InspectReport",
    "ModelProfile",
    "PatchResult",
    "RestoreResult",
    "SelfTestReport",
    "apply_patch",
    "default_edit_path",
    "dequantize_tensor",
    "get_profile",
    "inspect_pack",
    "list_profiles",
    "match_profile",
    "open_pack",
    "quantize_tensor",
    "restore_patch",
    "selftest_pack",
]
