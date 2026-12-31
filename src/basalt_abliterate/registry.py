"""Model profile registry for multi-model .basalt in-place abliteration."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.resources


@dataclass(frozen=True)
class ModelProfile:
    """Architecture and bundled basis specification for a supported .basalt model family."""

    profile_id: str
    display_name: str
    arch: str
    block_count: int
    embedding_length: int
    target_suffixes: tuple[tuple[int, str], ...]
    probe_layer: int
    probe_suffix: str
    bundled_edit: str
    verified_packs: tuple[str, ...] = ()

    @property
    def target_count_per_layer(self) -> int:
        return len(self.target_suffixes)

    def default_edit_path(self) -> str:
        ref = importlib.resources.files("basalt_abliterate").joinpath(self.bundled_edit)
        return str(ref)


DEFAULT_PROFILE_ID = "deepseek-v4.1-flash-1214"

MODEL_PROFILES: tuple[ModelProfile, ...] = (
    ModelProfile(
        profile_id="deepseek-v4.1-flash-1214",
        display_name="DeepSeek-V4.1-Flash-1214",
        arch="deepseek41",
        block_count=40,
        embedding_length=5120,
        target_suffixes=((0, "attn_output_b.weight"), (1, "ffn_down_shexp.weight")),
        probe_layer=25,
        probe_suffix="attn_output_b.weight",
        bundled_edit="data/ds41_1214_rank2.npz",
        verified_packs=(
            "florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt (all 5 STQ tiers: 3.250 / 2.750 / 2.250 / 1.750-v2 / 1.550-Core)",
            "jesdga/DeepSeek-V4.1-Flash-1214-Basalt (official 2-part v3 pack: -01.basalt + -02.basalt, 80/80 MXFP8 backbone)",
        ),
    ),
)

_PROFILE_BY_ID: dict[str, ModelProfile] = {p.profile_id: p for p in MODEL_PROFILES}


def list_profiles() -> tuple[ModelProfile, ...]:
    """Return all registered built-in model profiles."""
    return MODEL_PROFILES


def get_profile(profile_id: str) -> ModelProfile:
    """Look up a model profile by its canonical ID."""
    if profile_id not in _PROFILE_BY_ID:
        avail = ", ".join(_PROFILE_BY_ID)
        raise KeyError(f"Unknown model profile {profile_id!r} (available: {avail})")
    return _PROFILE_BY_ID[profile_id]


def match_profile(arch: str, block_count: int, embedding_length: int) -> ModelProfile | None:
    """Auto-match a .basalt pack's architecture & geometry to a registered model profile."""
    for p in MODEL_PROFILES:
        if p.arch == arch and p.block_count == block_count and p.embedding_length == embedding_length:
            return p
    return None
