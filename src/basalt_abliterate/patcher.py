"""Core inspect / selftest / apply / restore engine for .basalt packs (multi-model ready)."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
import struct
import time
from typing import Callable

import numpy as np

from .codecs import (
    SUPPORTED_TYPES,
    dequantize_tensor,
    expected_nbytes,
    quantize_tensor,
)
from .container import (
    HEADER_BYTES,
    BasaltPack,
    hash_section,
    open_pack,
    update_section_sha_headers,
)
from .registry import (
    DEFAULT_PROFILE_ID,
    ModelProfile,
    get_profile,
    list_profiles,
    match_profile,
)

UNDO_MAGIC_V2 = b"BALTUND2"
UNDO_MAGIC_LEGACY = b"MXFP8UND"
UNDO_HEADER_V2 = struct.Struct("<8sIIId32s")  # magic, ver=2, n_parts, n_tensors, mult, orig_gguf_sha
UNDO_TENSOR_V2 = struct.Struct("<IQQ")        # part_idx, abs_off, nbytes

# Backwards-compatible constants for DeepSeek-V4.1-Flash-1214 (v1.0.x callers)
_DEFAULT_PROFILE = get_profile(DEFAULT_PROFILE_ID)
EXPECTED_ARCH = _DEFAULT_PROFILE.arch
EXPECTED_LAYERS = _DEFAULT_PROFILE.block_count
EXPECTED_EMBD = _DEFAULT_PROFILE.embedding_length
TARGET_SUFFIXES = _DEFAULT_PROFILE.target_suffixes
PROBE_LAYER = _DEFAULT_PROFILE.probe_layer
PROBE_SUFFIX = _DEFAULT_PROFILE.probe_suffix
ALREADY_PATCHED_PROJ_THRESHOLD = 0.010


@dataclass
class TargetTensor:
    layer: int
    name: str
    scale: float
    type_id: int
    type_name: str
    part: int
    abs_offset: int
    nbytes: int
    rows: int
    cols: int


@dataclass
class InspectReport:
    model_path: str
    model_name: str
    format_version: int
    n_parts: int
    pack_bytes: int
    arch: str
    block_count: int
    embedding_length: int
    gguf_part: int
    gguf_bytes: int
    gguf_sha256: str
    targets_total: int
    type_counts: dict[str, int]
    total_patch_bytes: int
    probe_tensor: str
    probe_proj_ratio: float | None
    already_patched_hint: bool
    compatible: bool
    issues: list[str] = field(default_factory=list)
    targets: list[TargetTensor] = field(default_factory=list)
    profile_id: str = ""
    profile_name: str = ""


@dataclass
class SelfTestItem:
    name: str
    type_name: str
    rows: int
    cols: int
    norm: float
    rel_err: float
    passed: bool


@dataclass
class SelfTestReport:
    model_path: str
    items: list[SelfTestItem]
    passed: bool


@dataclass
class PatchResult:
    model_path: str
    undo_path: str | None
    dry_run: bool
    mult: float
    patched_count: int
    rel_change_min: float
    rel_change_max: float
    rel_change_mean: float
    old_gguf_sha256: str
    new_gguf_sha256: str
    probe_before: float | None
    probe_after: float | None
    patch_seconds: float
    hash_seconds: float


@dataclass
class RestoreResult:
    model_path: str
    undo_path: str
    undo_format: str
    restored_tensors: int
    restored_parts: int
    gguf_sha256: str | None
    sha_verified: bool
    elapsed_seconds: float


def default_edit_path(profile_id: str = DEFAULT_PROFILE_ID) -> str:
    """Return filesystem path to the bundled Rank-2 abliteration basis (.npz) for a profile."""
    return get_profile(profile_id).default_edit_path()


def default_undo_path(model_path: str) -> str:
    return f"{os.path.abspath(model_path)}.abliterate.undo"


def load_edit_basis(
    edit_path: str | None = None,
    profile: ModelProfile | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    prof = profile or _DEFAULT_PROFILE
    path = edit_path or prof.default_edit_path()
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Edit basis file not found: {path}")
    ed = np.load(path)
    if "Q" not in ed or "scales" not in ed:
        raise ValueError(f"{path}: expected keys 'Q' and 'scales', got {list(ed.keys())}")
    Q = np.ascontiguousarray(ed["Q"], dtype=np.float32)
    scales = np.ascontiguousarray(ed["scales"], dtype=np.float32)
    if Q.ndim != 2 or Q.shape[0] != prof.embedding_length:
        raise ValueError(f"{path}: unexpected Q shape {Q.shape}, expected ({prof.embedding_length}, k)")
    expected_scales = (prof.block_count, prof.target_count_per_layer)
    if scales.shape != expected_scales:
        raise ValueError(f"{path}: unexpected scales shape {scales.shape}, expected {expected_scales}")
    gram = Q.astype(np.float64).T @ Q.astype(np.float64)
    ortho_err = float(np.max(np.abs(gram - np.eye(Q.shape[1]))))
    if ortho_err > 1e-3:
        raise ValueError(f"{path}: basis Q is not orthonormal (max |Q^T Q - I| = {ortho_err:.4e})")
    return Q, scales


def _probe_projection(
    pack: BasaltPack,
    targets: list[TargetTensor],
    Q: np.ndarray,
    profile: ModelProfile,
) -> tuple[str, float | None]:
    probe_name = f"blk.{profile.probe_layer}.{profile.probe_suffix}"
    target = next((t for t in targets if t.name == probe_name), targets[0] if targets else None)
    if target is None:
        return probe_name, None
    with open(pack.part_paths[target.part], "rb") as f:
        f.seek(target.abs_offset)
        raw = f.read(target.nbytes)
    w = dequantize_tensor(raw, target.type_id, target.rows, target.cols)
    norm = float(np.linalg.norm(w))
    if norm == 0.0:
        return target.name, 0.0
    proj = float(np.linalg.norm(Q.T @ w))
    return target.name, proj / norm


def _resolve_profile(arch: str, block_count: int, embedding_length: int, profile_id: str | None) -> tuple[ModelProfile | None, list[str]]:
    issues: list[str] = []
    if profile_id is not None:
        prof = get_profile(profile_id)
        if arch != prof.arch:
            issues.append(f"Unsupported architecture {arch!r} for profile {prof.profile_id!r} (expected {prof.arch!r})")
        if block_count != prof.block_count:
            issues.append(f"Unexpected block_count={block_count} (expected {prof.block_count})")
        if embedding_length != prof.embedding_length:
            issues.append(f"Unexpected embedding_length={embedding_length} (expected {prof.embedding_length})")
        return prof, issues

    matched = match_profile(arch, block_count, embedding_length)
    if matched is not None:
        return matched, issues

    supported_str = ", ".join(
        f"{p.profile_id} ({p.arch}, L={p.block_count}, d={p.embedding_length})" for p in list_profiles()
    )
    issues.append(
        f"No built-in profile matches arch={arch!r}, block_count={block_count}, embedding_length={embedding_length}. "
        f"Supported: {supported_str} (run 'basalt-abliterate list-models')"
    )
    return None, issues


def inspect_pack(
    model_path: str,
    edit_path: str | None = None,
    profile: str | None = None,
) -> InspectReport:
    """Inspect a .basalt v2 or v3 pack strictly read-only for compatibility & patch status."""
    pack = open_pack(model_path)
    meta = pack.meta
    arch = str(meta.get("arch", ""))
    geom = meta.get("geometry") or {}
    block_count = int(geom.get("block_count", 0))
    embd = int(geom.get("embedding_length", 0))
    model_name = str(meta.get("name") or os.path.basename(pack.path))

    prof, issues = _resolve_profile(arch, block_count, embd, profile)
    gguf_sec = pack.section("gguf")
    if gguf_sec is None:
        issues.append("Missing required 'gguf' section")

    if prof is None or gguf_sec is None:
        return InspectReport(
            model_path=pack.path,
            model_name=model_name,
            format_version=pack.version,
            n_parts=pack.n_parts,
            pack_bytes=pack.pack_bytes,
            arch=arch,
            block_count=block_count,
            embedding_length=embd,
            gguf_part=gguf_sec.part if gguf_sec else -1,
            gguf_bytes=gguf_sec.size if gguf_sec else 0,
            gguf_sha256=gguf_sec.sha256.hex() if gguf_sec else "",
            targets_total=0,
            type_counts={},
            total_patch_bytes=0,
            probe_tensor="",
            probe_proj_ratio=None,
            already_patched_hint=False,
            compatible=False,
            issues=issues,
            targets=[],
            profile_id=prof.profile_id if prof else "",
            profile_name=prof.display_name if prof else "",
        )

    Q, scales = load_edit_basis(edit_path, profile=prof)

    # Guard against packs that also duplicate backbone weights in a separate `dense` section
    if pack.section("dense.index") is not None:
        di_text = pack.read_section_bytes("dense.index").decode("utf-8", errors="replace")
        if any(suf in di_text for _, suf in prof.target_suffixes):
            issues.append("Pack stores target backbone matrices in a separate 'dense' section (not yet supported)")

    tensors = meta.get("tensors") or {}
    targets: list[TargetTensor] = []
    type_counts: dict[str, int] = {}

    for layer in range(prof.block_count):
        for col_idx, suffix in prof.target_suffixes:
            s = float(scales[layer, col_idx])
            if s == 0.0:
                continue
            tname = f"blk.{layer}.{suffix}"
            t = tensors.get(tname)
            if t is None:
                issues.append(f"Missing tensor {tname!r} in meta.tensors")
                continue
            type_id = int(t.get("type_id", -1))
            type_name = str(t.get("type", f"id={type_id}"))
            shape = t.get("shape") or []
            if len(shape) != 2:
                issues.append(f"Tensor {tname!r} has non-2D shape {shape}")
                continue
            cols, rows = int(shape[0]), int(shape[1])
            nbytes = int(t.get("bytes", 0))
            rel_off = int(t.get("offset", -1))
            if rows != prof.embedding_length:
                issues.append(f"Tensor {tname!r} has rows={rows} (expected {prof.embedding_length})")
                continue
            if type_id not in SUPPORTED_TYPES:
                issues.append(
                    f"Tensor {tname!r} has unsupported type {type_name!r} (type_id={type_id}); "
                    f"supported: {', '.join(SUPPORTED_TYPES.values())}"
                )
                continue
            exp_nb = expected_nbytes(type_id, rows, cols)
            if nbytes != exp_nb:
                issues.append(f"Tensor {tname!r} byte size {nbytes} != expected {exp_nb} for {SUPPORTED_TYPES[type_id]}")
                continue
            if rel_off < 0 or rel_off + nbytes > gguf_sec.size:
                issues.append(f"Tensor {tname!r} offset range [{rel_off}, {rel_off + nbytes}) exceeds gguf section")
                continue
            canon_type = SUPPORTED_TYPES[type_id]
            type_counts[canon_type] = type_counts.get(canon_type, 0) + 1
            targets.append(
                TargetTensor(
                    layer=layer,
                    name=tname,
                    scale=s,
                    type_id=type_id,
                    type_name=canon_type,
                    part=gguf_sec.part,
                    abs_offset=gguf_sec.offset + rel_off,
                    nbytes=nbytes,
                    rows=rows,
                    cols=cols,
                )
            )

    probe_name, probe_ratio = ("", None)
    if not issues and targets:
        probe_name, probe_ratio = _probe_projection(pack, targets, Q, prof)

    already_patched = probe_ratio is not None and probe_ratio < ALREADY_PATCHED_PROJ_THRESHOLD
    return InspectReport(
        model_path=pack.path,
        model_name=model_name,
        format_version=pack.version,
        n_parts=pack.n_parts,
        pack_bytes=pack.pack_bytes,
        arch=arch,
        block_count=block_count,
        embedding_length=embd,
        gguf_part=gguf_sec.part,
        gguf_bytes=gguf_sec.size,
        gguf_sha256=gguf_sec.sha256.hex(),
        targets_total=len(targets),
        type_counts=type_counts,
        total_patch_bytes=sum(t.nbytes for t in targets),
        probe_tensor=probe_name,
        probe_proj_ratio=probe_ratio,
        already_patched_hint=already_patched,
        compatible=(len(issues) == 0 and len(targets) > 0),
        issues=issues,
        targets=targets,
        profile_id=prof.profile_id,
        profile_name=prof.display_name,
    )


def selftest_pack(
    model_path: str,
    edit_path: str | None = None,
    profile: str | None = None,
) -> SelfTestReport:
    """Verify read-only codec round-trip fidelity on representative tensors in the pack."""
    rep = inspect_pack(model_path, edit_path=edit_path, profile=profile)
    if not rep.compatible:
        raise ValueError("Pack is not compatible:\n  - " + "\n  - ".join(rep.issues))
    pack = open_pack(model_path)

    # Pick one representative per distinct (suffix, type_id) pair
    seen: set[tuple[str, int]] = set()
    sample: list[TargetTensor] = []
    for t in rep.targets:
        suffix = t.name.split(".", 2)[2]
        key = (suffix, t.type_id)
        if key not in seen:
            seen.add(key)
            sample.append(t)

    items: list[SelfTestItem] = []
    all_ok = True
    for t in sample:
        with open(pack.part_paths[t.part], "rb") as f:
            f.seek(t.abs_offset)
            raw = f.read(t.nbytes)
        w = dequantize_tensor(raw, t.type_id, t.rows, t.cols)
        raw2 = quantize_tensor(w, t.type_id)
        w2 = dequantize_tensor(raw2, t.type_id, t.rows, t.cols)
        norm = float(np.linalg.norm(w))
        rel_err = float(np.linalg.norm(w - w2) / norm) if norm > 0 else 0.0
        ok = (len(raw2) == t.nbytes) and (rel_err < 1e-4)
        all_ok = all_ok and ok
        items.append(
            SelfTestItem(
                name=t.name,
                type_name=t.type_name,
                rows=t.rows,
                cols=t.cols,
                norm=norm,
                rel_err=rel_err,
                passed=ok,
            )
        )
    return SelfTestReport(model_path=pack.path, items=items, passed=all_ok)


def apply_patch(
    model_path: str,
    edit_path: str | None = None,
    undo_path: str | None = None,
    mult: float = 1.0,
    force: bool = False,
    dry_run: bool = False,
    progress_cb: Callable[[str, int, int, str], None] | None = None,
    profile: str | None = None,
) -> PatchResult:
    """Apply Rank-2 orthogonal abliteration in-place with crash-safe undo backup & SHA-256 update."""
    if not (0.0 < mult <= 3.0):
        raise ValueError(f"--mult must be in (0, 3.0], got {mult}")

    rep = inspect_pack(model_path, edit_path=edit_path, profile=profile)
    if not rep.compatible:
        raise ValueError("Pack is not compatible:\n  - " + "\n  - ".join(rep.issues))
    if rep.already_patched_hint and not force:
        raise RuntimeError(
            f"Refusing to double-patch: {rep.probe_tensor} refusal projection ratio is already "
            f"{rep.probe_proj_ratio:.5f} (< {ALREADY_PATCHED_PROJ_THRESHOLD}). "
            f"Restore first or pass --force to override."
        )

    pack = open_pack(model_path)
    gguf_sec = pack.section("gguf")
    assert gguf_sec is not None
    old_sha = gguf_sec.sha256
    prof = get_profile(rep.profile_id)
    Q, _scales = load_edit_basis(edit_path, profile=prof)
    targets = rep.targets

    resolved_undo: str | None = None
    if not dry_run:
        resolved_undo = os.path.abspath(undo_path) if undo_path else default_undo_path(pack.path)
        if os.path.exists(resolved_undo) and not force:
            raise FileExistsError(
                f"Undo backup already exists: {resolved_undo}. "
                f"Use 'restore' first, specify a new --undo path, or pass --force."
            )

    t0 = time.monotonic()

    # Phase 1: Write complete crash-safe undo backup BEFORE modifying a single byte of the model
    if not dry_run:
        assert resolved_undo is not None
        os.makedirs(os.path.dirname(resolved_undo) or ".", exist_ok=True)
        tmp_undo = resolved_undo + ".tmp"
        try:
            with open(tmp_undo, "wb") as uf:
                uf.write(UNDO_HEADER_V2.pack(UNDO_MAGIC_V2, 2, pack.n_parts, len(targets), float(mult), old_sha))
                for p_idx in range(pack.n_parts):
                    uf.write(struct.pack("<Q", pack.part_sizes[p_idx]))
                    uf.write(pack.part_headers[p_idx])
                with open(pack.part_paths[gguf_sec.part], "rb") as mf:
                    for idx, t in enumerate(targets, 1):
                        mf.seek(t.abs_offset)
                        raw = mf.read(t.nbytes)
                        if len(raw) != t.nbytes:
                            raise IOError(f"Short read backing up {t.name}")
                        uf.write(UNDO_TENSOR_V2.pack(t.part, t.abs_offset, t.nbytes))
                        uf.write(raw)
                        if progress_cb:
                            progress_cb("backup", idx, len(targets), t.name)
                uf.flush()
                os.fsync(uf.fileno())
            os.replace(tmp_undo, resolved_undo)
        except BaseException:
            if os.path.exists(tmp_undo):
                os.remove(tmp_undo)
            raise

    # Phase 2: Compute Rank-2 orthogonal projection W' = W - (mult * s) * Q @ (Q^T @ W) and write in-place
    rel_changes: list[float] = []
    mode = "rb" if dry_run else "r+b"
    with open(pack.part_paths[gguf_sec.part], mode) as mf:
        for idx, t in enumerate(targets, 1):
            mf.seek(t.abs_offset)
            raw = mf.read(t.nbytes)
            w = dequantize_tensor(raw, t.type_id, t.rows, t.cols)
            s_eff = t.scale * float(mult)
            proj = Q @ (Q.T @ w)
            w_new = w - (s_eff * proj)
            norm_w = float(np.linalg.norm(w))
            rc = float(np.linalg.norm(w_new - w) / norm_w) if norm_w > 0 else 0.0
            rel_changes.append(rc)

            raw_new = quantize_tensor(w_new, t.type_id)
            if len(raw_new) != t.nbytes:
                raise RuntimeError(f"Encoded byte size mismatch for {t.name}: {len(raw_new)} != {t.nbytes}")
            if not dry_run:
                mf.seek(t.abs_offset)
                mf.write(raw_new)
            if progress_cb:
                progress_cb("patch", idx, len(targets), t.name)
        if not dry_run:
            mf.flush()
            os.fsync(mf.fileno())

    patch_seconds = time.monotonic() - t0

    # Phase 3: Recompute gguf section SHA-256 and update all part headers (+ v3 pack_id)
    hash_seconds = 0.0
    new_sha = old_sha
    probe_after = rep.probe_proj_ratio
    if not dry_run:
        t1 = time.monotonic()
        def _hash_cb(done: int, total: int) -> None:
            if progress_cb:
                progress_cb("hash", done, total, "gguf")
        new_sha = hash_section(pack, gguf_sec, progress_cb=_hash_cb)
        update_section_sha_headers(pack, "gguf", new_sha)
        hash_seconds = time.monotonic() - t1
        _, probe_after = _probe_projection(pack, targets, Q, prof)

    return PatchResult(
        model_path=pack.path,
        undo_path=resolved_undo,
        dry_run=dry_run,
        mult=float(mult),
        patched_count=len(targets),
        rel_change_min=min(rel_changes),
        rel_change_max=max(rel_changes),
        rel_change_mean=float(np.mean(rel_changes)),
        old_gguf_sha256=old_sha.hex(),
        new_gguf_sha256=new_sha.hex(),
        probe_before=rep.probe_proj_ratio,
        probe_after=probe_after,
        patch_seconds=patch_seconds,
        hash_seconds=hash_seconds,
    )


def restore_patch(
    model_path: str,
    undo_path: str | None = None,
    verify_sha: bool = True,
    progress_cb: Callable[[str, int, int, str], None] | None = None,
) -> RestoreResult:
    """Restore a patched .basalt v2 or multi-part v3 pack bit-for-bit from its undo backup.

    Supports both BALTUND2 (v2/v3 multi-part) and legacy MXFP8UND (single-file v2) undo files.
    """
    pack = open_pack(model_path)
    resolved_undo = os.path.abspath(undo_path) if undo_path else default_undo_path(pack.path)
    if not os.path.isfile(resolved_undo):
        raise FileNotFoundError(f"Undo backup not found: {resolved_undo}")

    t0 = time.monotonic()
    with open(resolved_undo, "rb") as uf:
        magic = uf.read(8)
        uf.seek(0)

        if magic == UNDO_MAGIC_V2:
            _, ver, n_parts, n_tensors, _mult, orig_gguf_sha = UNDO_HEADER_V2.unpack(uf.read(UNDO_HEADER_V2.size))
            if ver != 2:
                raise ValueError(f"Unsupported undo version {ver}")
            if n_parts != pack.n_parts:
                raise ValueError(f"Undo backup has {n_parts} part(s), but model pack has {pack.n_parts}")

            orig_headers: list[bytes] = []
            for p_idx in range(n_parts):
                p_size = struct.unpack("<Q", uf.read(8))[0]
                if p_size != pack.part_sizes[p_idx]:
                    raise ValueError(
                        f"Part {p_idx + 1} size mismatch: undo expects {p_size}, file has {pack.part_sizes[p_idx]}"
                    )
                hdr = uf.read(HEADER_BYTES)
                if len(hdr) != HEADER_BYTES:
                    raise IOError("Truncated undo header")
                orig_headers.append(hdr)

            # Open part files lazily for tensor restore
            open_files: dict[int, any] = {}
            try:
                for idx in range(1, n_tensors + 1):
                    part_idx, abs_off, nbytes = UNDO_TENSOR_V2.unpack(uf.read(UNDO_TENSOR_V2.size))
                    if part_idx >= n_parts:
                        raise ValueError(f"Invalid part_idx={part_idx} in undo file")
                    data = uf.read(nbytes)
                    if len(data) != nbytes:
                        raise IOError(f"Truncated tensor payload #{idx} in undo file")
                    if part_idx not in open_files:
                        open_files[part_idx] = open(pack.part_paths[part_idx], "r+b")
                    mf = open_files[part_idx]
                    mf.seek(abs_off)
                    mf.write(data)
                    if progress_cb:
                        progress_cb("restore", idx, n_tensors, f"tensor {idx}/{n_tensors}")

                for p_idx in range(n_parts):
                    if p_idx not in open_files:
                        open_files[p_idx] = open(pack.part_paths[p_idx], "r+b")
                    mf = open_files[p_idx]
                    mf.seek(0)
                    mf.write(orig_headers[p_idx])
                    mf.flush()
                    os.fsync(mf.fileno())
            finally:
                for mf in open_files.values():
                    mf.close()
            undo_fmt = "BALTUND2"
            restored_parts = n_parts
            expected_sha = orig_gguf_sha

        elif magic == UNDO_MAGIC_LEGACY:
            if pack.n_parts != 1:
                raise ValueError("Legacy MXFP8UND backup only supports single-file .basalt packs")
            uf.read(8)
            orig_hdr = uf.read(HEADER_BYTES)
            n_tensors = struct.unpack("<I", uf.read(4))[0]
            with open(pack.part_paths[0], "r+b") as mf:
                for idx in range(1, n_tensors + 1):
                    abs_off, nbytes = struct.unpack("<QQ", uf.read(16))
                    data = uf.read(nbytes)
                    if len(data) != nbytes:
                        raise IOError(f"Truncated legacy tensor payload #{idx}")
                    mf.seek(abs_off)
                    mf.write(data)
                    if progress_cb:
                        progress_cb("restore", idx, n_tensors, f"tensor {idx}/{n_tensors}")
                mf.seek(0)
                mf.write(orig_hdr)
                mf.flush()
                os.fsync(mf.fileno())
            undo_fmt = "MXFP8UND (legacy)"
            restored_parts = 1
            expected_sha = None
        else:
            raise ValueError(f"{resolved_undo}: unrecognized undo magic {magic!r}")

    # Re-open restored pack and optionally verify SHA-256
    restored_pack = open_pack(model_path)
    gguf_sec = restored_pack.section("gguf")
    sha_verified = False
    gguf_sha_hex: str | None = gguf_sec.sha256.hex() if gguf_sec else None
    if verify_sha and gguf_sec is not None:
        def _hash_cb(done: int, total: int) -> None:
            if progress_cb:
                progress_cb("hash", done, total, "gguf")
        actual_sha = hash_section(restored_pack, gguf_sec, progress_cb=_hash_cb)
        if actual_sha != gguf_sec.sha256:
            raise RuntimeError(
                f"SHA-256 verification failed after restore: computed {actual_sha.hex()}, "
                f"header expects {gguf_sec.sha256.hex()}"
            )
        if expected_sha is not None and actual_sha != expected_sha:
            raise RuntimeError("Restored gguf SHA-256 does not match undo backup's recorded original SHA-256")
        sha_verified = True
        gguf_sha_hex = actual_sha.hex()

    return RestoreResult(
        model_path=pack.path,
        undo_path=resolved_undo,
        undo_format=undo_fmt,
        restored_tensors=n_tensors,
        restored_parts=restored_parts,
        gguf_sha256=gguf_sha_hex,
        sha_verified=sha_verified,
        elapsed_seconds=time.monotonic() - t0,
    )
