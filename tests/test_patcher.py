"""End-to-end tests for .basalt v2 (single-file) & v3 (multi-part) inspect/selftest/apply/restore."""
from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest

from basalt_abliterate.cli import main as cli_main
from basalt_abliterate.codecs import (
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_MXFP8,
    GGML_TYPE_Q8_0,
    SUPPORTED_TYPES,
    quantize_tensor,
)
from basalt_abliterate.container import (
    HEADER_BYTES,
    SECTION_ALIGN,
    VERSION_V2,
    VERSION_V3,
    SectionInfo,
    build_header,
    hash_section,
    open_pack,
    pack_id_of,
)
from basalt_abliterate.patcher import (
    UNDO_MAGIC_LEGACY,
    apply_patch,
    default_edit_path,
    inspect_pack,
    load_edit_basis,
    restore_patch,
    selftest_pack,
)


def _align(n: int, align: int = SECTION_ALIGN) -> int:
    return (n + align - 1) // align * align


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_pack(
    tmp_path: Path,
    *,
    multipart_v3: bool = False,
    mixed_types: bool = True,
    arch: str = "deepseek41",
    add_dense_conflict: bool = False,
) -> tuple[Path, list[Path]]:
    """Build a tiny, spec-exact .basalt v2 or multi-part v3 pack with real 5120-row targets."""
    rng = np.random.default_rng(1234)
    Q, scales = load_edit_basis(default_edit_path())
    # Use small cols=128 (still divisible by 128 for MXFP8 & 32 for Q8_0) so 62 tensors are ~42 MiB total
    cols = 128
    rows = 5120
    cycle_types = [GGML_TYPE_MXFP8, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_F32]

    gguf_buf = bytearray()
    tensors_meta: dict[str, dict] = {}
    t_idx = 0
    for layer in range(40):
        for col_idx, suf in ((0, "attn_output_b.weight"), (1, "ffn_down_shexp.weight")):
            if float(scales[layer, col_idx]) == 0.0:
                continue
            tname = f"blk.{layer}.{suf}"
            tid = cycle_types[t_idx % len(cycle_types)] if mixed_types else GGML_TYPE_MXFP8
            t_idx += 1
            # Base weight + clear component along Q so refusal probe matches real ~0.02 ratio
            w = rng.normal(0.0, 0.02, size=(rows, cols)).astype(np.float32)
            w += 0.025 * (Q @ rng.normal(0.0, 1.0, size=(2, cols)).astype(np.float32))
            raw = quantize_tensor(w, tid)
            rel_off = _align(len(gguf_buf), 4096)
            gguf_buf.extend(b"\0" * (rel_off - len(gguf_buf)))
            gguf_buf.extend(raw)
            tensors_meta[tname] = {
                "type": SUPPORTED_TYPES[tid],
                "type_id": tid,
                "shape": [cols, rows],
                "offset": rel_off,
                "bytes": len(raw),
            }

    meta = {
        "format": "basalt",
        "version": 3 if multipart_v3 else 2,
        "name": "DeepSeek-V4.1-Flash-1214-Synthetic",
        "arch": arch,
        "geometry": {"block_count": 40, "embedding_length": 5120},
        "tensors": tensors_meta,
    }
    meta_bytes = json.dumps(meta).encode("utf-8")
    gguf_bytes = bytes(gguf_buf)

    if not multipart_v3:
        out = tmp_path / "synthetic.basalt"
        body = bytearray(b"\0" * HEADER_BYTES)
        sections: list[SectionInfo] = []

        def add_sec(name: str, data: bytes) -> None:
            off = _align(len(body))
            body.extend(b"\0" * (off - len(body)))
            body.extend(data)
            sections.append(SectionInfo(len(sections), name, 0, off, len(data), hashlib.sha256(data).digest()))

        add_sec("meta", meta_bytes)
        if add_dense_conflict:
            add_sec("dense.index", b"# dense index v3\nblk.10.attn_output_b.weight 0 1024\n")
        add_sec("gguf", gguf_bytes)

        hdr = build_header(VERSION_V2, 0, 0, b"\0" * 32, len(body), sections)
        body[:HEADER_BYTES] = hdr
        out.write_bytes(body)
        return out, [out]

    # Multi-part v3: part 1 holds `meta`, part 2 holds `gguf`
    p1 = tmp_path / "synthetic-01.basalt"
    p2 = tmp_path / "synthetic-02.basalt"

    b1 = bytearray(b"\0" * HEADER_BYTES)
    off_meta = _align(len(b1))
    b1.extend(b"\0" * (off_meta - len(b1)))
    b1.extend(meta_bytes)
    s_meta = SectionInfo(0, "meta", 0, off_meta, len(meta_bytes), hashlib.sha256(meta_bytes).digest())

    b2 = bytearray(b"\0" * HEADER_BYTES)
    off_gguf = _align(len(b2))
    b2.extend(b"\0" * (off_gguf - len(b2)))
    b2.extend(gguf_bytes)
    s_gguf = SectionInfo(1, "gguf", 1, off_gguf, len(gguf_bytes), hashlib.sha256(gguf_bytes).digest())

    all_secs = [s_meta, s_gguf]
    pid = pack_id_of(all_secs)
    b1[:HEADER_BYTES] = build_header(VERSION_V3, 0, 1, pid, len(b1), all_secs, [len(b2)])
    b2[:HEADER_BYTES] = build_header(VERSION_V3, 1, 1, pid, len(b2), [s_gguf])
    p1.write_bytes(b1)
    p2.write_bytes(b2)
    return p1, [p1, p2]


def test_v2_mixed_codecs_full_lifecycle(tmp_path: Path) -> None:
    model_path, _ = _make_synthetic_pack(tmp_path, multipart_v3=False, mixed_types=True)
    orig_whole_sha = _file_sha256(model_path)

    # 1. Inspect (unpatched)
    rep = inspect_pack(str(model_path))
    assert rep.compatible is True
    assert rep.targets_total == 62
    assert set(rep.type_counts.keys()) == {"MXFP8", "BF16", "F16", "Q8_0", "F32"}
    assert rep.already_patched_hint is False
    assert rep.probe_proj_ratio is not None and rep.probe_proj_ratio > 0.015

    # 2. Selftest (all 5 codecs)
    st = selftest_pack(str(model_path))
    assert st.passed is True
    assert len(st.items) >= 5

    # 3. Dry-run writes zero bytes
    dr = apply_patch(str(model_path), dry_run=True)
    assert dr.dry_run is True
    assert _file_sha256(model_path) == orig_whole_sha

    # 4. Real apply
    undo_path = tmp_path / "backup.undo"
    res = apply_patch(str(model_path), undo_path=str(undo_path), mult=1.0)
    assert res.patched_count == 62
    assert res.new_gguf_sha256 != res.old_gguf_sha256
    assert res.probe_after is not None and res.probe_after < 0.008
    assert undo_path.is_file()

    # Verify container header SHA-256 matches actual gguf bytes
    patched_pack = open_pack(str(model_path))
    gguf_sec = patched_pack.section("gguf")
    assert gguf_sec is not None
    assert hash_section(patched_pack, gguf_sec) == gguf_sec.sha256

    # 5. Double-patch guard blocks second apply without --force
    rep2 = inspect_pack(str(model_path))
    assert rep2.already_patched_hint is True
    with pytest.raises(RuntimeError, match="double-patch"):
        apply_patch(str(model_path), undo_path=str(tmp_path / "backup2.undo"))

    # 6. Restore returns file BIT-FOR-BIT identical to original
    rest = restore_patch(str(model_path), undo_path=str(undo_path), verify_sha=True)
    assert rest.sha_verified is True
    assert rest.restored_tensors == 62
    assert _file_sha256(model_path) == orig_whole_sha


def test_v3_multipart_apply_and_bit_exact_restore(tmp_path: Path) -> None:
    p1, parts = _make_synthetic_pack(tmp_path, multipart_v3=True, mixed_types=False)
    orig_shas = [_file_sha256(p) for p in parts]

    rep = inspect_pack(str(p1))
    assert rep.compatible is True
    assert rep.format_version == 3
    assert rep.n_parts == 2
    assert rep.gguf_part == 1

    undo_path = tmp_path / "v3.undo"
    res = apply_patch(str(p1), undo_path=str(undo_path), mult=1.0)
    assert res.patched_count == 62

    # Pack must re-open cleanly with matching updated pack_id across BOTH parts!
    pack_after = open_pack(str(p1))
    assert pack_after.pack_id == pack_id_of(pack_after.sections)
    assert _file_sha256(parts[0]) != orig_shas[0]  # part 1 header updated (gguf sha + pack_id)
    assert _file_sha256(parts[1]) != orig_shas[1]  # part 2 tensors + header updated

    # Bit-exact restore of BOTH parts
    rest = restore_patch(str(p1), undo_path=str(undo_path), verify_sha=True)
    assert rest.sha_verified is True
    assert rest.restored_parts == 2
    assert [_file_sha256(p) for p in parts] == orig_shas


def test_legacy_mxfp8und_restore_compatibility(tmp_path: Path) -> None:
    model_path, _ = _make_synthetic_pack(tmp_path, multipart_v3=False, mixed_types=False)
    orig_sha = _file_sha256(model_path)
    pack = open_pack(str(model_path))
    rep = inspect_pack(str(model_path))

    # Build a legacy MXFP8UND undo file manually
    legacy_undo = tmp_path / "legacy.bin"
    with open(legacy_undo, "wb") as uf, open(model_path, "rb") as mf:
        uf.write(UNDO_MAGIC_LEGACY)
        uf.write(pack.part_headers[0])
        uf.write(struct.pack("<I", len(rep.targets)))
        for t in rep.targets:
            mf.seek(t.abs_offset)
            raw = mf.read(t.nbytes)
            uf.write(struct.pack("<QQ", t.abs_offset, t.nbytes))
            uf.write(raw)

    # Apply patch (using a separate undo file), then restore using the legacy MXFP8UND file!
    apply_patch(str(model_path), undo_path=str(tmp_path / "new.undo"))
    assert _file_sha256(model_path) != orig_sha

    rest = restore_patch(str(model_path), undo_path=str(legacy_undo), verify_sha=True)
    assert "legacy" in rest.undo_format
    assert rest.sha_verified is True
    assert _file_sha256(model_path) == orig_sha


def test_guards_reject_wrong_arch_and_dense_conflict(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    wrong_arch, _ = _make_synthetic_pack(tmp_path / "a", arch="qwen4exp")
    assert inspect_pack(str(wrong_arch)).compatible is False
    assert cli_main(["inspect", str(wrong_arch)]) == 2

    dense_conf, _ = _make_synthetic_pack(tmp_path / "b", add_dense_conflict=True)
    rep = inspect_pack(str(dense_conf))
    assert rep.compatible is False
    assert any("dense" in issue for issue in rep.issues)


def test_registry_list_models_and_profile_selection(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from basalt_abliterate.registry import get_profile, list_profiles, match_profile

    profs = list_profiles()
    assert len(profs) >= 1
    p = get_profile("deepseek-v4.1-flash-1214")
    assert match_profile("deepseek41", 40, 5120) == p
    assert match_profile("unknown_arch", 40, 5120) is None

    assert cli_main(["list-models"]) == 0
    out = capsys.readouterr().out
    assert "deepseek-v4.1-flash-1214" in out
    assert "jesdga/DeepSeek-V4.1-Flash-1214-Basalt" in out

    model_path, _ = _make_synthetic_pack(tmp_path, multipart_v3=True, mixed_types=False)
    rep = inspect_pack(str(model_path), profile="deepseek-v4.1-flash-1214")
    assert rep.compatible is True
    assert rep.profile_id == "deepseek-v4.1-flash-1214"
