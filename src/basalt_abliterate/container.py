"""Reader and in-place header updater for .basalt v2 (single-file) & v3 (multi-part) packs.

Byte-compatible with Basalt's include/basalt/core/model_format.hpp and tools/model_file.py.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
import struct
from typing import Callable

MAGIC = b"BASALTMF"
VERSION_V2 = 2
VERSION_V3 = 3
SECTION_ALIGN = 2 << 20
HEADER_BYTES = 64 << 10
FIRST_SUFFIX = "-01.basalt"
HASH_CHUNK = 64 << 20

HEADER = struct.Struct("<8sIIQBB6s32s")  # 64 B
ENTRY = struct.Struct("<64sQQ32sB15s")   # 128 B
PART = struct.Struct("<Q32s")            # 40 B
MAX_SECTIONS = (HEADER_BYTES - HEADER.size) // ENTRY.size
MAX_PARTS = 99


@dataclass
class SectionInfo:
    index: int
    name: str
    part: int
    offset: int
    size: int
    sha256: bytes


@dataclass
class BasaltPack:
    path: str
    version: int
    extra_parts: int
    pack_id: bytes
    part_paths: list[str]
    part_sizes: list[int]
    part_headers: list[bytes]
    sections: list[SectionInfo]
    meta: dict

    @property
    def n_parts(self) -> int:
        return self.extra_parts + 1

    @property
    def pack_bytes(self) -> int:
        return sum(self.part_sizes)

    def section(self, name: str) -> SectionInfo | None:
        for s in self.sections:
            if s.name == name:
                return s
        return None

    def section_path(self, sec: SectionInfo) -> str:
        return self.part_paths[sec.part]

    def read_section_bytes(self, name: str) -> bytes:
        sec = self.section(name)
        if sec is None:
            raise KeyError(f"Section {name!r} not found in {self.path}")
        with open(self.section_path(sec), "rb") as f:
            f.seek(sec.offset)
            data = f.read(sec.size)
        if len(data) != sec.size:
            raise IOError(f"Short read on section {name!r} ({len(data)} / {sec.size})")
        return data


def part_path_of(first_path: str, part_index: int) -> str:
    if not first_path.endswith(FIRST_SUFFIX):
        raise ValueError(f"{os.path.basename(first_path)}: multi-part pack must start with '*-01.basalt'")
    return f"{first_path[:-len(FIRST_SUFFIX)]}-{part_index + 1:02d}.basalt"


def pack_id_of(sections: list[SectionInfo]) -> bytes:
    """Compute v3 pack_id: SHA-256 of part 1's full section table."""
    h = hashlib.sha256()
    for s in sections:
        h.update(s.name.encode("utf-8") + b"\0" + struct.pack("<BQQ", s.part, s.offset, s.size) + s.sha256)
    return h.digest()


def build_header(
    version: int,
    part: int,
    extra_parts: int,
    pack_id: bytes,
    file_bytes: int,
    sections: list[SectionInfo],
    later_part_sizes: list[int] | None = None,
) -> bytes:
    later = later_part_sizes or []
    if len(sections) > MAX_SECTIONS or HEADER.size + len(sections) * ENTRY.size + len(later) * PART.size > HEADER_BYTES:
        raise ValueError("Section table exceeds 64 KiB header")
    buf = bytearray()
    buf += HEADER.pack(MAGIC, version, len(sections), file_bytes, part, extra_parts, b"\0" * 6, pack_id)
    for s in sections:
        buf += ENTRY.pack(s.name.encode("utf-8"), s.offset, s.size, s.sha256, s.part, b"\0" * 15)
    for sz in later:
        buf += PART.pack(sz, pack_id)
    buf += b"\0" * (HEADER_BYTES - len(buf))
    return bytes(buf)


def open_pack(path: str) -> BasaltPack:
    """Open and validate a .basalt v2 or v3 (single or multi-part) pack read-only."""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
    actual0 = os.path.getsize(path)
    if actual0 < HEADER_BYTES:
        raise ValueError(f"{path}: file too small to be a .basalt pack ({actual0} bytes)")

    with open(path, "rb") as f:
        hdr0 = f.read(HEADER_BYTES)

    magic, version, n_sec, file_bytes0, part0, extra_parts, _res, pack_id0 = HEADER.unpack_from(hdr0, 0)
    if magic != MAGIC:
        raise ValueError(f"{path}: bad magic {magic!r} (expected {MAGIC!r})")
    if version not in (VERSION_V2, VERSION_V3):
        raise ValueError(f"{path}: unsupported .basalt version {version} (supported: 2, 3)")
    if part0 != 0:
        raise ValueError(f"{os.path.basename(path)}: not part 1 (part={part0}); pass the -01.basalt file")
    if version == VERSION_V2 and extra_parts != 0:
        raise ValueError(f"{path}: invalid v2 pack with extra_parts={extra_parts}")
    n_parts = extra_parts + 1
    if n_parts > MAX_PARTS:
        raise ValueError(f"{path}: too many parts ({n_parts})")
    if n_sec > MAX_SECTIONS or HEADER.size + n_sec * ENTRY.size + extra_parts * PART.size > HEADER_BYTES:
        raise ValueError(f"{path}: corrupted section table length")
    if actual0 < file_bytes0:
        raise ValueError(f"{path}: truncated ({actual0} of {file_bytes0} bytes)")

    part_paths = [path]
    part_sizes = [file_bytes0]
    part_headers = [hdr0]

    if n_parts > 1:
        part_tbl_off = HEADER.size + n_sec * ENTRY.size
        for i in range(1, n_parts):
            p_bytes, p_id = PART.unpack_from(hdr0, part_tbl_off + (i - 1) * PART.size)
            pp = part_path_of(path, i)
            if not os.path.isfile(pp):
                raise FileNotFoundError(f"Missing pack part: {os.path.basename(pp)}")
            have = os.path.getsize(pp)
            if have < HEADER_BYTES:
                raise ValueError(f"{os.path.basename(pp)}: truncated header")
            with open(pp, "rb") as pf:
                ph = pf.read(HEADER_BYTES)
            pmagic, pver, _pnsec, pfbytes, ppart, pextra, _pres, ppid = HEADER.unpack_from(ph, 0)
            if (
                pmagic != MAGIC
                or pver != VERSION_V3
                or ppart != i
                or pextra != extra_parts
                or ppid != pack_id0
                or p_id != pack_id0
                or pfbytes != p_bytes
            ):
                raise ValueError(f"{os.path.basename(pp)}: header mismatch (does not belong to this pack)")
            if have < p_bytes:
                raise ValueError(f"{os.path.basename(pp)}: truncated ({have} of {p_bytes} bytes)")
            part_paths.append(pp)
            part_sizes.append(p_bytes)
            part_headers.append(ph)

    sections: list[SectionInfo] = []
    for i in range(n_sec):
        name_b, off, sz, sha, sec_part, _pad = ENTRY.unpack_from(hdr0, HEADER.size + i * ENTRY.size)
        name = name_b.split(b"\0", 1)[0].decode("utf-8")
        if sec_part >= n_parts:
            raise ValueError(f"{path}: section {name!r} references missing part {sec_part}")
        fb = part_sizes[sec_part]
        if off % SECTION_ALIGN != 0 or off < HEADER_BYTES or off > fb or sz > fb - off:
            raise ValueError(f"{path}: section {name!r} is misaligned or out of bounds")
        sections.append(SectionInfo(index=i, name=name, part=sec_part, offset=off, size=sz, sha256=sha))

    pack = BasaltPack(
        path=path,
        version=version,
        extra_parts=extra_parts,
        pack_id=pack_id0,
        part_paths=part_paths,
        part_sizes=part_sizes,
        part_headers=part_headers,
        sections=sections,
        meta={},
    )
    meta_sec = pack.section("meta")
    if meta_sec is None:
        raise ValueError(f"{path}: missing 'meta' section")
    pack.meta = json.loads(pack.read_section_bytes("meta").decode("utf-8"))
    return pack


def hash_section(
    pack: BasaltPack,
    sec: SectionInfo,
    progress_cb: Callable[[int, int], None] | None = None,
) -> bytes:
    """Stream SHA-256 over a section in 64 MiB chunks."""
    h = hashlib.sha256()
    done = 0
    total = sec.size
    with open(pack.section_path(sec), "rb") as f:
        f.seek(sec.offset)
        left = total
        while left > 0:
            chunk = f.read(min(HASH_CHUNK, left))
            if not chunk:
                raise IOError(f"Short read while hashing section {sec.name!r}")
            h.update(chunk)
            left -= len(chunk)
            done += len(chunk)
            if progress_cb is not None:
                progress_cb(done, total)
    return h.digest()


def update_section_sha_headers(pack: BasaltPack, section_name: str, new_sha: bytes) -> bytes:
    """Update a section's SHA-256 in part 1 (and its own part header + pack_id for multi-part v3).

    Returns the new pack_id (all zeros for single-file packs).
    """
    sec = pack.section(section_name)
    if sec is None:
        raise KeyError(f"Section {section_name!r} not found")
    sec.sha256 = new_sha

    if pack.extra_parts == 0:
        # Single-file v2 or v3 pack: pack_id stays 32 zero bytes; preserve original version & padding bytes
        new_hdr0 = bytearray(pack.part_headers[0])
        entry_off = HEADER.size + sec.index * ENTRY.size
        name_b, off, sz, _old_sha, sec_part, pad = ENTRY.unpack_from(new_hdr0, entry_off)
        ENTRY.pack_into(new_hdr0, entry_off, name_b, off, sz, new_sha, sec_part, pad)
        with open(pack.part_paths[0], "r+b") as f:
            f.seek(0)
            f.write(new_hdr0)
            f.flush()
            os.fsync(f.fileno())
        pack.part_headers[0] = bytes(new_hdr0)
        return pack.pack_id

    # Multi-part v3 pack: recompute pack_id across all parts and update every part's 64 KiB header
    new_pack_id = pack_id_of(pack.sections)
    new_hdr0 = build_header(
        version=pack.version,
        part=0,
        extra_parts=pack.extra_parts,
        pack_id=new_pack_id,
        file_bytes=pack.part_sizes[0],
        sections=pack.sections,
        later_part_sizes=pack.part_sizes[1:],
    )
    with open(pack.part_paths[0], "r+b") as f:
        f.seek(0)
        f.write(new_hdr0)
        f.flush()
        os.fsync(f.fileno())
    pack.part_headers[0] = new_hdr0

    for p_idx in range(1, pack.n_parts):
        part_secs = [s for s in pack.sections if s.part == p_idx]
        new_ph = build_header(
            version=pack.version,
            part=p_idx,
            extra_parts=pack.extra_parts,
            pack_id=new_pack_id,
            file_bytes=pack.part_sizes[p_idx],
            sections=part_secs,
        )
        with open(pack.part_paths[p_idx], "r+b") as pf:
            pf.seek(0)
            pf.write(new_ph)
            pf.flush()
            os.fsync(pf.fileno())
        pack.part_headers[p_idx] = new_ph

    pack.pack_id = new_pack_id
    return new_pack_id
