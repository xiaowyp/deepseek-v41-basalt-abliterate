"""Command-line interface for basalt-abliterate."""
from __future__ import annotations

import argparse
import os
import sys

from . import __version__
from .patcher import (
    apply_patch,
    default_edit_path,
    default_undo_path,
    inspect_pack,
    restore_patch,
    selftest_pack,
)
from .registry import list_profiles


class _Style:
    def __init__(self) -> None:
        use_color = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
        self.bold = "\033[1m" if use_color else ""
        self.dim = "\033[2m" if use_color else ""
        self.green = "\033[32m" if use_color else ""
        self.yellow = "\033[33m" if use_color else ""
        self.red = "\033[31m" if use_color else ""
        self.cyan = "\033[36m" if use_color else ""
        self.reset = "\033[0m" if use_color else ""


def _fmt_bytes(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024  # type: ignore[assignment]
    return f"{n:.2f} TiB"


class _Progress:
    def __init__(self, quiet: bool = False) -> None:
        self.quiet = quiet
        self.is_tty = sys.stdout.isatty()
        self.last_stage = ""

    def __call__(self, stage: str, done: int, total: int, label: str) -> None:
        if self.quiet or total <= 0:
            return
        if stage != self.last_stage:
            if self.last_stage and self.is_tty:
                sys.stdout.write("\n")
            self.last_stage = stage
        pct = min(100.0, 100.0 * done / total)
        titles = {
            "backup": "Backing up originals",
            "patch": "Patching tensors    ",
            "restore": "Restoring originals ",
            "hash": "Hashing gguf SHA-256",
        }
        title = titles.get(stage, stage)
        if self.is_tty:
            bar_w = 24
            filled = int(bar_w * done / total)
            bar = "#" * filled + "-" * (bar_w - filled)
            detail = _fmt_bytes(done) + "/" + _fmt_bytes(total) if stage == "hash" else f"{done}/{total} ({label})"
            sys.stdout.write(f"\r  {title} [{bar}] {pct:5.1f}%  {detail:<42}")
            sys.stdout.flush()
            if done >= total:
                sys.stdout.write("\n")
                sys.stdout.flush()
        elif done >= total:
            print(f"  {title}: 100.0% ({done}/{total})")


def _cmd_list_models(_args: argparse.Namespace, s: _Style) -> int:
    print(f"{s.bold}basalt-abliterate v{__version__} — Built-in Supported Models{s.reset}\n")
    for p in list_profiles():
        sufs = ", ".join(suf for _, suf in p.target_suffixes)
        print(f"  {s.cyan}{s.bold}{p.profile_id}{s.reset}  ({p.display_name})")
        print(f"    Architecture : {p.arch} ({p.block_count} layers, d_model={p.embedding_length})")
        print(f"    Targets      : {sufs}")
        print(f"    Bundled edit : {p.bundled_edit}")
        if p.verified_packs:
            print("    Verified     :")
            for vp in p.verified_packs:
                print(f"      - {vp}")
        print()
    return 0


def _cmd_inspect(args: argparse.Namespace, s: _Style) -> int:
    rep = inspect_pack(args.model, edit_path=args.edit, profile=args.profile)
    print(f"{s.bold}basalt-abliterate v{__version__} — Pack Inspection{s.reset}")
    print(f"  Model file     : {rep.model_path}")
    print(f"  Model name     : {rep.model_name}")
    if rep.profile_id:
        print(f"  Profile        : {s.cyan}{rep.profile_id}{s.reset} ({rep.profile_name})")
    print(f"  Container      : .basalt v{rep.format_version} ({rep.n_parts} part{'s' if rep.n_parts > 1 else ''}, {_fmt_bytes(rep.pack_bytes)})")
    print(f"  Architecture   : {rep.arch} ({rep.block_count} layers, d_model={rep.embedding_length})")
    if rep.gguf_part >= 0:
        print(f"  gguf section   : part {rep.gguf_part + 1}, {_fmt_bytes(rep.gguf_bytes)}, sha256={rep.gguf_sha256[:16]}...")
    types_str = ", ".join(f"{k} x{v}" for k, v in sorted(rep.type_counts.items())) or "none"
    print(f"  Target tensors : {rep.targets_total} backbone matrices ({types_str}, {_fmt_bytes(rep.total_patch_bytes)} total)")
    if rep.probe_proj_ratio is not None:
        status_note = (
            f"{s.yellow}appears ALREADY PATCHED{s.reset}"
            if rep.already_patched_hint
            else f"{s.green}appears UNPATCHED (stock){s.reset}"
        )
        print(f"  Refusal probe  : {rep.probe_tensor} ||Q^T W||/||W|| = {rep.probe_proj_ratio:.5f} ({status_note})")
    undo_def = default_undo_path(rep.model_path)
    if os.path.exists(undo_def):
        print(f"  Undo backup    : {s.cyan}found{s.reset} ({undo_def})")

    if rep.compatible:
        print(f"\n  {s.green}{s.bold}COMPATIBLE{s.reset} — ready for in-place reversible patching.")
        return 0

    print(f"\n  {s.red}{s.bold}NOT COMPATIBLE{s.reset}:")
    for issue in rep.issues:
        print(f"    - {issue}")
    return 2


def _cmd_selftest(args: argparse.Namespace, s: _Style) -> int:
    rep = selftest_pack(args.model, edit_path=args.edit, profile=args.profile)
    print(f"{s.bold}basalt-abliterate v{__version__} — Codec Round-Trip Self-Test (Read-Only){s.reset}")
    print(f"  Model file: {rep.model_path}\n")
    for item in rep.items:
        tag = f"{s.green}PASS{s.reset}" if item.passed else f"{s.red}FAIL{s.reset}"
        print(
            f"  [{tag}] {item.name:<30} {item.type_name:<6} "
            f"shape=({item.rows},{item.cols})  norm={item.norm:8.4f}  roundtrip_rel_err={item.rel_err:.2e}"
        )
    if rep.passed:
        print(f"\n  {s.green}{s.bold}ALL CODEC SELF-TESTS PASSED{s.reset} (relative error < 1e-4).")
        return 0
    print(f"\n  {s.red}{s.bold}SELF-TEST FAILED{s.reset}.")
    return 1


def _cmd_apply(args: argparse.Namespace, s: _Style) -> int:
    print(f"{s.bold}basalt-abliterate v{__version__} — {'Dry-Run' if args.dry_run else 'In-Place Patch'}{s.reset}")
    print(f"  Model : {os.path.abspath(args.model)}")
    print(f"  Basis : {args.edit or (default_edit_path(args.profile) if args.profile else 'auto-detected by model profile')}")
    print(f"  Mult  : {args.mult}")
    if not args.dry_run:
        print(f"  Undo  : {args.undo or default_undo_path(args.model)}\n")
    else:
        print(f"  Mode  : {s.cyan}DRY-RUN (read-only, zero bytes written){s.reset}\n")

    res = apply_patch(
        model_path=args.model,
        edit_path=args.edit,
        undo_path=args.undo,
        mult=args.mult,
        force=args.force,
        dry_run=args.dry_run,
        progress_cb=_Progress(quiet=args.quiet),
        profile=args.profile,
    )

    print(f"\n  {s.green}{s.bold}{'DRY-RUN COMPLETE' if res.dry_run else 'PATCH APPLIED SUCCESSFULLY'}{s.reset}")
    print(f"  Tensors patched : {res.patched_count}")
    print(
        f"  Weight delta    : min={res.rel_change_min*100:.2f}%  "
        f"mean={res.rel_change_mean*100:.2f}%  max={res.rel_change_max*100:.2f}%"
    )
    if res.probe_before is not None and res.probe_after is not None and not res.dry_run:
        print(f"  Refusal probe   : {res.probe_before:.5f} -> {res.probe_after:.5f}")
    if not res.dry_run:
        print(f"  gguf SHA-256    : {res.old_gguf_sha256[:16]}... -> {res.new_gguf_sha256[:16]}...")
        print(f"  Undo backup     : {res.undo_path}")
        print(f"  Elapsed         : patch {res.patch_seconds:.1f}s + hash {res.hash_seconds:.1f}s")
    else:
        print(f"  Elapsed         : {res.patch_seconds:.1f}s (no files modified)")
    return 0


def _cmd_restore(args: argparse.Namespace, s: _Style) -> int:
    print(f"{s.bold}basalt-abliterate v{__version__} — Bit-Exact Restore{s.reset}")
    print(f"  Model : {os.path.abspath(args.model)}")
    print(f"  Undo  : {args.undo or default_undo_path(args.model)}\n")

    res = restore_patch(
        model_path=args.model,
        undo_path=args.undo,
        verify_sha=not args.no_verify,
        progress_cb=_Progress(quiet=args.quiet),
    )

    print(f"\n  {s.green}{s.bold}RESTORE COMPLETE{s.reset} ({res.undo_format})")
    print(f"  Restored        : {res.restored_tensors} tensors across {res.restored_parts} part header(s)")
    if res.gguf_sha256:
        ver_str = f"{s.green}VERIFIED{s.reset}" if res.sha_verified else f"{s.yellow}skipped{s.reset}"
        print(f"  gguf SHA-256    : {res.gguf_sha256[:16]}... ({ver_str})")
    print(f"  Elapsed         : {res.elapsed_seconds:.1f}s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="basalt-abliterate",
        description=(
            "In-place, 100% reversible low-rank orthogonal abliteration patcher for .basalt model packs "
            "(supports MXFP8, BF16, F16, F32, Q8_0 backbones and both v2 single-file & v3 multi-part packs)."
        ),
    )
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("list-models", help="List all built-in supported models and verified .basalt packs")

    p_ins = sub.add_parser("inspect", help="Inspect a .basalt pack (read-only) for compatibility & patch status")
    p_ins.add_argument("model", help="Path to .basalt file (or *-01.basalt for multi-part v3 packs)")
    p_ins.add_argument("--profile", default=None, help="Optional model profile ID (default: auto-detect from pack meta)")
    p_ins.add_argument("--edit", default=None, help="Optional custom Rank-2 edit .npz path (default: bundled profile basis)")

    p_st = sub.add_parser("selftest", help="Run read-only codec round-trip fidelity test on the pack")
    p_st.add_argument("model", help="Path to .basalt file (or *-01.basalt)")
    p_st.add_argument("--profile", default=None, help="Optional model profile ID (default: auto-detect)")
    p_st.add_argument("--edit", default=None, help="Optional custom edit .npz path")

    p_ap = sub.add_parser("apply", help="Apply Rank-2 abliteration in-place with crash-safe undo backup")
    p_ap.add_argument("model", help="Path to .basalt file (or *-01.basalt)")
    p_ap.add_argument("--mult", type=float, default=1.0, help="Abliteration strength multiplier (default: 1.0)")
    p_ap.add_argument("--profile", default=None, help="Optional model profile ID (default: auto-detect)")
    p_ap.add_argument("--edit", default=None, help="Optional custom edit .npz path")
    p_ap.add_argument("--undo", default=None, help="Path for undo backup file (default: <model>.abliterate.undo)")
    p_ap.add_argument("--dry-run", action="store_true", help="Simulate patch and report weight deltas without writing")
    p_ap.add_argument("--force", action="store_true", help="Override double-patch or existing-undo safety guards")
    p_ap.add_argument("-q", "--quiet", action="store_true", help="Suppress progress bar")

    p_re = sub.add_parser("restore", help="Restore a patched .basalt pack bit-for-bit from its undo backup")
    p_re.add_argument("model", help="Path to .basalt file (or *-01.basalt)")
    p_re.add_argument("--undo", default=None, help="Path to undo backup file (default: <model>.abliterate.undo)")
    p_re.add_argument("--no-verify", action="store_true", help="Skip streaming gguf SHA-256 verification after restore")
    p_re.add_argument("-q", "--quiet", action="store_true", help="Suppress progress bar")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    s = _Style()
    try:
        if args.command == "list-models":
            return _cmd_list_models(args, s)
        if args.command == "inspect":
            return _cmd_inspect(args, s)
        if args.command == "selftest":
            return _cmd_selftest(args, s)
        if args.command == "apply":
            return _cmd_apply(args, s)
        if args.command == "restore":
            return _cmd_restore(args, s)
        parser.error(f"Unknown command: {args.command}")
        return 2
    except Exception as exc:
        print(f"\n{s.red}{s.bold}Error:{s.reset} {exc}", file=sys.stderr)
        return 1
