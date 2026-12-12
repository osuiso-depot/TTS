"""CLI entrypoint (`irodori-muse`) for Antigravity agent ("担当Muse") and local script workflows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..drive_storage import DriveLayout, load_user_dictionaries
from ..preset_manager import PresetManager
from ..setting_preset_manager import SettingPresetManager, voice_preset_to_speaker_spec
from .extractor import extract_novel_to_job, rebuild_chunks_from_spans
from .moaning_rules import apply_moaning_rules
from .schema import ScriptJob, SpeakerSpec
from .verifier import run_structural_verification


def _load_speakers_from_presets(
    presets_dir: Path | None,
    setting_presets_dir: Path | None = None,
) -> dict[str, SpeakerSpec]:
    specs: dict[str, SpeakerSpec] = {}
    pm: PresetManager | None = None
    if presets_dir is not None and presets_dir.is_dir():
        pm = PresetManager(presets_dir)
        for p in pm.list_presets():
            specs[p.display_name] = voice_preset_to_speaker_spec(p)

    sp_dir = setting_presets_dir
    if sp_dir is None and presets_dir is not None:
        v5_dir = DriveLayout.from_root(presets_dir.parent).setting_presets
        legacy_dir = presets_dir.parent / "setting_presets"
        if v5_dir.is_dir() and any(v5_dir.rglob("*.json")):
            sp_dir = v5_dir
        elif legacy_dir.is_dir():
            sp_dir = legacy_dir
    if sp_dir is not None and sp_dir.is_dir():
        spm = SettingPresetManager(sp_dir)
        for sp in spm.list_presets():
            specs[sp.display_name] = spm.to_speaker_spec(sp, pm)
    return specs


def _cmd_extract(args: argparse.Namespace) -> int:
    novel_text = Path(args.novel).read_text(encoding="utf-8")
    dicts = load_user_dictionaries(args.config_dir) if args.config_dir else None
    speakers = _load_speakers_from_presets(
        Path(args.presets_dir) if args.presets_dir else None,
        Path(args.setting_presets_dir) if args.setting_presets_dir else None,
    )

    mode = "general_novel" if args.include_narration else "r18_strict"
    job = extract_novel_to_job(
        novel_text,
        project_name=args.project_name or Path(args.novel).stem,
        mode=mode,
        speakers=speakers,
        default_speaker=args.default_speaker or "",
        narrator_speaker=args.narrator_speaker,
        replacement_table=dicts.replacement_table if dicts else {},
        ignore_symbols=dicts.ignore_symbols if dicts else ["♡", "♥"],
        auto_assign_default_speaker=bool(args.auto_default_speaker),
    )
    out = job.save_json(args.out)
    print(f"Extracted {len(job.spans)} spans ({len(job.chunks)} provisional chunks) -> {out}")
    if job.warnings:
        print(f"WARNINGS ({len(job.warnings)}):", file=sys.stderr)
        for w in job.warnings:
            print(f"  - {w}", file=sys.stderr)
        if args.strict_censored and mode == "r18_strict":
            return 2
    return 0


def _cmd_inspect_spans(args: argparse.Namespace) -> int:
    job = ScriptJob.load_json(args.job)
    for sp in job.spans:
        scene_flag = " [SCENE_BREAK]" if sp.scene_break_after else ""
        moan_flag = " [MOAN]" if sp.is_moaning else ""
        print(
            f"#{sp.span_id:04d} [{sp.kind}] speaker={sp.speaker} gap={sp.gap_after:.2f}s"
            f"{moan_flag}{scene_flag}"
        )
        if args.with_context and sp.context_before:
            print(f"   前文: ...{sp.context_before}")
        print(f"   本文: {sp.display_text}")
        if args.with_context and sp.context_after:
            print(f"   後文: {sp.context_after}...")
    return 0


def _cmd_apply_speakers(args: argparse.Namespace) -> int:
    job = ScriptJob.load_json(args.job)
    mapping = json.loads(Path(args.speakers_json).read_text(encoding="utf-8"))
    dicts = load_user_dictionaries(args.config_dir) if args.config_dir else None

    updated = 0
    for sp in job.spans:
        key = str(sp.span_id)
        if key in mapping:
            sp.speaker = str(mapping[key])
            updated += 1
        elif sp.kind == "sfx" and sp.speaker in ("", "要確認"):
            # Section 6.5: inherit previous span speaker unless overridden
            prev = [s for s in job.spans if s.span_id < sp.span_id and s.speaker not in ("SKIP", "", "要確認")]
            sp.speaker = prev[-1].speaker if prev else (job.default_speaker or "要確認")

    rebuild_chunks_from_spans(
        job,
        replacement_table=dicts.replacement_table if dicts else {},
        ignore_symbols=dicts.ignore_symbols if dicts else ["♡", "♥"],
    )
    job.save_json(args.out or args.job)
    unresolved = [s.span_id for s in job.spans if s.speaker in ("", "要確認")]
    print(f"Updated {updated} spans. Active chunks={len(job.chunks)}, unresolved={len(unresolved)}")
    return 0 if not unresolved else 3


def _cmd_apply_moaning(args: argparse.Namespace) -> int:
    job = ScriptJob.load_json(args.job)
    dicts = load_user_dictionaries(args.config_dir) if args.config_dir else None
    cond1 = json.loads(Path(args.cond1_json).read_text(encoding="utf-8")) if args.cond1_json else []
    exceptions = (
        json.loads(Path(args.exceptions_json).read_text(encoding="utf-8"))
        if args.exceptions_json
        else []
    )
    report = apply_moaning_rules(
        job,
        cond1_span_ids=cond1,
        moaning_lexicon=dicts.moaning_lexicon if dicts else [],
        exception_span_ids=exceptions,
        replacement_table=dicts.replacement_table if dicts else {},
        ignore_symbols=dicts.ignore_symbols if dicts else ["♡", "♥"],
        dry_run=bool(args.dry_run),
        backup_dir=args.backup_dir,
    )
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    if not args.dry_run and report.applied:
        job.save_json(args.out or args.job)
    return 0 if (report.applied or args.dry_run) and not report.conflicts else 4


def _cmd_verify(args: argparse.Namespace) -> int:
    job = ScriptJob.load_json(args.job)
    report = run_structural_verification(job)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.to_markdown())
    return 0 if report.passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="irodori-muse",
        description="Irodori-TTS note.com R18 specification script preparation & verification CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Step 1: Extract spans & provisional chunks from novel.")
    p_ext.add_argument("--novel", required=True)
    p_ext.add_argument("--out", required=True)
    p_ext.add_argument("--project-name", default=None)
    p_ext.add_argument("--config-dir", default=None)
    p_ext.add_argument("--presets-dir", default=None)
    p_ext.add_argument("--setting-presets-dir", default=None)
    p_ext.add_argument("--default-speaker", default="")
    p_ext.add_argument("--narrator-speaker", default=None)
    p_ext.add_argument("--include-narration", action="store_true")
    p_ext.add_argument("--auto-default-speaker", action="store_true")
    p_ext.add_argument("--strict-censored", action="store_true")
    p_ext.set_defaults(func=_cmd_extract)

    p_ins = sub.add_parser("inspect-spans", help="Display extracted spans with context for AI review.")
    p_ins.add_argument("--job", required=True)
    p_ins.add_argument("--with-context", action="store_true")
    p_ins.set_defaults(func=_cmd_inspect_spans)

    p_sp = sub.add_parser("apply-speakers", help="Step 2: Apply speaker assignment JSON {span_id: speaker}.")
    p_sp.add_argument("--job", required=True)
    p_sp.add_argument("--speakers-json", required=True)
    p_sp.add_argument("--config-dir", default=None)
    p_sp.add_argument("--out", default=None)
    p_sp.set_defaults(func=_cmd_apply_speakers)

    p_moan = sub.add_parser("apply-moaning", help="Steps 3-4: Apply cond1+cond2 moaning rules & Pattern C.")
    p_moan.add_argument("--job", required=True)
    p_moan.add_argument("--cond1-json", default=None)
    p_moan.add_argument("--exceptions-json", default=None)
    p_moan.add_argument("--config-dir", default=None)
    p_moan.add_argument("--backup-dir", default=None)
    p_moan.add_argument("--dry-run", action="store_true")
    p_moan.add_argument("--out", default=None)
    p_moan.set_defaults(func=_cmd_apply_moaning)

    p_ver = sub.add_parser("verify", help="Step 6: Run structural verification report.")
    p_ver.add_argument("--job", required=True)
    p_ver.add_argument("--json", action="store_true")
    p_ver.set_defaults(func=_cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

