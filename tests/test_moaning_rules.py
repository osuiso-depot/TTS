"""Tests for moaning rules (Condition ①+②, exceptions, unified span, conflicts, dry-run, backup)."""

from pathlib import Path

from irodori_studio.script_spec.extractor import extract_novel_to_job
from irodori_studio.script_spec.moaning_rules import apply_moaning_rules, detect_condition2_spans
from irodori_studio.script_spec.schema import SpeakerSpec


def _make_sample_job():
    novel = (
        "「おはよう、いい天気だね」\n"
        "「……あっ、はぁ……やめて」\n"
        "「すごく気持ちいいよ、もうだめ……」\n"
        "「気持ちいい風だね」\n"
        "ちゅっ\n"
    )
    speakers = {
        "綾": SpeakerSpec(
            name="綾",
            normal_caption="通常キャプション",
            moaning_caption="喘ぎキャプション",
            default_seed=42,
            sfx_seed=77,
        )
    }
    return extract_novel_to_job(
        novel,
        project_name="moan_test",
        mode="r18_strict",
        speakers=speakers,
        default_speaker="綾",
        auto_assign_default_speaker=True,
    )


def test_condition2_and_dry_run_and_apply_with_backup(tmp_path: Path) -> None:
    job = _make_sample_job()
    lexicon = ["気持ちいい"]

    cond2 = detect_condition2_spans(job.spans, lexicon)
    assert cond2 == [3, 4]  # spans #3 and #4 contain 気持ちいい

    # Dry run: cond1=[2], exception=[4] (wind is not R18 moaning!)
    dry = apply_moaning_rules(
        job,
        cond1_span_ids=[2],
        moaning_lexicon=lexicon,
        exception_span_ids=[4],
        dry_run=True,
    )
    assert dry.dry_run is True
    assert dry.applied is False
    assert dry.cond1_span_ids == [2]
    assert dry.cond2_span_ids == [3, 4]
    assert dry.cond2_only_span_ids == [3, 4]
    assert dry.target_span_ids == [2, 3]
    assert dry.sfx_span_ids == [5]
    assert dry.conflicts == []
    # Dry run must not mutate job
    assert job.caption_registry == {}

    # Live apply with backup
    live = apply_moaning_rules(
        job,
        cond1_span_ids=[2],
        moaning_lexicon=lexicon,
        exception_span_ids=[4],
        dry_run=False,
        backup_dir=tmp_path / "backups",
    )
    assert live.applied is True
    assert live.backup_path is not None and Path(live.backup_path).is_file()

    # Span #2 transformed with Pattern C exact match
    ch2 = next(c for c in job.chunks if c.span_id == 2)
    assert ch2.text == "🥵……あっ、はぁ……🥵やめて🥵"
    assert job.resolve_chunk_condition(ch2) == ("喘ぎキャプション", 42)

    # Span #4 excluded by exception -> stays normal
    ch4 = next(c for c in job.chunks if c.span_id == 4)
    assert ch4.is_moaning is False
    assert job.resolve_chunk_condition(ch4) == ("通常キャプション", 42)

    # Span #5 standalone kiss SFX -> rewritten to 👅んちゅっ and uses sfx_seed=77 + moaning caption
    ch5 = next(c for c in job.chunks if c.span_id == 5)
    assert ch5.text == "👅んちゅっ"
    assert job.resolve_chunk_condition(ch5) == ("喘ぎキャプション", 77)


def test_conflict_detection_blocks_application() -> None:
    # Standalone sfx "ちゅっ" (rewritten to 👅んちゅっ, moaning) vs dialogue "👅んちゅっ" (normal)
    novel = "ちゅっ\n「ちゅっ」\n"
    speakers = {"綾": SpeakerSpec(name="綾", normal_caption="通常", moaning_caption="喘ぎ")}
    job = extract_novel_to_job(
        novel,
        mode="r18_strict",
        speakers=speakers,
        default_speaker="綾",
        auto_assign_default_speaker=True,
    )
    rep = apply_moaning_rules(job, cond1_span_ids=[], moaning_lexicon=[], dry_run=False)
    assert len(rep.conflicts) == 1
    assert rep.applied is False
