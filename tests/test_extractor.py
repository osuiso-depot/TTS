"""Tests for span extraction, nested 『』, standalone kiss SFX, scene breaks, and narration toggle."""

from irodori_studio.script_spec.extractor import (
    extract_novel_to_job,
    is_scene_break_line,
    is_standalone_kiss_sfx_line,
)


def test_scene_break_and_kiss_sfx_detection() -> None:
    assert is_scene_break_line("<<<SCENE>>>")
    assert is_scene_break_line("  ＊＊＊  ")
    assert is_scene_break_line("***")
    assert not is_scene_break_line("普通の地の文")

    assert is_standalone_kiss_sfx_line("ちゅっ♡ちゅっ")
    assert is_standalone_kiss_sfx_line("んっ、れろれろ…じゅるっ")
    assert not is_standalone_kiss_sfx_line("んっ、はぁ……")  # leak voices only
    assert not is_standalone_kiss_sfx_line("「ちゅっ」")  # contains brackets
    assert not is_standalone_kiss_sfx_line("唇を重ねてちゅっと音を立てた。")  # narration prose


def test_extract_nested_brackets_gaps_and_scene_break() -> None:
    novel = (
        "「ほら、『大丈夫』って言ったでしょ？」\n"
        "彼女は微笑みながら近づいた。\n"
        "（本当にこれでいいのかな……）\n"
        "ちゅっ♡れろれろ\n"
        "<<<SCENE>>>\n"
        "「もう朝だよ」\n"
    )
    job = extract_novel_to_job(
        novel,
        project_name="test_scene",
        mode="r18_strict",
        default_speaker="綾",
        auto_assign_default_speaker=True,
    )
    assert len(job.spans) == 4
    # Nested 『』 kept inside outer 「」 span
    assert job.spans[0].kind == "line"
    assert job.spans[0].display_text == "ほら、『大丈夫』って言ったでしょ？"
    # Gap from 14 narration chars ("彼女は微笑みながら近づいた。"): 0.4 + 14 * 0.025 = 0.75
    assert job.spans[0].gap_after == 0.75
    assert not job.spans[0].scene_break_after

    assert job.spans[1].kind == "thought"
    assert job.spans[2].kind == "sfx"
    assert job.spans[2].speaker == "綾"  # inherited
    # Scene break after sfx span forces gap_after == 3.0
    assert job.spans[2].scene_break_after is True
    assert job.spans[2].gap_after == 3.0

    assert job.spans[3].kind == "line"
    assert job.spans[3].display_text == "もう朝だよ"


def test_general_novel_mode_includes_narration() -> None:
    novel = "静かな夜だった。\n「おやすみ」\n月が照らしていた。"
    strict_job = extract_novel_to_job(novel, mode="r18_strict", default_speaker="綾")
    assert [s.kind for s in strict_job.spans] == ["line"]

    gen_job = extract_novel_to_job(
        novel,
        mode="general_novel",
        default_speaker="綾",
        narrator_speaker="ナレーター",
        auto_assign_default_speaker=True,
    )
    assert [s.kind for s in gen_job.spans] == ["narration", "line", "narration"]
    assert gen_job.spans[0].speaker == "ナレーター"
    assert gen_job.spans[1].speaker == "綾"
