"""Tests for note.com Section 3 & Section 6 text transformation rules."""

from irodori_studio.script_spec.transforms import (
    apply_moaning_pattern_c,
    apply_provisional_transforms,
    apply_replacement_table,
    find_unregistered_censored_chars,
    insert_kiss_emojis,
    normalize_censored_circles,
    remove_ignored_symbols,
    rewrite_oho_and_chu,
    split_to_80_chars,
)


def test_split_to_80_chars_basic_and_long() -> None:
    assert split_to_80_chars("  こん にちは　世界 ") == ["こんにちは世界"]

    # Two sentences totaling > 80 chars should split at punctuation
    s1 = "あ" * 45 + "。"
    s2 = "い" * 45 + "。"
    chunks = split_to_80_chars(s1 + s2, max_len=80)
    assert chunks == [s1, s2]

    # Single punctuation-free segment > 80 chars remains standalone
    long_single = "う" * 95
    assert split_to_80_chars(long_single, max_len=80) == [long_single]


def test_censored_circle_unification_and_compound_priority() -> None:
    # U+25EF (◯) must be unified to U+3007 (〇)
    assert normalize_censored_circles("◯◯") == "〇〇"

    rep = {
        "〇〇": "たんご",
        "口〇〇": "くちたんご",
    }
    assert apply_replacement_table("口◯◯と◯◯", rep) == "くちたんごとたんご"
    assert find_unregistered_censored_chars("くちたんご") == []
    assert find_unregistered_censored_chars("未登録の○が残る") != []


def test_insert_kiss_emojis_rules_and_false_positive_guard() -> None:
    # Note Section 3.2 examples
    assert insert_kiss_emojis("れろれろ", is_sfx_span=True) == "👅れろれろ"
    assert insert_kiss_emojis("ちゅっ♡ちゅっ", is_sfx_span=True) == "👅ちゅっ♡👅ちゅっ"
    # Preceding ん at start or right after delimiter
    assert insert_kiss_emojis("んちゅっ", is_sfx_span=False) == "👅んちゅっ"
    assert insert_kiss_emojis("あ、んちゅっ…", is_sfx_span=False) == "あ、👅んちゅっ…"
    # Guard against ordinary words inside dialogue/thought
    assert insert_kiss_emojis("宇宙の途中で話した", is_sfx_span=False) == "宇宙の途中で話した"
    assert insert_kiss_emojis("ちゅーぶを使う", is_sfx_span=False) == "ちゅーぶを使う"


def test_rewrite_oho_and_chu_exact_order() -> None:
    # Oho-goe per clause
    assert rewrite_oho_and_chu("オホッ……") == "んほぉっ……"
    assert rewrite_oho_and_chu("んおほぉっー") == "んほぉっー"
    assert rewrite_oho_and_chu("やばっ、おほっ…、だめ") == "やばっ、んほぉっ…、だめ"
    # Laughter must not be rewritten
    assert rewrite_oho_and_chu("おほほ、楽しいわ") == "おほほ、楽しいわ"

    # Single standalone ちゅっ
    assert rewrite_oho_and_chu("ちゅっ") == "んちゅっ"
    assert rewrite_oho_and_chu("👅ちゅっ") == "👅んちゅっ"
    assert rewrite_oho_and_chu("ほっぺにちゅってして") == "ほっぺにちゅってして"

    # Repeated ちゅっちゅっ (excludes ちゅぷっ and already-prefixed ん)
    assert rewrite_oho_and_chu("ちゅっちゅっ") == "んちゅっちゅっ"
    assert rewrite_oho_and_chu("👅ちゅっちゅっ") == "👅んちゅっちゅっ"
    assert rewrite_oho_and_chu("👅んちゅっちゅっ") == "👅んちゅっちゅっ"
    assert rewrite_oho_and_chu("ちゅぷっ") == "ちゅぷっ"


def test_provisional_pipeline_order_section_6_6() -> None:
    # ♡ acts as delimiter during 3.2 kiss insertion BEFORE being removed in 6.3
    res = apply_provisional_transforms(
        "ちゅっ♡ちゅっ",
        is_sfx_span=True,
        replacement_table={},
        ignore_symbols=["♡", "♥"],
    )
    assert res.chunks == ["👅ちゅっ👅ちゅっ"]
    assert res.unregistered_censored == []

    # Empty chunk after symbol removal is dropped
    empty_res = apply_provisional_transforms(
        "♡♡",
        is_sfx_span=False,
        replacement_table={},
        ignore_symbols=["♡"],
    )
    assert empty_res.chunks == []


def test_pattern_c_exact_note_example_and_tongue_priority() -> None:
    # Exact Section 3.3 example from the note article
    assert apply_moaning_pattern_c("……あっ、はぁ……やめて") == "🥵……あっ、はぁ……🥵やめて🥵"
    # 👅 holds the first slot of a clause -> no 🥵 before 👅
    assert apply_moaning_pattern_c("👅れろれろ……あっ") == "👅れろれろ……🥵あっ🥵"
    # Pure ellipsis breath span
    assert apply_moaning_pattern_c("……") == "🥵……🥵"
    # Ignored symbols helper
    assert remove_ignored_symbols("あ♡ い ", ["♡"]) == "あい"

