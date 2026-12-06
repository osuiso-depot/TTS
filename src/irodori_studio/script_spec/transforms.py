"""Text transformation rules implementing Sections 3 & 6 of the note.com Irodori specification."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Section 6.5 & 3.2 Kiss sound tokens (sorted longest-first for greedy matching)
KISS_TOKENS_BASE: tuple[str, ...] = (
    "くちゅくちゅ",
    "じゅるるる",
    "れろれろ",
    "ぺろぺろ",
    "じゅるる",
    "ちゅぷ",
    "ちゅぱ",
    "ちゅる",
    "ぷちゅ",
    "むちゅ",
    "ぬちゅ",
    "くちゅ",
    "じゅる",
    "じゅぷ",
    "じゅぽ",
    "ちゅ",
    "れろ",
    "ぺろ",
)

# Section 6.5 accompanying vocalizations (line of only these is NOT an sfx span)
SFX_LEAK_VOICES_BASE: tuple[str, ...] = (
    "んー",
    "んっ",
    "ふー",
    "ふっ",
    "はぁ",
    "あっ",
    "ん",
    "ふ",
    "あ",
)

# Suffixes allowed on kiss tokens per Section 6.5: う/ぁ, ッ/っ, ー/～
_KISS_TOKEN_PATTERN = (
    "(?:"
    + "|".join(re.escape(tok) for tok in KISS_TOKENS_BASE)
    + ")[うぁ]?[ッっ]*[ー～]*"
)

# Cluster of 1+ adjacent kiss tokens
_KISS_CLUSTER_RE = re.compile(f"(?:{_KISS_TOKEN_PATTERN})+")

# Section 3.2 delimiters
KISS_DELIMITERS = set("、・…‥。！？!?♡♥ \t\r\n\u3000")

# Section 6.2 censored circle characters
CENSORED_CIRCLE_RE = re.compile(r"[〇○◯]")

# Section 6.4 Oho-goe clause regex:
# Entire clause is ん? + オ/お + ホ/ほ + optional ォ/ぉ + ッ/っ + preserved trailing ー/…/etc.
_OHO_CLAUSE_RE = re.compile(r"^ん?[オお][ホほ][ォぉ]?[ッっ]([ー〜…‥！？!?]*)$")

# Section 6.4 repeated "ちゅっちゅっ..." cluster (explicitly excludes ちゅぷっ)
_CHU_REPEAT_RE = re.compile(r"(ちゅ[ッっ]?(?:ちゅ[ッっ]?)+)")

# Section 3.3 Pattern C clause delimiter runs: … / 。 / ！ / ？ repeated, plus optional trailing 、
_PATTERN_C_DELIM_RE = re.compile(r"([…。！？]+、?)")

# Section 6.1 80-char splitting punctuation
_SPLIT_PUNCT_RE = re.compile(r"([^。！？…、]*[。！？…、]+|[^。！？…、]+)")


def strip_whitespace(text: str) -> str:
    """Remove all half-width and full-width whitespace (Section 6.1 & 6.3)."""
    return re.sub(r"[\s\u3000]+", "", text)


def split_to_80_chars(text: str, max_len: int = 80) -> list[str]:
    """Split text into <=80-char chunks after 。！？…、 boundaries (Section 6.1)."""
    compact = strip_whitespace(text)
    if not compact:
        return []
    if len(compact) <= max_len:
        return [compact]

    pieces = [m.group(0) for m in _SPLIT_PUNCT_RE.finditer(compact) if m.group(0)]
    chunks: list[str] = []
    buf = ""
    for piece in pieces:
        if not buf:
            buf = piece
        elif len(buf) + len(piece) <= max_len:
            buf += piece
        else:
            chunks.append(buf)
            buf = piece
    if buf:
        chunks.append(buf)
    return chunks


def normalize_censored_circles(text: str) -> str:
    """Unify ◯ (U+25EF) to 〇 (U+3007) as the very first replacement step (Section 6.2)."""
    return text.replace("\u25ef", "\u3007")


def apply_replacement_table(text: str, replacement_table: dict[str, str]) -> str:
    """Apply Section 6.2 replacement table (longest keys first after unifying ◯→〇)."""
    out = normalize_censored_circles(text)
    if not replacement_table:
        return out
    normalized_pairs = sorted(
        ((normalize_censored_circles(k), v) for k, v in replacement_table.items() if k),
        key=lambda kv: len(kv[0]),
        reverse=True,
    )
    for src, dst in normalized_pairs:
        out = out.replace(src, dst)
    return out


def find_unregistered_censored_chars(text: str) -> list[str]:
    """Return snippets around any remaining 〇/○/◯ characters after replacement (Section 6.2)."""
    hits: list[str] = []
    for match in CENSORED_CIRCLE_RE.finditer(text):
        start = max(0, match.start() - 4)
        end = min(len(text), match.end() + 4)
        snippet = text[start:end]
        if snippet not in hits:
            hits.append(snippet)
    return hits


def insert_kiss_emojis(text: str, *, is_sfx_span: bool = False) -> str:
    """Prepend 👅 to each kiss-sound cluster (Section 3.2).

    - In `sfx` spans, all clusters are tagged.
    - In `line`/`thought` spans, only clusters bounded on both sides by delimiters or string edges
      are tagged to avoid false matches inside ordinary words.
    - If `ん` directly precedes the cluster and sits at start or right after a delimiter,
      👅 is placed before `ん`.
    """
    if not text:
        return text

    out_parts: list[str] = []
    cursor = 0
    n = len(text)

    for match in _KISS_CLUSTER_RE.finditer(text):
        start, end = match.start(), match.end()
        if start < cursor:
            continue

        # Check if preceded by a leading 'ん' at string start or right after delimiter
        eff_start = start
        if start >= 1 and text[start - 1] == "ん":
            if start - 1 == 0 or text[start - 2] in KISS_DELIMITERS:
                eff_start = start - 1

        if not is_sfx_span:
            left_ok = eff_start == 0 or text[eff_start - 1] in KISS_DELIMITERS
            right_ok = end == n or text[end] in KISS_DELIMITERS
            if not (left_ok and right_ok):
                continue

        # Avoid double-inserting if 👅 already precedes eff_start
        already_tagged = eff_start >= 1 and text[eff_start - 1] == "👅"
        out_parts.append(text[cursor:eff_start])
        if not already_tagged:
            out_parts.append("👅")
        out_parts.append(text[eff_start:end])
        cursor = end

    out_parts.append(text[cursor:])
    return "".join(out_parts)


def remove_ignored_symbols(text: str, ignore_symbols: list[str]) -> str:
    """Strip configured non-spoken symbols and whitespace (Section 6.3)."""
    out = text
    for sym in ignore_symbols:
        if sym:
            out = out.replace(sym, "")
    return strip_whitespace(out)


def rewrite_oho_and_chu(chunk_text: str) -> str:
    """Apply Section 6.4 rewrites in exact order:
    1. Oho-goe clause rewrite -> んほぉっ...
    2. Standalone single ちゅっ / 👅ちゅっ -> んちゅっ / 👅んちゅっ
    3. Repeated ちゅっちゅっ... bounded by delimiters/edges/👅 -> prepend ん (excludes ちゅぷっ)
    """
    if not chunk_text:
        return chunk_text

    # 1. Oho-goe per '、'-separated clause
    clauses = chunk_text.split("、")
    rewritten_clauses: list[str] = []
    for clause in clauses:
        m = _OHO_CLAUSE_RE.match(clause)
        if m:
            rewritten_clauses.append(f"んほぉっ{m.group(1)}")
        else:
            rewritten_clauses.append(clause)
    out = "、".join(rewritten_clauses)

    # 2. Standalone single ちゅっ
    if out == "ちゅっ":
        return "んちゅっ"
    if out == "👅ちゅっ":
        return "👅んちゅっ"

    # 3. Repeated ちゅっちゅっ...
    repeat_boundaries = KISS_DELIMITERS | {"👅"}
    parts: list[str] = []
    cursor = 0
    length = len(out)
    for m in _CHU_REPEAT_RE.finditer(out):
        s, e = m.start(), m.end()
        left_char = out[s - 1] if s > 0 else ""
        right_char = out[e] if e < length else ""
        # Skip if already preceded by 'ん' or immediately followed by 'ぷ' (e.g. ちゅぷっ)
        if left_char == "ん":
            continue
        if right_char == "ぷ":
            continue
        left_ok = s == 0 or left_char in repeat_boundaries
        right_ok = e == length or right_char in repeat_boundaries
        if not (left_ok and right_ok):
            continue
        parts.append(out[cursor:s])
        parts.append("ん")
        parts.append(m.group(0))
        cursor = e
    parts.append(out[cursor:])
    return "".join(parts)


@dataclass(frozen=True)
class ProvisionalTransformResult:
    """Result of applying Section 6.6 provisional chunk transforms to a single span."""

    chunks: list[str]
    unregistered_censored: list[str]


def apply_provisional_transforms(
    display_text: str,
    *,
    is_sfx_span: bool,
    replacement_table: dict[str, str],
    ignore_symbols: list[str],
    max_chunk_len: int = 80,
) -> ProvisionalTransformResult:
    """Apply Section 6.6 steps up to provisional chunks:
    1. Strip whitespace & provisional 80-char split
    2. 6.2 Replacements (◯→〇, replacement table, unregistered check)
    3. 3.2 Kiss emoji insertion (👅)
    4. 6.3 Remove non-spoken symbols & whitespace
    5. 6.4 Oho-goe -> standalone ちゅっ -> repeated ちゅっ
    Drop chunks that become empty after symbol removal (Section 6.1).
    """
    raw_chunks = split_to_80_chars(display_text, max_len=max_chunk_len)
    out_chunks: list[str] = []
    unregistered: list[str] = []

    for raw in raw_chunks:
        step2 = apply_replacement_table(raw, replacement_table)
        for u in find_unregistered_censored_chars(step2):
            if u not in unregistered:
                unregistered.append(u)
        step3 = insert_kiss_emojis(step2, is_sfx_span=is_sfx_span)
        step4 = remove_ignored_symbols(step3, ignore_symbols)
        if not step4:
            continue
        step5 = rewrite_oho_and_chu(step4)
        if step5:
            out_chunks.append(step5)

    return ProvisionalTransformResult(chunks=out_chunks, unregistered_censored=unregistered)


def apply_moaning_pattern_c(concatenated_synthesis_text: str) -> str:
    """Apply Section 3.3 Pattern C (🥵 at clause starts unless 👅 leads, and 🥵 at end).

    Example from note Section 3.3:
      Before: ……あっ、はぁ……やめて
      After:  🥵……あっ、はぁ……🥵やめて🥵
    """
    text = concatenated_synthesis_text.strip()
    if not text:
        return ""

    # Tokenize into alternating [content, delimiter, content, delimiter, ...]
    raw_tokens = [tok for tok in _PATTERN_C_DELIM_RE.split(text) if tok != ""]
    if not raw_tokens:
        return ""

    clauses: list[str] = []
    idx = 0
    leading_delim = ""

    # If the string begins with a delimiter run, attach it to the next clause (Section 3.3)
    if _PATTERN_C_DELIM_RE.fullmatch(raw_tokens[0]):
        leading_delim = raw_tokens[0]
        idx = 1

    while idx < len(raw_tokens):
        tok = raw_tokens[idx]
        if _PATTERN_C_DELIM_RE.fullmatch(tok):
            # Attach consecutive/trailing delimiter to previous clause if one exists
            if clauses:
                clauses[-1] += tok
            else:
                leading_delim += tok
            idx += 1
            continue

        clause = leading_delim + tok
        leading_delim = ""
        if idx + 1 < len(raw_tokens) and _PATTERN_C_DELIM_RE.fullmatch(raw_tokens[idx + 1]):
            clause += raw_tokens[idx + 1]
            idx += 2
        else:
            idx += 1
        clauses.append(clause)

    if leading_delim:
        # Entire text was only delimiters such as "……" (Section 4.2 A-type breath span)
        clauses.append(leading_delim)

    tagged: list[str] = []
    for clause in clauses:
        if clause.startswith("👅") or clause.startswith("🥵"):
            tagged.append(clause)
        else:
            tagged.append("🥵" + clause)

    result = "".join(tagged)
    if not result.endswith("🥵"):
        result += "🥵"
    return result

