"""note.com R18 voice generation specification pipeline."""

from .extractor import extract_novel_to_job, split_to_80_chars
from .moaning_rules import MoaningApplyReport, apply_moaning_rules, detect_condition2_spans
from .schema import Chunk, ScriptJob, Span, SpeakerSpec
from .transforms import (
    apply_moaning_pattern_c,
    apply_provisional_transforms,
    find_unregistered_censored_chars,
)
from .verifier import ContentVerificationReport, StructuralVerificationReport

__all__ = [
    "Chunk",
    "ContentVerificationReport",
    "MoaningApplyReport",
    "ScriptJob",
    "Span",
    "SpeakerSpec",
    "StructuralVerificationReport",
    "apply_moaning_pattern_c",
    "apply_moaning_rules",
    "apply_provisional_transforms",
    "detect_condition2_spans",
    "extract_novel_to_job",
    "find_unregistered_censored_chars",
    "split_to_80_chars",
]

