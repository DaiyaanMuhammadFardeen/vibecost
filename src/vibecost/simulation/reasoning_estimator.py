"""Reasoning profile inference — analyze text for reasoning depth."""

from __future__ import annotations

import re

from vibecost.types.simulation import ReasoningProfile


# Deep reasoning patterns: complex math, proofs, multi-step logic
_DEEP_PATTERNS = [
    r"={2,}",           # equations (e.g., "x = y = z")
    r"\\[a-zA-Z]+",     # LaTeX commands (e.g., \sum, \int, \frac)
    r"\bprove\b",       # proof indicators
    r"\bderive\b",      # derivation
    r"\boptimal\b",     # optimization
    r"\btherefore\b",   # logical conclusion
    r"\blemma\b",       # mathematical lemma
    r"\btheorem\b",     # theorem
    r"\bconjecture\b",  # conjecture
    r"\binduction\b",   # inductive proof
    r"\bcontradiction\b",  # proof by contradiction
    r"\bw\.l\.o\.g\b",  # without loss of generality
    r"\bQ\.E\.D\.?\b",  # end of proof
    r"\bdemonstrate\b",  # demonstration
]

# Standard reasoning patterns: code, technical analysis, structured thinking
_STANDARD_PATTERNS = [
    r"\bfunction\b",
    r"\bclass\b",
    r"\bimplement\b",
    r"\banalyze\b",
    r"\bcompare\b",
    r"\boptimize\b",
    r"\brefactor\b",
    r"\bdebug\b",
    r"\balgorithm\b",
    r"\bcomplexity\b",
    r"\bBig-O\b",
    r"\bO\(1\)\b",
    r"\bO\(n\)\b",
    r"\btime complexity\b",
    r"\bspace complexity\b",
    r"\brecursive\b",
    r"\biterate\b",
    r"\bdesign pattern\b",
    r"\barchitecture\b",
    r"\bdependency\b",
    r"\binterface\b",
    r"\binheritance\b",
    r"\bpolymorphism\b",
    r"\bencapsulation\b",
    r"\babstract\b",
    r"\bconcurrency\b",
    r"\bparallel\b",
    r"\basync\b",
    r"\bawait\b",
]


def _count_pattern_matches(text: str, patterns: list[str]) -> int:
    """Count total pattern matches in text."""
    count = 0
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        count += len(matches)
    return count


def _is_likely_light(text: str) -> bool:
    """Check if text appears to be simple Q&A (light reasoning).

    Light texts are typically short, have few technical terms,
    and contain simple question patterns.
    """
    if len(text) < 80:
        return True

    # Check for simple question patterns without complex technical content
    simple_question = bool(re.search(r"^(Who|What|When|Where|Why|How)\b", text.strip(), re.IGNORECASE))
    greeting = bool(re.search(r"\b(hello|hi|hey|thanks|thank you)\b", text, re.IGNORECASE))

    # Count technical depth
    deep_count = _count_pattern_matches(text, _DEEP_PATTERNS)
    std_count = _count_pattern_matches(text, _STANDARD_PATTERNS)

    if (simple_question or greeting) and deep_count == 0 and std_count == 0:
        return True

    return False


def infer_reasoning_profile(text: str) -> ReasoningProfile:
    """Analyze text patterns to infer the appropriate reasoning profile.

    Examines the input text for markers of different reasoning depths:
    - DEEP: Complex math, proofs, multi-step logical derivation
    - STANDARD: Code, technical analysis, structured thinking
    - LIGHT: Simple Q&A, greetings, basic queries

    Args:
        text: The input text (prompt, query, or content) to analyze.

    Returns:
        The inferred ReasoningProfile literal.
    """
    if not text or not text.strip():
        return "STANDARD"

    # Check for deep reasoning patterns first (highest threshold)
    deep_count = _count_pattern_matches(text, _DEEP_PATTERNS)
    if deep_count >= 2:
        return "DEEP"

    # Check for light reasoning patterns
    if _is_likely_light(text):
        return "LIGHT"

    # Check for standard reasoning patterns
    std_count = _count_pattern_matches(text, _STANDARD_PATTERNS)
    if std_count >= 1:
        return "STANDARD"

    # Default
    return "STANDARD"
