"""Provider-specific heuristic token estimators.

Used when no real tokenizer is available (e.g. Gemini, Qwen, Cohere, GLM).
Each estimator approximates token counts based on character-level heuristics
reported or implied by the respective provider.
"""

from __future__ import annotations


def count_gemini(text: str) -> int:
    """Gemini token estimate: char_count / 3.5.

    Google reports an average of ~3.5 characters per token for Gemini models.
    """
    return max(1, round(len(text) / 3.5))


def count_qwen(text: str) -> int:
    """Qwen token estimate with better CJK handling.

    For each character:
      - ord > 127 (CJK / wide): 0.7 token
      - otherwise:               0.25 token
    """
    total = 0.0
    for ch in text:
        total += 0.7 if ord(ch) > 127 else 0.25
    return max(1, round(total))


def count_cohere(text: str) -> int:
    """Cohere token estimate.

    Cohere uses a 256k vocabulary and reportedly produces ~15% fewer tokens
    than cl100k-base.  Approximation: ``len(text) / 5 * 0.85``.
    """
    return max(1, round(len(text) / 5 * 0.85))


def count_glm(text: str) -> int:
    """GLM-4 token estimate: char_count / 2.5 (CJK-optimized)."""
    return max(1, round(len(text) / 2.5))


def count_cl100k_approx(text: str) -> int:
    """cl100k_base approximation for general-purpose use.

    For each character:
      - ord > 127 (wide): 0.5 token
      - otherwise:        0.25 token
    """
    total = 0.0
    for ch in text:
        total += 0.5 if ord(ch) > 127 else 0.25
    return max(1, round(total))


def count_universal(text: str) -> int:
    """Universal fallback: ``max(1, len(text) // 4)``."""
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

def heuristic_count(text: str, model_id: str) -> int | None:
    """Route *model_id* to the appropriate heuristic estimator.

    Returns ``None`` when no heuristic is registered for the model, allowing
    the caller to fall back to ``count_universal``.
    """
    lower = model_id.lower()

    if lower.startswith("gemini"):
        return count_gemini(text)
    if lower.startswith("qwen"):
        return count_qwen(text)
    if lower.startswith("command"):
        return count_cohere(text)
    if lower.startswith("glm"):
        return count_glm(text)

    return None
