"""Context window pressure model — assess how close to the limit."""

from __future__ import annotations

from vibecost.types.cost import PressureLevel


def compute_pressure(
    used_tokens: int,
    context_window: int,
) -> tuple[PressureLevel, float]:
    """Compute the context window pressure level and ratio.

    Pressure levels indicate how close the used tokens are to exceeding
    the model's context window:
        SAFE:      ratio < 0.65
        ELEVATED:  ratio < 0.80
        WARNING:   ratio < 0.90
        CRITICAL:  ratio < 1.00
        OVERFLOW:  ratio >= 1.00

    Args:
        used_tokens: Current token usage.
        context_window: Model's maximum context window size.

    Returns:
        Tuple of (PressureLevel, pressure_ratio).
        The ratio is used_tokens / context_window.
    """
    if context_window <= 0:
        return ("OVERFLOW", 1.0)

    ratio = used_tokens / context_window

    if ratio >= 1.0:
        return ("OVERFLOW", ratio)
    elif ratio >= 0.90:
        return ("CRITICAL", ratio)
    elif ratio >= 0.80:
        return ("WARNING", ratio)
    elif ratio >= 0.65:
        return ("ELEVATED", ratio)
    else:
        return ("SAFE", ratio)
