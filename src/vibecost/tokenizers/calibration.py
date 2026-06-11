"""Calibration — apply content-profile adjustments to raw token counts.

Different content types (english prose, code, CJK text, JSON) tokenize at
different rates for the same model.  A ``CalibrationFactor`` provides
per-type multipliers that ``apply_calibration`` uses together with a
``ContentProfile`` to produce a corrected token estimate.
"""

from __future__ import annotations

from vibecost.types.model import CalibrationFactor
from vibecost.types.scan import ContentProfile


def apply_calibration(
    raw_tokens: int,
    profile: ContentProfile | None,
    calibration: CalibrationFactor | None,
) -> int:
    """Apply content-profile calibration to a raw token count.

    If either *profile* or *calibration* is ``None`` the raw count is
    returned unchanged.

    The weighted multiplier is computed as:

        weighted = (english_ratio × calibration.english +
                    code_ratio    × calibration.code +
                    cjk_ratio     × calibration.cjk +
                    json_ratio    × calibration.json)

    The final count is ``round(raw_tokens × weighted)``.
    """
    if profile is None or calibration is None:
        return raw_tokens

    weighted = (
        profile.english_ratio * calibration.english
        + profile.code_ratio * calibration.code
        + profile.cjk_ratio * calibration.cjk
        + profile.json_ratio * calibration.json
    )
    return round(raw_tokens * weighted)
