"""Tests for vibecost.tokenizers.calibration."""

from __future__ import annotations

from vibecost.tokenizers.calibration import apply_calibration
from vibecost.types.model import CalibrationFactor
from vibecost.types.scan import ContentProfile


class TestApplyCalibration:
    def test_no_profile_returns_raw(self):
        assert apply_calibration(100, None, CalibrationFactor()) == 100

    def test_no_calibration_returns_raw(self):
        profile = ContentProfile(
            english_ratio=0.5,
            code_ratio=0.3,
            cjk_ratio=0.1,
            json_ratio=0.1,
            total_chars=100,
        )
        assert apply_calibration(100, profile, None) == 100

    def test_both_none_returns_raw(self):
        assert apply_calibration(100, None, None) == 100

    def test_unity_factors_returns_same_count(self):
        profile = ContentProfile(
            english_ratio=1.0,
            total_chars=100,
        )
        cal = CalibrationFactor(english=1.0, code=1.0, cjk=1.0, json=1.0)
        assert apply_calibration(100, profile, cal) == 100

    def test_pure_english_with_calibration(self):
        profile = ContentProfile(
            english_ratio=1.0,
            total_chars=100,
        )
        cal = CalibrationFactor(english=0.8, code=1.0, cjk=1.0, json=1.0)
        assert apply_calibration(100, profile, cal) == 80

    def test_pure_code_calibration(self):
        profile = ContentProfile(
            code_ratio=1.0,
            total_chars=100,
        )
        cal = CalibrationFactor(english=1.0, code=0.75, cjk=1.0, json=1.0)
        assert apply_calibration(100, profile, cal) == 75

    def test_pure_cjk_calibration(self):
        profile = ContentProfile(
            cjk_ratio=1.0,
            total_chars=100,
        )
        cal = CalibrationFactor(english=1.0, code=1.0, cjk=0.5, json=1.0)
        assert apply_calibration(100, profile, cal) == 50

    def test_pure_json_calibration(self):
        profile = ContentProfile(
            json_ratio=1.0,
            total_chars=100,
        )
        cal = CalibrationFactor(english=1.0, code=1.0, cjk=1.0, json=0.9)
        assert apply_calibration(100, profile, cal) == 90

    def test_mixed_content(self):
        profile = ContentProfile(
            english_ratio=0.5,
            code_ratio=0.3,
            cjk_ratio=0.1,
            json_ratio=0.1,
            total_chars=100,
        )
        cal = CalibrationFactor(english=1.0, code=0.9, cjk=0.8, json=0.95)
        weighted = 0.5 * 1.0 + 0.3 * 0.9 + 0.1 * 0.8 + 0.1 * 0.95
        expected = round(100 * weighted)
        assert apply_calibration(100, profile, cal) == expected

    def test_zero_raw_tokens(self):
        profile = ContentProfile(
            english_ratio=0.5,
            code_ratio=0.5,
            total_chars=100,
        )
        cal = CalibrationFactor(english=0.5, code=0.5, cjk=1.0, json=1.0)
        assert apply_calibration(0, profile, cal) == 0

    def test_large_count(self):
        profile = ContentProfile(
            english_ratio=1.0,
            total_chars=1000,
        )
        cal = CalibrationFactor(english=1.25, code=1.0, cjk=1.0, json=1.0)
        assert apply_calibration(10_000, profile, cal) == 12_500

    def test_profile_with_partial_ratios(self):
        profile = ContentProfile(
            english_ratio=0.4,
            code_ratio=0.0,
            cjk_ratio=0.0,
            json_ratio=0.0,
            total_chars=50,
        )
        cal = CalibrationFactor(english=0.5, code=1.0, cjk=1.0, json=1.0)
        assert apply_calibration(100, profile, cal) == 20

    def test_default_factor_matches_no_calibration(self):
        profile = ContentProfile(
            english_ratio=0.5,
            code_ratio=0.3,
            cjk_ratio=0.1,
            json_ratio=0.1,
            total_chars=100,
        )
        default_cal = CalibrationFactor()
        result_with_default = apply_calibration(100, profile, default_cal)
        result_without = apply_calibration(100, profile, None)
        assert result_with_default == result_without
