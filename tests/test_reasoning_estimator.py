"""Tests for vibecost.simulation.reasoning_estimator."""

from __future__ import annotations

import pytest

from vibecost.simulation.reasoning_estimator import (
    infer_reasoning_profile,
    _count_pattern_matches,
    _is_likely_light,
)
from vibecost.types.simulation import THINKING_RATIOS


class TestCountPatternMatches:
    def test_no_matches(self):
        count = _count_pattern_matches("hello world", [r"\bpython\b", r"\btest\b"])
        assert count == 0

    def test_single_pattern_multiple_matches(self):
        count = _count_pattern_matches("prove A and prove B", [r"\bprove\b"])
        assert count == 2

    def test_multiple_patterns(self):
        count = _count_pattern_matches(
            "prove theorem derive",
            [r"\bprove\b", r"\btheorem\b", r"\bderive\b"],
        )
        assert count == 3

    def test_case_insensitive(self):
        count = _count_pattern_matches("Prove and PROVE", [r"\bprove\b"])
        assert count == 2

    def test_laTeX_pattern(self):
        count = _count_pattern_matches(r"Use \sum and \int", [r"\\[a-zA-Z]+"])
        assert count == 2

    def test_equation_pattern(self):
        count = _count_pattern_matches("x == y == z", [r"={2,}"])
        assert count == 2


class TestIsLikelyLight:
    def test_short_text_is_light(self):
        assert _is_likely_light("Who is the president?") is True

    def test_greeting_is_light(self):
        assert _is_likely_light("Hello, how are you?") is True

    def test_technical_long_is_not_light(self):
        # Long text (>=80 chars) with technical terms but no simple-Q patterns
        assert _is_likely_light(
            "I need to implement a function that recursively debugs the "
            "algorithm complexity and analyzes the Big-O notation."
        ) is False

    def test_long_simple_question_with_technical_terms(self):
        result = _is_likely_light(
            "How do I implement a recursive function that analyzes the "
            "time complexity of an algorithm in Python? I want to under"
        )
        # >=80 chars, starts with How (simple_question=True), but has
        # standard patterns (implement, function, complexity, algorithm)
        # so deep_count=0 and std_count>0 -> not light
        assert result is False

    def test_long_text_defaults_to_not_light(self):
        result = _is_likely_light("a" * 100)
        assert result is False


class TestInferReasoningProfile:
    def test_empty_text_returns_standard(self):
        assert infer_reasoning_profile("") == "STANDARD"
        assert infer_reasoning_profile("   ") == "STANDARD"

    def test_deep_profile_from_math_proof(self):
        text = (
            "We need to prove that P = NP. Let us derive this using "
            "induction. We start with the lemma that... Therefore "
            "by contradiction we can demonstrate that..."
        )
        # Count: prove(1) + derive(1) + induction(1) + lemma(1) + therefore(1)
        #       + contradiction(1) + demonstrate(1) = 7 deep patterns >= 2 => DEEP
        assert infer_reasoning_profile(text) == "DEEP"

    def test_deep_with_equations(self):
        text = "x = y = z and we need to prove the theorem using \\sum"
        assert infer_reasoning_profile(text) == "DEEP"

    def test_deep_with_optimal_derivation(self):
        text = "We must derive the optimal solution and prove it is correct."
        # derive(1) + optimal(1) + prove(1) = 3
        assert infer_reasoning_profile(text) == "DEEP"

    def test_standard_profile_from_code(self):
        text = (
            "I need to implement a recursive function that analyzes "
            "the time complexity of this algorithm. The interface "
            "should use async/await."
        )
        # implement(1) + function(1) + recursive(1) + complexity(1)
        # + algorithm(1) + interface(1) + async(1) + await(1) = 8 standard
        assert infer_reasoning_profile(text) == "STANDARD"

    def test_standard_from_class_design(self):
        text = (
            "Create a class that implements the factory design pattern "
            "with dependency injection."
        )
        assert infer_reasoning_profile(text) == "STANDARD"

    def test_standard_from_debugging(self):
        text = (
            "I need to debug this concurrency issue with async code that "
            "has a race condition. I will refactor the interface."
        )
        assert infer_reasoning_profile(text) == "STANDARD"

    def test_light_from_simple_question(self):
        text = "What is the weather like today?"
        assert infer_reasoning_profile(text) == "LIGHT"

    def test_light_from_greeting(self):
        text = "Hello, thanks for your help!"
        assert infer_reasoning_profile(text) == "LIGHT"

    def test_light_from_who_question(self):
        text = "Who wrote this book?"
        assert infer_reasoning_profile(text) == "LIGHT"

    def test_standard_as_default_fallback(self):
        text = (
            "The quick brown fox jumps over the lazy dog. The fox runs "
            "across the field and into the forest where it finds a"
        )
        assert infer_reasoning_profile(text) == "STANDARD"

    def test_thinking_ratios_mapping(self):
        """Verify THINKING_RATIOS has expected values."""
        assert THINKING_RATIOS["LIGHT"] == 0.5
        assert THINKING_RATIOS["STANDARD"] == 2.0
        assert THINKING_RATIOS["DEEP"] == 5.0
        assert THINKING_RATIOS["MAXIMUM"] == 12.0
