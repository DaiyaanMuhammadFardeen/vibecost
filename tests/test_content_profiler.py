"""Tests for vibecost.scanner.content_profiler."""

from __future__ import annotations

from vibecost.scanner.content_profiler import (
    _CONTENT_TYPE_MAP,
    classify_content_type,
    profile_content,
)
from vibecost.types.scan import ContentProfile


class TestProfileContent:
    def test_english_text(self):
        profile = profile_content("Hello world. This is a test.")
        assert profile.english_ratio > 0.5
        assert profile.total_chars == 28

    def test_code_content(self):
        code = 'def hello():\n    print("hello")\n    return 42\n'
        profile = profile_content(code)
        assert profile.code_ratio > 0.3
        assert profile.total_chars == len(code)

    def test_cjk_only(self):
        text = "你好世界"
        profile = profile_content(text)
        assert profile.cjk_ratio > 0.5
        assert profile.cjk_chars == len(text)

    def test_json_content(self):
        json_text = '{"key": "value", "count": 42}'
        profile = profile_content(json_text)
        assert profile.json_ratio > 0.3

    def test_empty_string(self):
        profile = profile_content("")
        assert profile.total_chars == 0
        assert profile.english_ratio == 0.0
        assert profile.code_ratio == 0.0
        assert profile.cjk_ratio == 0.0
        assert profile.json_ratio == 0.0

    def test_mixed_content(self):
        mixed = (
            "Hello world\n"
            'def add(a, b):\n'
            '    return a + b\n'
            "你好世界\n"
            '{"status": "ok"}\n'
        )
        profile = profile_content(mixed)
        assert profile.english_ratio > 0
        assert profile.code_ratio > 0
        assert profile.cjk_ratio > 0
        assert profile.json_ratio > 0

    def test_ratios_are_non_negative_and_bounded(self):
        texts = [
            "Hello world" * 10,
            'def foo():\n    pass\n' * 10,
            "你好世界" * 10,
            '{"a": 1}\n' * 10,
            "Hello\nprint(1)\n你好\n" '{"x": 1}\n',
        ]
        for text in texts:
            profile = profile_content(text)
            for ratio in (profile.english_ratio, profile.code_ratio, profile.cjk_ratio, profile.json_ratio):
                assert 0.0 <= ratio <= 2.0, (
                    f"Ratio {ratio} out of bounds for {text!r}"
                )

    def test_empty_string_ratios(self):
        profile = profile_content("")
        assert profile.english_ratio == 0.0
        assert profile.code_ratio == 0.0
        assert profile.cjk_ratio == 0.0
        assert profile.json_ratio == 0.0

    def test_ratios_never_negative(self):
        texts = ["", "a", "hello", "你好", "def f(): pass\n" * 5, '{"x":1}' * 5]
        for text in texts:
            profile = profile_content(text)
            assert profile.english_ratio >= 0
            assert profile.code_ratio >= 0
            assert profile.cjk_ratio >= 0
            assert profile.json_ratio >= 0

    def test_other_chars_positive(self):
        text = "hello!!! 12345 ***"
        profile = profile_content(text)
        assert profile.other_chars >= 0

    def test_content_type_hint_accepted(self):
        profile = profile_content("if True:\n    pass", content_type="python")
        assert isinstance(profile, ContentProfile)
        assert profile.code_ratio > 0

    def test_dominant_type_english(self):
        profile = profile_content("Hello world. This is a test.")
        assert profile.dominant == "english"

    def test_dominant_type_code(self):
        code = "def hello():\n    print('hi')\n    return 0\n"
        profile = profile_content(code)
        assert profile.dominant == "code"

    def test_dominant_type_json(self):
        profile = profile_content('{"status": "ok", "code": 200}')
        assert profile.json_ratio > 0

    def test_dominant_type_cjk(self):
        profile = profile_content("你好世界，这是一段中文")
        assert profile.dominant == "cjk"

    def test_code_line_heuristics_semicolon(self):
        profile = profile_content("x = 1;\ny = 2;")
        assert profile.code_ratio > 0

    def test_code_line_heuristics_braces(self):
        profile = profile_content("if True:\n    pass\n    {")
        assert profile.code_ratio > 0

    def test_code_line_heuristics_indentation(self):
        profile = profile_content("    x = 1\n    y = 2\n")
        assert profile.code_ratio > 0

    def test_code_line_heuristics_operators(self):
        profile = profile_content("x == 1\ny != 2\nz >= 3\n")
        assert profile.code_ratio > 0

    def test_code_line_heuristics_keywords(self):
        profile = profile_content("if x > 0:\n    return x\n")
        assert profile.code_ratio > 0


class TestClassifyContentType:
    def test_python(self):
        assert classify_content_type("/path/to/script.py") == "python"

    def test_javascript(self):
        assert classify_content_type("/path/to/app.js") == "javascript"

    def test_typescript(self):
        assert classify_content_type("/path/to/component.ts") == "typescript"

    def test_markdown(self):
        assert classify_content_type("/path/to/readme.md") == "markdown"

    def test_json(self):
        assert classify_content_type("/path/to/data.json") == "json"

    def test_yaml(self):
        assert classify_content_type("/path/to/config.yaml") == "yaml"
        assert classify_content_type("/path/to/config.yml") == "yaml"

    def test_html(self):
        assert classify_content_type("/path/to/index.html") == "html"

    def test_css(self):
        assert classify_content_type("/path/to/style.css") == "css"

    def test_shell(self):
        assert classify_content_type("/path/to/script.sh") == "shell"

    def test_rust(self):
        assert classify_content_type("/path/to/main.rs") == "rust"

    def test_golang(self):
        assert classify_content_type("/path/to/main.go") == "golang"

    def test_java(self):
        assert classify_content_type("/path/to/Main.java") == "java"

    def test_cpp(self):
        assert classify_content_type("/path/to/main.cpp") == "cpp"

    def test_no_extension(self):
        assert classify_content_type("/path/to/LICENSE") == "unknown"

    def test_unknown_extension(self):
        assert classify_content_type("/path/to/file.xyz") == "xyz"

    def test_case_insensitive(self):
        assert classify_content_type("/path/to/Script.PY") == "python"
        assert classify_content_type("/path/to/File.JSON") == "json"
        assert classify_content_type("/path/to/README.MD") == "markdown"

    def test_all_mapped_extensions(self):
        for ext, expected in _CONTENT_TYPE_MAP.items():
            result = classify_content_type(f"/path/to/file{ext}")
            assert result == expected, f"Expected {ext} -> {expected}, got {result}"
