"""Tests for vibecost.scanner.binary_detector."""

from __future__ import annotations

import struct

from vibecost.scanner.binary_detector import (
    BINARY_EXTENSIONS,
    TEXT_EXTENSIONS,
    is_binary_file,
    is_text_extension,
)


class TestIsBinaryFile:
    def test_png_extension(self, tmp_path):
        f = tmp_path / "image.png"
        f.write_text("fake png")
        assert is_binary_file(str(f)) is True

    def test_jpg_extension(self, tmp_path):
        f = tmp_path / "photo.jpg"
        f.write_text("fake jpg")
        assert is_binary_file(str(f)) is True

    def test_jpeg_extension(self, tmp_path):
        f = tmp_path / "photo.jpeg"
        f.write_text("fake jpeg")
        assert is_binary_file(str(f)) is True

    def test_pdf_extension(self, tmp_path):
        f = tmp_path / "doc.pdf"
        f.write_text("fake pdf")
        assert is_binary_file(str(f)) is True

    def test_zip_extension(self, tmp_path):
        f = tmp_path / "archive.zip"
        f.write_text("fake zip")
        assert is_binary_file(str(f)) is True

    def test_py_file_is_text(self, tmp_path):
        f = tmp_path / "script.py"
        f.write_text("print('hello')")
        assert is_binary_file(str(f)) is False

    def test_txt_file_is_text(self, tmp_path):
        f = tmp_path / "notes.txt"
        f.write_text("Some text")
        assert is_binary_file(str(f)) is False

    def test_md_file_is_text(self, tmp_path):
        f = tmp_path / "readme.md"
        f.write_text("# Title")
        assert is_binary_file(str(f)) is False

    def test_png_magic_bytes(self, tmp_path):
        f = tmp_path / "unknown.png"
        f.write_bytes(b"\x89PNG\r\n\x1a\n" + b"some data")
        assert is_binary_file(str(f)) is True

    def test_jpeg_magic_bytes(self, tmp_path):
        f = tmp_path / "unknown.jpeg"
        f.write_bytes(b"\xff\xd8\xff\xe0" + b"some data")
        assert is_binary_file(str(f)) is True

    def test_pdf_magic_bytes(self, tmp_path):
        f = tmp_path / "unknown.pdf"
        f.write_bytes(b"%PDF-1.4\n" + b"some data")
        assert is_binary_file(str(f)) is True

    def test_zip_magic_bytes(self, tmp_path):
        f = tmp_path / "unknown.zip"
        f.write_bytes(b"PK\x03\x04" + b"archive data")
        assert is_binary_file(str(f)) is True

    def test_null_byte_detected_as_binary(self, tmp_path):
        f = tmp_path / "unknown.bin"
        f.write_bytes(b"text\x00more text")
        assert is_binary_file(str(f)) is True

    def test_text_without_extension_and_no_null(self, tmp_path):
        f = tmp_path / "LICENSE"
        f.write_text("MIT License\nCopyright (c) 2024\n")
        assert is_binary_file(str(f)) is False

    def test_non_existent_file_returns_true(self):
        assert is_binary_file("/nonexistent/path/file.xyz") is True

    def test_non_existent_known_extension(self):
        assert is_binary_file("/nonexistent/image.png") is True

    def test_all_binary_extensions_return_true(self, tmp_path):
        lowercase_binary_exts = [e for e in BINARY_EXTENSIONS if e == e.lower()]
        for ext in lowercase_binary_exts[:10]:
            f = tmp_path / f"file{ext}"
            f.write_text("content")
            assert is_binary_file(str(f)) is True, f"Expected {ext} to be binary"

    def test_all_text_extensions_return_false(self, tmp_path):
        for ext in list(TEXT_EXTENSIONS)[:10]:
            f = tmp_path / f"file{ext}"
            f.write_text("content")
            assert is_binary_file(str(f)) is False, f"Expected {ext} to be text"


class TestIsTextExtension:
    def test_py_is_text(self):
        assert is_text_extension(".py") is True
        assert is_text_extension(".PY") is True

    def test_png_is_binary(self):
        assert is_text_extension(".png") is False
        assert is_text_extension(".PNG") is False

    def test_unknown_extension(self):
        assert is_text_extension(".xyz") is None

    def test_no_extension(self):
        assert is_text_extension("") is None

    def test_dot_only(self):
        assert is_text_extension(".") is None

    def test_common_text_extensions(self):
        text_exts = [".py", ".js", ".ts", ".md", ".txt", ".json", ".yaml", ".html"]
        for ext in text_exts:
            assert is_text_extension(ext) is True, f"Expected {ext} to be text"

    def test_common_binary_extensions(self):
        bin_exts = [".png", ".jpg", ".jpeg", ".pdf", ".zip", ".exe", ".so", ".pyc"]
        for ext in bin_exts:
            assert is_text_extension(ext) is False, f"Expected {ext} to be binary"
