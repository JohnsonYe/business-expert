"""Tests for buz_expert.review.analyzer -- Python AST + diff parser.

Covers:
  - File mode: parse a .py file, extract functions and classes
  - Filtering: skip short functions, trivial __init__, import-only
  - Syntax error fallback (raw text segment)
  - Directory mode with multiple files
"""

from __future__ import annotations

from pathlib import Path

import pytest

from buz_expert.review.analyzer import (
    _extract_segments_from_source,
    _filter_segments,
    _is_comment_only,
    _is_import_only,
    _is_too_short,
    _is_trivial_init,
    analyze,
)
from buz_expert.models import CodeSegment, SegmentType


# ── File mode: extract functions and classes ─────────────────────


class TestFileMode:
    """Test analyzing a single Python file to extract code segments."""

    def test_extracts_function(self, tmp_path: Path) -> None:
        py_file = tmp_path / "module.py"
        py_file.write_text(
            """\
def process_data(items):
    \"\"\"Process a list of items.\"\"\"
    results = []
    for item in items:
        results.append(item * 2)
    return results
""",
            encoding="utf-8",
        )

        segments = analyze(str(py_file))
        assert len(segments) == 1
        assert segments[0].name == "process_data"
        assert segments[0].segment_type == SegmentType.FUNCTION

    def test_extracts_class(self, tmp_path: Path) -> None:
        py_file = tmp_path / "models.py"
        py_file.write_text(
            """\
class OrderProcessor:
    \"\"\"Processes customer orders.\"\"\"

    def validate(self, order):
        return order is not None

    def execute(self, order):
        self.validate(order)
        return {"status": "done"}
""",
            encoding="utf-8",
        )

        segments = analyze(str(py_file))
        # Should extract the class
        class_segments = [s for s in segments if s.segment_type == SegmentType.CLASS]
        assert len(class_segments) == 1
        assert class_segments[0].name == "OrderProcessor"

    def test_extracts_multiple_functions(self, tmp_path: Path) -> None:
        py_file = tmp_path / "utils.py"
        py_file.write_text(
            """\
def func_a():
    \"\"\"Function A.\"\"\"
    result = 1 + 2
    return result

def func_b():
    \"\"\"Function B.\"\"\"
    result = 3 + 4
    return result

def func_c():
    \"\"\"Function C.\"\"\"
    result = 5 + 6
    return result
""",
            encoding="utf-8",
        )

        segments = analyze(str(py_file))
        names = {s.name for s in segments}
        assert "func_a" in names
        assert "func_b" in names
        assert "func_c" in names

    def test_file_mode_marks_segments_as_new(self, tmp_path: Path) -> None:
        py_file = tmp_path / "module.py"
        py_file.write_text(
            """\
def my_func():
    \"\"\"A function.\"\"\"
    x = 1
    return x
""",
            encoding="utf-8",
        )

        segments = analyze(str(py_file))
        assert len(segments) == 1
        assert segments[0].is_new is True

    def test_non_python_file_skipped(self, tmp_path: Path) -> None:
        txt_file = tmp_path / "readme.txt"
        txt_file.write_text("This is not Python.", encoding="utf-8")

        segments = analyze(str(txt_file))
        assert segments == []

    def test_nonexistent_path_returns_empty(self) -> None:
        segments = analyze("/nonexistent/path/file.py")
        assert segments == []


# ── Filtering: skip trivial segments ─────────────────────────────


class TestFiltering:
    """Test that trivial segments are filtered out."""

    def test_short_function_skipped(self, tmp_path: Path) -> None:
        py_file = tmp_path / "short.py"
        py_file.write_text(
            """\
def tiny():
    pass

def normal_function():
    \"\"\"Has enough lines to be reviewed.\"\"\"
    x = compute_something()
    y = transform(x)
    return y
""",
            encoding="utf-8",
        )

        segments = analyze(str(py_file))
        names = {s.name for s in segments}
        # "tiny" is only 2 lines, should be filtered
        assert "tiny" not in names
        assert "normal_function" in names

    def test_trivial_init_skipped(self) -> None:
        segment = CodeSegment(
            file_path="test.py",
            segment_type=SegmentType.FUNCTION,
            name="__init__",
            source_code="""\
def __init__(self, name, value):
    self.name = name
    self.value = value
    self.active = True
""",
            start_line=1,
            end_line=4,
        )
        assert _is_trivial_init(segment) is True

    def test_nontrivial_init_not_skipped(self) -> None:
        segment = CodeSegment(
            file_path="test.py",
            segment_type=SegmentType.FUNCTION,
            name="__init__",
            source_code="""\
def __init__(self, config):
    self.config = config
    if config.debug:
        self.logger = setup_logger()
    self.connect()
""",
            start_line=1,
            end_line=5,
        )
        assert _is_trivial_init(segment) is False

    def test_import_only_segment_skipped(self) -> None:
        segment = CodeSegment(
            file_path="test.py",
            segment_type=SegmentType.MODULE,
            name="imports",
            source_code="""\
import os
import sys
from pathlib import Path
""",
            start_line=1,
            end_line=3,
        )
        assert _is_import_only(segment) is True

    def test_comment_only_segment_skipped(self) -> None:
        segment = CodeSegment(
            file_path="test.py",
            segment_type=SegmentType.MODULE,
            name="comments",
            source_code="""\
# This is a comment
# Another comment
# And another
""",
            start_line=1,
            end_line=3,
        )
        assert _is_comment_only(segment) is True

    def test_non_init_function_not_trivial(self) -> None:
        segment = CodeSegment(
            file_path="test.py",
            segment_type=SegmentType.FUNCTION,
            name="process",
            source_code="""\
def process(self):
    self.x = 1
    self.y = 2
""",
            start_line=1,
            end_line=3,
        )
        assert _is_trivial_init(segment) is False

    def test_class_segment_not_trivial_init(self) -> None:
        segment = CodeSegment(
            file_path="test.py",
            segment_type=SegmentType.CLASS,
            name="__init__",
            source_code="class Foo:\n    pass\n    pass\n",
            start_line=1,
            end_line=3,
        )
        assert _is_trivial_init(segment) is False

    def test_is_too_short(self) -> None:
        short = CodeSegment(
            file_path="t.py",
            segment_type=SegmentType.FUNCTION,
            name="f",
            source_code="def f():\n    pass",
            start_line=1,
            end_line=2,
        )
        assert _is_too_short(short) is True

        long_enough = CodeSegment(
            file_path="t.py",
            segment_type=SegmentType.FUNCTION,
            name="f",
            source_code="def f():\n    x = 1\n    return x",
            start_line=1,
            end_line=3,
        )
        assert _is_too_short(long_enough) is False


# ── Syntax error fallback ────────────────────────────────────────


class TestSyntaxErrorFallback:
    """Test that files with syntax errors fall back to a raw text segment."""

    def test_syntax_error_returns_module_segment(self, tmp_path: Path) -> None:
        py_file = tmp_path / "broken.py"
        py_file.write_text(
            """\
def broken_function(
    # Missing closing paren and colon
    x = 1
    y = 2
    z = x + y
    return z
""",
            encoding="utf-8",
        )

        segments = analyze(str(py_file))
        # Should fall back to MODULE segment with full file content
        assert len(segments) == 1
        assert segments[0].segment_type == SegmentType.MODULE
        assert segments[0].name == "broken"  # stem of filename

    def test_extract_segments_syntax_error_fallback(self) -> None:
        bad_source = "def foo(\n    # broken\n    x = 1\n    y = 2\n"
        segments = _extract_segments_from_source(bad_source, "test.py")
        assert len(segments) == 1
        assert segments[0].segment_type == SegmentType.MODULE


# ── Directory mode ───────────────────────────────────────────────


class TestDirectoryMode:
    """Test analyzing a directory recursively for Python files."""

    def test_finds_files_in_directory(self, tmp_path: Path) -> None:
        (tmp_path / "a.py").write_text(
            """\
def func_a():
    \"\"\"A function.\"\"\"
    result = compute()
    return result
""",
            encoding="utf-8",
        )
        (tmp_path / "b.py").write_text(
            """\
def func_b():
    \"\"\"B function.\"\"\"
    result = compute()
    return result
""",
            encoding="utf-8",
        )

        segments = analyze(str(tmp_path))
        names = {s.name for s in segments}
        assert "func_a" in names
        assert "func_b" in names

    def test_finds_files_in_subdirectories(self, tmp_path: Path) -> None:
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "nested.py").write_text(
            """\
def nested_func():
    \"\"\"Nested function.\"\"\"
    x = 1
    return x
""",
            encoding="utf-8",
        )

        segments = analyze(str(tmp_path))
        names = {s.name for s in segments}
        assert "nested_func" in names

    def test_skips_non_python_files_in_directory(self, tmp_path: Path) -> None:
        (tmp_path / "readme.md").write_text("# README", encoding="utf-8")
        (tmp_path / "code.py").write_text(
            """\
def real_code():
    \"\"\"Real Python code.\"\"\"
    x = 1
    return x
""",
            encoding="utf-8",
        )

        segments = analyze(str(tmp_path))
        assert len(segments) == 1
        assert segments[0].name == "real_code"

    def test_empty_directory_returns_empty(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        segments = analyze(str(empty))
        assert segments == []
