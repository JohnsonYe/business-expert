"""Python code analyzer using AST and git diff parsing.

Extracts CodeSegment objects from Python files via three input modes:
- File mode: parse a single .py file
- Directory mode: recursively walk all .py files
- Diff mode: parse git diff output, identify modified functions/classes

No LLM calls -- this is pure code parsing.
"""

from __future__ import annotations

import ast
import logging
import re
import subprocess
from pathlib import Path

from unidiff import PatchSet

from buz_expert.models import CodeSegment, SegmentType

logger = logging.getLogger(__name__)

# Minimum number of lines for a segment to be worth reviewing.
_MIN_SEGMENT_LINES = 3


# ── Public API ───────────────────────────────────────────────────


def analyze(path: str, diff_mode: bool = False, cached: bool = False) -> list[CodeSegment]:
    """Main entry point.  Returns CodeSegment list from any input mode.

    Args:
        path: File path, directory path, or ignored when *diff_mode* is True.
        diff_mode: When True, run ``git diff`` and parse the output.
        cached: When True and *diff_mode*, use ``git diff --cached``.

    Returns:
        Filtered list of :class:`CodeSegment` objects.
    """
    if diff_mode:
        segments = _analyze_diff(cached=cached)
    else:
        target = Path(path)
        if target.is_file():
            segments = _analyze_file(target)
        elif target.is_dir():
            segments = _analyze_directory(target)
        else:
            logger.warning("Path does not exist: %s", path)
            return []

    return _filter_segments(segments)


# ── File mode ────────────────────────────────────────────────────


def _analyze_file(file_path: Path) -> list[CodeSegment]:
    """Parse a single Python file and extract top-level segments."""
    if file_path.suffix != ".py":
        logger.warning("Skipping non-Python file: %s", file_path)
        return []

    source = _read_file(file_path)
    if source is None:
        return []

    segments = _extract_segments_from_source(source, str(file_path))
    for seg in segments:
        # File mode treats everything as new analysis.
        seg.is_new = True
    return segments


# ── Directory mode ───────────────────────────────────────────────


def _analyze_directory(dir_path: Path) -> list[CodeSegment]:
    """Walk a directory recursively and parse every .py file."""
    segments: list[CodeSegment] = []
    py_files = sorted(dir_path.rglob("*.py"))
    if not py_files:
        logger.warning("No Python files found in: %s", dir_path)
    for py_file in py_files:
        segments.extend(_analyze_file(py_file))
    return segments


# ── Diff mode ────────────────────────────────────────────────────


def _analyze_diff(cached: bool = False) -> list[CodeSegment]:
    """Parse git diff output and return only segments that overlap changes."""
    diff_text = _run_git_diff(cached=cached)
    if not diff_text:
        logger.info("git diff returned no changes.")
        return []

    try:
        patch_set = PatchSet(diff_text)
    except Exception:
        logger.exception("Failed to parse git diff output with unidiff.")
        return []

    segments: list[CodeSegment] = []

    for patched_file in patch_set:
        file_path = patched_file.path
        if not file_path.endswith(".py"):
            logger.info("Skipping non-Python file in diff: %s", file_path)
            continue

        changed_lines = _get_changed_lines(patched_file)
        if not changed_lines:
            continue

        is_new_file = patched_file.is_added_file

        # Read the full current version of the file from disk so we can AST-parse it.
        full_path = Path(file_path)
        if not full_path.exists():
            # File may have been deleted in the diff -- nothing to analyze.
            logger.info("File no longer exists on disk: %s", file_path)
            continue

        source = _read_file(full_path)
        if source is None:
            continue

        all_segments = _extract_segments_from_source(source, file_path)

        if is_new_file:
            for seg in all_segments:
                seg.is_new = True
            segments.extend(all_segments)
        else:
            for seg in all_segments:
                if _segment_overlaps_lines(seg, changed_lines):
                    seg.is_modified = True
                    segments.append(seg)

    return segments


def _run_git_diff(cached: bool = False) -> str:
    """Execute ``git diff`` and return stdout."""
    cmd = ["git", "diff"]
    if cached:
        cmd.append("--cached")
    # Unified diff with enough context.
    cmd.extend(["-U3", "--no-color"])

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except FileNotFoundError:
        logger.error("git is not installed or not on PATH.")
        return ""
    except subprocess.TimeoutExpired:
        logger.error("git diff timed out.")
        return ""

    if result.returncode != 0:
        logger.error("git diff failed (exit %d): %s", result.returncode, result.stderr.strip())
        return ""

    return result.stdout


def _get_changed_lines(patched_file) -> set[int]:
    """Return the set of target (post-change) line numbers that were added or modified."""
    changed: set[int] = set()
    for hunk in patched_file:
        for line in hunk:
            # line.target_line_no is the line number in the new version.
            # We care about additions (+) and context lines that were modified.
            if line.is_added and line.target_line_no is not None:
                changed.add(line.target_line_no)
    return changed


def _segment_overlaps_lines(segment: CodeSegment, changed_lines: set[int]) -> bool:
    """Return True if any changed line falls within the segment's line range."""
    seg_range = range(segment.start_line, segment.end_line + 1)
    return any(ln in seg_range for ln in changed_lines)


# ── AST extraction ───────────────────────────────────────────────


def _extract_segments_from_source(source: str, file_path: str) -> list[CodeSegment]:
    """Parse source with AST and extract top-level functions and classes.

    On syntax error, falls back to returning the entire file as a MODULE segment.
    """
    try:
        tree = ast.parse(source, filename=file_path)
    except SyntaxError as exc:
        logger.warning("Syntax error in %s (%s) -- falling back to raw text.", file_path, exc.msg)
        return _fallback_raw_segment(source, file_path)

    source_lines = source.splitlines()
    segments: list[CodeSegment] = []

    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            segments.append(_node_to_segment(node, source_lines, file_path, SegmentType.FUNCTION))
        elif isinstance(node, ast.ClassDef):
            segments.append(_node_to_segment(node, source_lines, file_path, SegmentType.CLASS))

    return segments


def _node_to_segment(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    source_lines: list[str],
    file_path: str,
    segment_type: SegmentType,
) -> CodeSegment:
    """Convert an AST node to a CodeSegment."""
    start_line = node.lineno
    end_line = _node_end_line(node)

    # Extract the source code slice (1-indexed lines).
    code = "\n".join(source_lines[start_line - 1 : end_line])

    return CodeSegment(
        file_path=file_path,
        segment_type=segment_type,
        name=node.name,
        source_code=code,
        start_line=start_line,
        end_line=end_line,
    )


def _node_end_line(node: ast.AST) -> int:
    """Get the end line number for an AST node.

    ``ast.AST.end_lineno`` is available in Python 3.8+, but we fall back to
    walking child nodes if it's somehow missing.
    """
    if hasattr(node, "end_lineno") and node.end_lineno is not None:
        return node.end_lineno

    # Fallback: walk all children and take the maximum line number.
    max_line = getattr(node, "lineno", 1)
    for child in ast.walk(node):
        child_end = getattr(child, "end_lineno", None) or getattr(child, "lineno", 0)
        if child_end > max_line:
            max_line = child_end
    return max_line


def _fallback_raw_segment(source: str, file_path: str) -> list[CodeSegment]:
    """Return the entire file as a single MODULE-type segment (syntax-error fallback)."""
    lines = source.splitlines()
    if not lines:
        return []

    return [
        CodeSegment(
            file_path=file_path,
            segment_type=SegmentType.MODULE,
            name=Path(file_path).stem,
            source_code=source,
            start_line=1,
            end_line=len(lines),
        )
    ]


# ── Filtering ────────────────────────────────────────────────────


def _filter_segments(segments: list[CodeSegment]) -> list[CodeSegment]:
    """Apply all filtering rules to remove trivial segments."""
    return [
        seg
        for seg in segments
        if not _is_too_short(seg)
        and not _is_trivial_init(seg)
        and not _is_import_only(seg)
        and not _is_comment_only(seg)
    ]


def _is_too_short(segment: CodeSegment) -> bool:
    """Segments with fewer than 3 lines are not worth reviewing."""
    line_count = segment.end_line - segment.start_line + 1
    return line_count < _MIN_SEGMENT_LINES


def _is_trivial_init(segment: CodeSegment) -> bool:
    """Skip ``__init__`` methods whose body is only assignments (``self.x = ...``).

    We parse the segment source to check whether the function body contains
    only assignment statements (simple or annotated) and optionally a docstring.
    """
    if segment.segment_type != SegmentType.FUNCTION:
        return False
    if segment.name != "__init__":
        return False

    try:
        tree = ast.parse(segment.source_code)
    except SyntaxError:
        return False

    # The parse should yield a Module with one FunctionDef child.
    func_nodes = [
        n for n in ast.iter_child_nodes(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
    ]
    if not func_nodes:
        return False

    func = func_nodes[0]
    for stmt in func.body:
        # Allow docstrings (Expr containing a Constant string).
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        # Allow simple assignments: self.x = y
        if isinstance(stmt, ast.Assign):
            continue
        # Allow annotated assignments: self.x: int = y
        if isinstance(stmt, ast.AnnAssign):
            continue
        # Anything else means the __init__ is non-trivial.
        return False

    return True


def _is_import_only(segment: CodeSegment) -> bool:
    """Skip segments whose source is nothing but import statements."""
    try:
        tree = ast.parse(segment.source_code)
    except SyntaxError:
        return False

    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            continue
        # Allow docstrings at module level.
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        return False

    return True


def _is_comment_only(segment: CodeSegment) -> bool:
    """Skip segments whose non-blank lines are all comments or docstrings."""
    lines = segment.source_code.splitlines()
    meaningful_lines = [ln.strip() for ln in lines if ln.strip()]
    if not meaningful_lines:
        return True

    for line in meaningful_lines:
        if line.startswith("#"):
            continue
        if line.startswith('"""') or line.startswith("'''"):
            continue
        if line.startswith('"') or line.startswith("'"):
            # Could be a continuation of a docstring -- give benefit of doubt.
            continue
        return False

    return True


# ── Helpers ──────────────────────────────────────────────────────


def _read_file(file_path: Path) -> str | None:
    """Read a file's text content.  Returns None on failure."""
    try:
        return file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Could not read %s: %s", file_path, exc)
        return None
