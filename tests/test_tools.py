"""Tests for safe filesystem, shell, and web tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from myjarvis.tools.filesystem import PathAccessError, ScopedFilesystem
from myjarvis.tools.shell import ShellRunner
from myjarvis.tools.web import _DuckDuckGoParser, _TextExtractor, _validate_public_url


def test_scoped_filesystem_read_write_list(tmp_path: Path) -> None:
    fs = ScopedFilesystem([tmp_path])

    write_msg = fs.write_file("sub/hello.txt", "hello local jarvis")
    assert "Wrote 18 characters" in write_msg

    assert fs.read_file("sub/hello.txt") == "hello local jarvis"

    listing = fs.list_dir(".")
    assert "[dir ] sub" in listing


def test_scoped_filesystem_blocks_traversal(tmp_path: Path) -> None:
    fs = ScopedFilesystem([tmp_path])

    with pytest.raises(PathAccessError):
        fs.read_file("../outside.txt")

    with pytest.raises(PathAccessError):
        fs.write_file("/etc/should-not-write", "nope")


async def test_shell_runner_blocks_destructive_commands(tmp_path: Path) -> None:
    runner = ShellRunner(tmp_path, confirm_required=False)
    output = await runner.run("rm -rf /")
    assert output.startswith("Blocked:")


async def test_shell_runner_confirmation_flow(tmp_path: Path) -> None:
    denied = ShellRunner(tmp_path, confirm_required=True, confirm_fn=lambda _: False)
    assert (await denied.run("echo hi")).startswith("Cancelled by user:")

    approved = ShellRunner(tmp_path, confirm_required=True, confirm_fn=lambda _: True)
    result = await approved.run("echo hello_jarvis")
    assert "exit_code: 0" in result
    assert "hello_jarvis" in result


def test_web_ssrf_guard() -> None:
    with pytest.raises(ValueError):
        _validate_public_url("file:///etc/passwd")

    with pytest.raises(ValueError):
        _validate_public_url("http://localhost:11434/api/tags")

    with pytest.raises(ValueError):
        _validate_public_url("http://127.0.0.1:8000/secret")


def test_html_extractors() -> None:
    extractor = _TextExtractor()
    extractor.feed("<html><head><script>bad()</script></head><body><h1>Title</h1><p>Body text</p></body></html>")
    text = extractor.text()
    assert "Title" in text
    assert "Body text" in text
    assert "bad()" not in text

    ddg = _DuckDuckGoParser()
    ddg.feed(
        '<div class="result"><a class="result__a" href="/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs">Example Docs</a>'
        '<a class="result__snippet">Helpful summary</a></div>'
    )
    assert len(ddg.results) == 1
    assert ddg.results[0]["title"] == "Example Docs"
    assert ddg.results[0]["url"] == "https://example.com/docs"
    assert ddg.results[0]["snippet"] == "Helpful summary"
