"""Tests for Markdown skill parsing, catalog discovery, installation, and agent integration."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic_ai.models.test import TestModel

from myjarvis.agents.assistant import build_deps, create_assistant
from myjarvis.core.config import JarvisConfig
from myjarvis.skills.catalog import SkillCatalog, parse_skill_markdown


def test_parse_skill_markdown_frontmatter_and_fallback(tmp_path: Path) -> None:
    sample = """---
name: git-helper
description: Helps write clean commits and inspect diffs.
tags: [git, dev]
---

# Git Helper
Always inspect `git diff` before committing.
"""
    skill = parse_skill_markdown(sample, fallback_name="fallback", source_path=tmp_path / "SKILL.md")
    assert skill.name == "git-helper"
    assert skill.description == "Helps write clean commits and inspect diffs."
    assert skill.tags == ["git", "dev"]
    assert "Always inspect `git diff`" in skill.body

    plain = "# Plain Skill\nA simple workflow without frontmatter."
    skill2 = parse_skill_markdown(plain, fallback_name="plain-one", source_path=tmp_path / "plain.md")
    assert skill2.name == "plain-one"
    assert skill2.description == "Plain Skill"


def test_catalog_discovers_both_layouts_and_precedence(tmp_path: Path) -> None:
    dir_primary = tmp_path / "primary"
    dir_secondary = tmp_path / "secondary"
    (dir_primary / "reviewer").mkdir(parents=True)
    dir_secondary.mkdir(parents=True)

    (dir_primary / "reviewer" / "SKILL.md").write_text(
        "---\nname: reviewer\ndescription: Primary reviewer\ntags: [code]\n---\nPrimary body",
        encoding="utf-8",
    )
    # Collision in secondary should be overridden by primary
    (dir_secondary / "reviewer.md").write_text(
        "---\nname: reviewer\ndescription: Secondary reviewer\n---\nSecondary body",
        encoding="utf-8",
    )
    (dir_secondary / "summarizer.md").write_text(
        "---\nname: summarizer\ndescription: Summarizes notes\n---\nSummary body",
        encoding="utf-8",
    )

    catalog = SkillCatalog([dir_primary, dir_secondary])
    skills = catalog.list_skills()
    assert [s.name for s in skills] == ["reviewer", "summarizer"]
    assert catalog.get("reviewer") is not None
    assert catalog.get("reviewer").description == "Primary reviewer"  # type: ignore[union-attr]

    matches = catalog.search("notes")
    assert [s.name for s in matches] == ["summarizer"]

    prompt = catalog.format_catalog_for_prompt()
    assert "`reviewer`" in prompt
    assert "`summarizer`" in prompt


async def test_install_skill_from_local_file(tmp_path: Path) -> None:
    src = tmp_path / "source.md"
    src.write_text(
        "---\nname: sql-tuning\ndescription: Optimize SQLite queries\n---\nUse EXPLAIN QUERY PLAN.",
        encoding="utf-8",
    )
    install_root = tmp_path / "installed"
    catalog = SkillCatalog([install_root], install_dir=install_root)

    installed = await catalog.install_from_source(str(src))
    assert installed.name == "sql-tuning"
    assert (install_root / "sql-tuning" / "SKILL.md").is_file()
    assert catalog.get("sql-tuning") is not None

    with pytest.raises(ValueError, match="Invalid skill name"):
        catalog.install_markdown("# bad", name="../escape")


async def test_assistant_can_load_skill_on_demand(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    (skills_dir / "code-reviewer").mkdir(parents=True)
    (skills_dir / "code-reviewer" / "SKILL.md").write_text(
        "---\nname: code-reviewer\ndescription: Review code carefully\n---\nCheck edge cases first.",
        encoding="utf-8",
    )

    cfg = JarvisConfig()
    cfg.tools.allowed_paths = [str(tmp_path)]
    cfg.tools.allow_web_fetch = False
    cfg.skills.directories = [str(skills_dir)]

    deps = build_deps(cfg, working_dir=tmp_path)
    agent = create_assistant(cfg, model=TestModel(call_tools=["list_skills", "load_skill"]))
    result = await agent.run("List and load a skill", deps=deps)
    assert "code-reviewer" in str(result.all_messages())
