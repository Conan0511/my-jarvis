"""Discover, load, search, and install Markdown skills (agentskills.io style)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import httpx
import yaml

FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?(.*)\Z", re.DOTALL)
SAFE_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


@dataclass(slots=True)
class Skill:
    name: str
    description: str
    body: str
    source_path: Path
    tags: list[str] = field(default_factory=list)

    def render_for_agent(self) -> str:
        header = f"# Skill: {self.name}\nDescription: {self.description}"
        if self.tags:
            header += f"\nTags: {', '.join(self.tags)}"
        return f"{header}\n\n{self.body.strip()}"


def parse_skill_markdown(text: str, *, fallback_name: str, source_path: Path) -> Skill:
    """Parse YAML frontmatter + Markdown body from a skill file."""
    meta: dict = {}
    body = text.strip()

    match = FRONTMATTER_RE.match(text)
    if match:
        raw_yaml, raw_body = match.groups()
        loaded = yaml.safe_load(raw_yaml) or {}
        if isinstance(loaded, dict):
            meta = loaded
        body = raw_body.strip()

    name = str(meta.get("name") or fallback_name).strip().lower().replace(" ", "-")
    description = str(meta.get("description") or "").strip()
    if not description:
        # Fallback to first non-heading line of body
        for line in body.splitlines():
            clean = line.strip().lstrip("#").strip()
            if clean:
                description = clean[:140]
                break
        if not description:
            description = f"Skill '{name}'"

    raw_tags = meta.get("tags") or []
    if isinstance(raw_tags, str):
        tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
    elif isinstance(raw_tags, list):
        tags = [str(t).strip() for t in raw_tags if str(t).strip()]
    else:
        tags = []

    return Skill(
        name=name,
        description=description,
        body=body,
        source_path=source_path,
        tags=tags,
    )


class SkillCatalog:
    """Scans configured directories for `<name>.md` and `<name>/SKILL.md` skills."""

    def __init__(self, directories: list[Path], install_dir: Path | None = None) -> None:
        self.directories = [d.expanduser().resolve() for d in directories]
        self.install_dir = (
            install_dir.expanduser().resolve()
            if install_dir is not None
            else (self.directories[-1] if self.directories else Path.home() / ".myjarvis" / "skills")
        )

    def _discover_files(self) -> list[tuple[str, Path]]:
        discovered: list[tuple[str, Path]] = []
        for directory in self.directories:
            if not directory.is_dir():
                continue
            for entry in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
                if entry.is_dir():
                    skill_file = entry / "SKILL.md"
                    if skill_file.is_file():
                        discovered.append((entry.name, skill_file))
                elif entry.is_file() and entry.suffix.lower() == ".md":
                    if entry.name.lower() == "readme.md":
                        continue
                    discovered.append((entry.stem, entry))
        return discovered

    def list_skills(self) -> list[Skill]:
        """Return all discovered skills (earlier directories take precedence on name collisions)."""
        by_name: dict[str, Skill] = {}
        for fallback_name, path in self._discover_files():
            text = path.read_text(encoding="utf-8", errors="replace")
            skill = parse_skill_markdown(text, fallback_name=fallback_name, source_path=path)
            if skill.name not in by_name:
                by_name[skill.name] = skill
        return sorted(by_name.values(), key=lambda s: s.name)

    def get(self, name: str) -> Skill | None:
        target = name.strip().lower()
        for skill in self.list_skills():
            if skill.name == target:
                return skill
        return None

    def search(self, query: str) -> list[Skill]:
        q = query.strip().lower()
        if not q:
            return self.list_skills()
        matches: list[Skill] = []
        for skill in self.list_skills():
            haystack = " ".join([skill.name, skill.description, *skill.tags]).lower()
            if q in haystack:
                matches.append(skill)
        return matches

    def format_catalog_for_prompt(self) -> str:
        """Render a compact skill index so the agent loads full skills only on demand."""
        skills = self.list_skills()
        if not skills:
            return ""
        lines = [
            "Available on-demand skills (call `load_skill(name)` when a task matches):"
        ]
        for skill in skills:
            tag_str = f" [{', '.join(skill.tags)}]" if skill.tags else ""
            lines.append(f"- `{skill.name}`{tag_str}: {skill.description}")
        return "\n".join(lines)

    def install_markdown(
        self,
        markdown_text: str,
        *,
        name: str | None = None,
        fallback_name: str = "custom-skill",
        target_dir: Path | None = None,
    ) -> Skill:
        """Install a Markdown skill into `<install_dir>/<skill-name>/SKILL.md`."""
        dest_root = (target_dir or self.install_dir).expanduser().resolve()
        parsed = parse_skill_markdown(
            markdown_text,
            fallback_name=name or fallback_name,
            source_path=dest_root,
        )
        skill_name = (name or parsed.name).strip().lower().replace(" ", "-")
        if not SAFE_SKILL_NAME_RE.match(skill_name):
            raise ValueError(
                f"Invalid skill name '{skill_name}'. Use lowercase letters, digits, '-' or '_'."
            )

        skill_dir = dest_root / skill_name
        skill_dir.mkdir(parents=True, exist_ok=True)
        dest_file = skill_dir / "SKILL.md"
        dest_file.write_text(markdown_text, encoding="utf-8")
        return parse_skill_markdown(markdown_text, fallback_name=skill_name, source_path=dest_file)

    async def install_from_source(
        self,
        source: str,
        *,
        name: str | None = None,
        target_dir: Path | None = None,
    ) -> Skill:
        """Install a skill from a local Markdown file or an HTTP/HTTPS URL."""
        parsed_url = urlparse(source)
        if parsed_url.scheme in {"http", "https"}:
            async with httpx.AsyncClient(follow_redirects=True, timeout=20.0) as client:
                resp = await client.get(source)
                resp.raise_for_status()
                text = resp.text
            inferred = Path(parsed_url.path).stem
            fallback = "custom-skill" if inferred.lower() in {"", "skill"} else inferred
            return self.install_markdown(
                text, name=name, fallback_name=fallback, target_dir=target_dir
            )

        local_path = Path(source).expanduser().resolve()
        if local_path.is_dir():
            local_path = local_path / "SKILL.md"
        if not local_path.is_file():
            raise FileNotFoundError(f"Skill source not found: {source}")

        text = local_path.read_text(encoding="utf-8")
        fallback = (
            local_path.parent.name
            if local_path.name.lower() == "skill.md"
            else local_path.stem
        )
        return self.install_markdown(
            text, name=name, fallback_name=fallback, target_dir=target_dir
        )
