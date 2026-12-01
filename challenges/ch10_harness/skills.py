"""Folder-Based Progressive Skills System for Challenge 10.

Scans `skills/<skill-name>/SKILL.md` dynamically from disk:
- Only one-line skill descriptions sit in the initial system prompt.
- Full `SKILL.md` instructions load on demand via `load_skill(name)`.
- Bundled helper scripts in `skills/<name>/scripts/` run via `run_skill_script(...)`.
- Deleting a skill folder immediately removes the capability with zero code changes.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional

DEFAULT_SKILLS_DIR = Path(__file__).resolve().parent / "skills"


@dataclass
class SkillMetadata:
    """One-line skill summary kept in context until full skill body is loaded."""

    name: str
    description: str
    skill_dir: Path
    scripts: List[str] = field(default_factory=list)


@dataclass
class SkillDocument:
    """Full skill manual loaded on demand when `load_skill` is called."""

    metadata: SkillMetadata
    body: str


def _parse_frontmatter(raw: str, folder_name: str) -> tuple[str, str, str]:
    """Parse minimal YAML frontmatter (name, description) and markdown body."""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, flags=re.DOTALL)
    if not match:
        first_line = next((ln.strip("# ").strip() for ln in raw.splitlines() if ln.strip()), folder_name)
        return folder_name, first_line[:160], raw.strip()

    fm_text, body = match.group(1), match.group(2).strip()
    name = folder_name
    description = folder_name
    for line in fm_text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip().lower()
        val = v.strip().strip('"').strip("'")
        if key == "name" and val:
            name = val
        elif key == "description" and val:
            description = val
    return name, description, body


class SkillRegistry:
    """Discovers and executes folder-based skills dynamically from disk."""

    def __init__(self, skills_dir: Optional[Path] = None):
        self.skills_dir = Path(skills_dir or DEFAULT_SKILLS_DIR)

    def list_skills(self) -> List[SkillMetadata]:
        """Scan skill folders directly from disk so deletions take effect immediately."""
        if not self.skills_dir.exists():
            return []
        found: List[SkillMetadata] = []
        for entry in sorted(self.skills_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            skill_md = entry / "SKILL.md"
            if not skill_md.exists():
                continue
            raw = skill_md.read_text(encoding="utf-8", errors="replace")
            name, desc, _ = _parse_frontmatter(raw, entry.name)
            scripts_dir = entry / "scripts"
            scripts = (
                sorted(p.name for p in scripts_dir.iterdir() if p.is_file() and p.suffix == ".py")
                if scripts_dir.exists() and scripts_dir.is_dir()
                else []
            )
            found.append(
                SkillMetadata(
                    name=name,
                    description=desc,
                    skill_dir=entry,
                    scripts=scripts,
                )
            )
        return found

    def build_prompt_index(self) -> str:
        """Return compact one-line-per-skill index for progressive disclosure."""
        skills = self.list_skills()
        if not skills:
            return "Available Skills: (none installed)"
        lines = ["Available Skills (call `load_skill` for instructions before executing):"]
        for sk in skills:
            scripts_note = f" [scripts: {', '.join(sk.scripts)}]" if sk.scripts else ""
            lines.append(f"- {sk.name}: {sk.description}{scripts_note}")
        return "\n".join(lines)

    def load_skill(self, name: str) -> Dict[str, Any]:
        """Load the full SKILL.md manual for `name` if its folder still exists."""
        skills = {sk.name: sk for sk in self.list_skills()}
        target = skills.get(name)
        if not target:
            # Also allow matching by directory name
            for sk in skills.values():
                if sk.skill_dir.name == name:
                    target = sk
                    break
        if not target:
            return {
                "ok": False,
                "error": f"Skill '{name}' not found or its folder was removed.",
                "available_skills": sorted(skills.keys()),
            }

        raw = (target.skill_dir / "SKILL.md").read_text(encoding="utf-8", errors="replace")
        _, _, body = _parse_frontmatter(raw, target.skill_dir.name)
        return {
            "ok": True,
            "name": target.name,
            "description": target.description,
            "scripts": target.scripts,
            "instructions": body,
        }

    def run_skill_script(
        self,
        skill_name: str,
        script_name: str,
        args: Optional[List[str]] = None,
        timeout_seconds: int = 15,
    ) -> Dict[str, Any]:
        """Execute a bundled Python script belonging to an active skill folder."""
        skills = {sk.name: sk for sk in self.list_skills()}
        target = skills.get(skill_name)
        if not target:
            return {
                "ok": False,
                "error": f"Skill '{skill_name}' not found or its folder was deleted.",
                "available_skills": sorted(skills.keys()),
            }

        scripts_dir = (target.skill_dir / "scripts").resolve()
        if not scripts_dir.exists():
            return {"ok": False, "error": f"Skill '{skill_name}' has no scripts/ directory."}

        script_path = (scripts_dir / script_name).resolve()
        try:
            script_path.relative_to(scripts_dir)
        except ValueError:
            return {"ok": False, "error": "Path traversal outside skill scripts/ directory is forbidden."}

        if not script_path.exists() or not script_path.is_file():
            return {
                "ok": False,
                "error": f"Script '{script_name}' not found in skill '{skill_name}'.",
                "available_scripts": target.scripts,
            }

        cmd = [sys.executable, str(script_path), *(args or [])]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            return {
                "ok": proc.returncode == 0,
                "skill": skill_name,
                "script": script_name,
                "exit_code": proc.returncode,
                "stdout": proc.stdout[:6000],
                "stderr": proc.stderr[:2000],
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "skill": skill_name,
                "script": script_name,
                "error": f"Skill script timed out after {timeout_seconds}s.",
            }
