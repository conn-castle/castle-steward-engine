"""Read workflow instructions from the Engine checkout or installed wheel."""

from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent


def skill_directory(name: str) -> Path:
    for root in (_PACKAGE_DIR.parent / ".agent-layer/skills-imported", _PACKAGE_DIR / "_skills"):
        directory = root / name
        if (directory / "SKILL.md").is_file():
            return directory
    raise FileNotFoundError(f"Bundled skill not found: {name}")


def load_skill(directory: Path) -> tuple[list[str], str]:
    """Return the YAML frontmatter lines and nonempty Markdown body."""
    path = directory / "SKILL.md"
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{path} is missing YAML frontmatter")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration as exc:
        raise ValueError(f"{path} has unterminated YAML frontmatter") from exc
    body = "\n".join(lines[end + 1 :]).strip()
    if not body:
        raise ValueError(f"{path} body is empty")
    return lines[1:end], body
