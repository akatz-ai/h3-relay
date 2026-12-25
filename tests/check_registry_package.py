"""Verify the actual comfy node pack output against the reviewed checkout."""
from pathlib import Path
import sys
import tomllib
import zipfile


root = Path(__file__).resolve().parents[1]
with zipfile.ZipFile(sys.argv[1]) as archive:
    names = set(archive.namelist())
    assert len(names) == len(archive.namelist()), "Duplicate ZIP member"
    for name in names:
        path = root / name
        assert path.resolve().is_relative_to(root), name
        assert not name.startswith(("benchmark/", "tests/", "scripts/", ".github/",
                                    "development_workflows/", "comfygit_environment/",
                                    "comfygit_fast_h3_environment/")), name
        assert name not in {"docs/community-triage-20261020.md",
                            "docs/windowed-edit-validation-20261007.md"}, name
        assert archive.read(name) == path.read_bytes(), name
    for folder in ("example_workflows", "web"):
        for path in (root / folder).rglob("*"):
            if path.is_file() and path.suffix in {".json", ".js", ".png", ".jpg", ".md"}:
                assert path.relative_to(root).as_posix() in names, path
    for name in ("__init__.py", "h3_relay/__init__.py", "h3_relay/removal_previews.py",
                 "h3_relay/compat/triton_int8_large.py", "h3_relay/portable_video.py",
                 "h3_relay/staged.py", "requirements.txt", "README.md"):
        assert name in names, name
    project = tomllib.loads(archive.read("pyproject.toml").decode())["project"]
    print(project["name"], project["version"], len(names), "verified package files")
