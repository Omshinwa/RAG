"""Corpus indexing: choose which files get chunked and indexed."""

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class FileKind(str, Enum):
    """Chunking strategy a file goes through."""

    PYTHON = "python"
    TEXT = "text"


# Extension -> chunking strategy. Any other extension (.json, .cu, .png,
# .yaml, ...) is never read.
EXTENSION_KINDS: dict[str, FileKind] = {
    ".py": FileKind.PYTHON,
    ".md": FileKind.TEXT,
    ".txt": FileKind.TEXT,  # the root CMakeLists.txt answers docs questions
}

# Folders skipped only directly under a repository root
# (data/raw/<repo>/<name>/). Matching by name at any depth would drop
# vllm/benchmarks/, which the code dataset references.
EXCLUDED_TOP_LEVEL_DIRS: frozenset[str] = frozenset({
    "tests",         # repeats vllm/ identifiers and outranks the real hits
    "benchmarks",
    "tools",
    "docker",
    "requirements",  # pip pin lists
    "csrc",          # C++/CUDA sources
    "cmake",
    "examples",      # unused by public datasets: try indexing it, compare
})

# Folders skipped at any depth. Hidden folders (.github, .buildkite, ...)
# are skipped too.
EXCLUDED_DIR_NAMES: frozenset[str] = frozenset({
    "__pycache__",
    "node_modules",
})


@dataclass(frozen=True)
class SourceFile:
    """A corpus file selected for indexing.

    Attributes:
        path: Path relative to the project root, written exactly as the
            datasets' file_path (e.g. data/raw/vllm-0.10.1/docs/x.md).
        kind: Chunking strategy to apply.
    """

    path: str
    kind: FileKind


def _is_excluded_dir(name: str, depth: int) -> bool:
    """Tell whether a folder must be skipped.

    Args:
        name: Folder name.
        depth: Depth of the folder's parent below raw_dir: 0 is raw_dir
            itself, 1 is a repository root (data/raw/<repo>).

    Returns:
        True if os.walk must not descend into the folder.
    """
    if name.startswith(".") or name in EXCLUDED_DIR_NAMES:
        return True
    return depth == 1 and name in EXCLUDED_TOP_LEVEL_DIRS


def select_files(raw_dir: str = "data/raw") -> list[SourceFile]:
    """Walk the corpus and return the files to chunk, sorted by path.

    Args:
        raw_dir: Corpus root, holding one folder per repository.

    Returns:
        The selected files. Paths are relative to the current directory,
        so the CLI must run from the project root for them to match the
        datasets verbatim.

    Raises:
        FileNotFoundError: If raw_dir is not a directory.
    """
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(f"Corpus directory not found: {raw_dir}")

    selected: list[SourceFile] = []
    for dirpath, dirnames, filenames in os.walk(raw_dir):
        rel: str = os.path.relpath(dirpath, raw_dir)
        depth: int = 0 if rel == "." else rel.count(os.sep) + 1
        # Prune in place so os.walk never enters the skipped folders.
        dirnames[:] = [d for d in dirnames if not _is_excluded_dir(d, depth)]

        for name in filenames:
            kind = EXTENSION_KINDS.get(os.path.splitext(name)[1].lower())
            if kind is None or name.startswith("."):
                continue
            path: str = os.path.join(dirpath, name)
            try:
                if os.path.getsize(path) == 0:  # mostly empty __init__.py
                    continue
            except OSError:  # broken symlink, permission denied, ...
                continue
            selected.append(
                SourceFile(Path(os.path.relpath(path)).as_posix(), kind)
            )

    selected.sort(key=lambda f: f.path)
    return selected
