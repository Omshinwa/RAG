"""Discriminate which files in the corpus should be chunked and indexed.

Indexes .py, .md and .txt files; skips tests/, benchmarks/, tools/,
docker/, requirements/... (EXCLUDED_DIRS).
"""

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class FileKind(str, Enum):
    """Chunking strategy a file goes through."""

    PYTHON = "python"
    MARKDOWN = "markdown"
    TEXT = "text"  # like MARKDOWN, without headings


# Extension -> chunking strategy. Any other extension
# .json, .cu, .png, .yaml, ... is never read.
EXTENSION_KINDS: dict[str, FileKind] = {
    ".py": FileKind.PYTHON,
    ".md": FileKind.MARKDOWN,
    ".txt": FileKind.TEXT,  # the root CMakeLists.txt answers docs questions
}

# Specific to this Corpus

# Folders skipped by full path.
EXCLUDED_DIRS: frozenset[str] = frozenset({
    "data/raw/vllm-0.10.1/tests",
    "data/raw/vllm-0.10.1/benchmarks",
    "data/raw/vllm-0.10.1/tools",
    "data/raw/vllm-0.10.1/docker",
    "data/raw/vllm-0.10.1/requirements",
    "data/raw/vllm-0.10.1/csrc",
    "data/raw/vllm-0.10.1/cmake",
    # unused by public datasets: try indexing it, compare
    "data/raw/vllm-0.10.1/examples",
})

# Folders skipped at any depth.
# Hidden folders (.github, .buildkite, ... are skipped too.
EXCLUDED_DIR_NAMES: frozenset[str] = frozenset({
    "__pycache__",
    "node_modules",
})


# :::::::::  :::    ::: :::::::::  :::        ::::::::::: ::::::::
# :+:    :+: :+:    :+: :+:    :+: :+:            :+:    :+:    :+:
# +:+    +:+ +:+    +:+ +:+    +:+ +:+            +:+    +:+
# +#++:++#+  +#+    +:+ +#++:++#+  +#+            +#+    +#+
# +#+        +#+    +#+ +#+    +#+ +#+            +#+    +#+
# #+#        #+#    #+# #+#    #+# #+#            #+#    #+#    #+#
# ###         ########  #########  ########## ########### ########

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


def _relative(path: str) -> str:
    """Return path relative to the current directory, with / separators.

    "./data/raw/x" and "/abs/project/data/raw/x" both give "data/raw/x".
    """
    return Path(os.path.relpath(path)).as_posix()


def select_files(raw_dir: str = "data/raw") -> list[SourceFile]:
    """Walk the corpus and return the files to chunk, sorted by path.

    Args:
        raw_dir: Corpus root. EXCLUDED_DIRS only matches when it holds
            the project's data/raw/vllm-0.10.1, however it is written
            (./data/raw, an absolute path...).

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
        # Prune in place so os.walk never enters the skipped folders.
        dirnames[:] = [
            d for d in dirnames
            if not d.startswith(".")
            and d not in EXCLUDED_DIR_NAMES
            and _relative(os.path.join(dirpath, d)) not in EXCLUDED_DIRS
        ]

        for name in filenames:
            kind = EXTENSION_KINDS.get(os.path.splitext(name)[1].lower())
            if kind is None or name.startswith("."):
                continue
            path: str = os.path.join(dirpath, name)
            try:
                # empty file eg __init__.py
                if os.path.getsize(path) == 0:
                    continue
            except OSError:  # broken symlink, permission denied, ...
                continue
            selected.append(
                SourceFile(_relative(path), kind)
            )

    selected.sort(key=lambda f: f.path)
    return selected
