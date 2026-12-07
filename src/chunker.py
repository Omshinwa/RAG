"""Chunking: cut each selected file into spans of at most max_chunk_size.

PYTHON: small top-level statements are packed together; a statement too
    big for one chunk (class, def, if, try...) is split on its own, its
    body the same way. Then lines, then every max_size chars.
MARKDOWN, TEXT: whole heading sections packed together, as many as fit.
    A section too big is cut at lines, then every max_size chars.
    TEXT (.txt) has no headings: "# " is a CMake comment there.
    A .py file ast can't parse is cut like TEXT.
"""

import ast
import re
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from itertools import pairwise
from typing import NamedTuple
from pydantic import BaseModel
from src.indexer import FileKind, SourceFile

DEFAULT_MAX_CHUNK_SIZE = 2000

# _HEADING.match("## Title") -> ("## Title", "##", "Title")
_HEADING = re.compile(r"(#+) (.*)")
_SCOPES = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
_Node = ast.stmt | ast.excepthandler

# :::::::::  :::    ::: :::::::::  :::        ::::::::::: ::::::::
# :+:    :+: :+:    :+: :+:    :+: :+:            :+:    :+:    :+:
# +:+    +:+ +:+    +:+ +:+    +:+ +:+            +:+    +:+
# +#++:++#+  +#+    +:+ +#++:++#+  +#+            +#+    +#+
# +#+        +#+    +#+ +#+    +#+ +#+            +#+    +#+
# #+#        #+#    #+# #+#    #+# #+#            #+#    #+#    #+#
# ###         ########  #########  ########## ########### ########


class Chunk(BaseModel):
    """A span of a corpus file.

    context is the "Class.method" scope for .py, the "Title > Section"
    heading breadcrumb for .md.
    """

    file_path: str
    first_character_index: int
    last_character_index: int
    text: str
    context: str = ""


def chunk_text(file_path: str, text: str, kind: FileKind,
               max_chunk_size: int) -> list[Chunk]:
    """Split a file's content into chunks, in file order.

    Chunks are trimmed of surrounding whitespace, never empty, and at
    most max_chunk_size long.
    """
    cutter = Cutter(text, max_chunk_size)
    if kind is FileKind.PYTHON:
        split = cutter.python_split
    elif kind is FileKind.MARKDOWN:
        split = cutter.markdown_split
    else:
        split = cutter.default_split

    chunks: list[Chunk] = []
    for piece in split():
        raw = text[piece.start:piece.end]
        stripped = raw.strip()
        if stripped:
            first = piece.start + len(raw) - len(raw.lstrip())
            # first, is the beginning of the text (after removing whitespace)
            chunks.append(Chunk(
                file_path=file_path,
                first_character_index=first,
                last_character_index=first + len(stripped),
                text=stripped,
                context=piece.context,
            ))
    return chunks


def chunk_file(source: SourceFile,
               max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE) -> list[Chunk]:
    """Read one file and chunk it.

    Raises:
        OSError: If the file can't be read.
        UnicodeDecodeError: If the file is not UTF-8.
    """
    # newline="" keeps \r\n as two characters so offsets match the file.
    with open(source.path, encoding="utf-8", newline="") as f:
        text = f.read()
    return chunk_text(source.path, text, source.kind, max_chunk_size)

# :::::::::  :::::::::  ::::::::::: :::     :::     ::: :::::::::::
# :+:    :+: :+:    :+:     :+:     :+:     :+:   :+: :+:   :+:
# +:+    +:+ +:+    +:+     +:+     +:+     +:+  +:+   +:+  +:+
# +#++:++#+  +#++:++#:      +#+     +#+     +:+ +#++:++#++: +#+
# +#+        +#+    +#+     +#+      +#+   +#+  +#+     +#+ +#+
# #+#        #+#    #+#     #+#       #+#+#+#   #+#     #+# #+#
# ###        ###    ### ###########     ###     ###     ### ###


class PreChunk(NamedTuple):
    """A span of the file being cut, before chunk_text trims it.

    Attributes:
        start: Offset of the span's first character.
        end: Offset just past its last character.
        context: "Class.method" scope (.py) or "Title > Section"
            heading breadcrumb (.md) the span belongs to, "" if none.
    """

    start: int
    end: int
    context: str


class Cutter:
    """Cuts one file's text into PreChunks of at most max_size."""

    def __init__(self, text: str, max_size: int) -> None:
        """Keep the text and precalculate where its lines start."""
        self.text = text
        self.max_size = max_size
        # char offset where each line starts, + len(text) as a sentinel.
        # Line n (1-based, like ast's lineno) is newlines[n-1] to
        # newlines[n].
        self.newlines = [0, *(m.end() for m in re.finditer("\n", text)),
                         len(text)]

    def _append(self, pieces: list[PreChunk], piece: PreChunk) -> None:
        """Add piece to pieces, merged into the last one if it fits."""
        if pieces and piece.end - pieces[-1].start <= self.max_size:
            pieces[-1] = pieces[-1]._replace(end=piece.end)
        else:
            pieces.append(piece)

    def cut_prechunk(self, start: int, end: int,
                     context: str) -> list[PreChunk]:
        """Cut [start, end) at line ends, with no other structure.

        Under max_size, it stays one piece. Otherwise its lines are
        packed together, as many as fit, and a line too long is cut
        every max_size chars.
        """
        if end - start <= self.max_size:
            return [PreChunk(start, end, context)]
        pieces: list[PreChunk] = []
        lo = bisect_right(self.newlines, start)
        hi = bisect_left(self.newlines, end)
        # for every line between low and high
        for a, b in pairwise([start, *self.newlines[lo:hi], end]):
            # this trigger at least once, and everytime b-a > max_size
            for i in range(a, b, self.max_size):
                # we add it to the pieces
                # _append will merge the pieces if it's possible
                self._append(pieces, PreChunk(
                    i, min(i + self.max_size, b), context))
        return pieces

    def default_split(self) -> list[PreChunk]:
        """For .txt: no structure, pack the whole file by lines."""
        return self.cut_prechunk(0, len(self.text), "")

    # ---------------------------------------------------------------- .py

    def python_split(self) -> list[PreChunk]:
        """Split the module on its top-level statements.

        Small statements are packed together. A statement too big for
        one chunk (class, def, if, try...) is split alone: its body the
        same way, recursively, its header goes with the first child.

        context is the innermost class/def that had to be split
        ("Class.method"), "" at top level: a class that fits whole in
        one chunk keeps its enclosing scope.

        A file ast can't parse is cut at line ends, like a .txt.
        """
        # ast.parse().body : a list of the module's top-level statements,
        # each an ast.stmt (statement)
        try:
            body = ast.parse(self.text).body
        except (SyntaxError, ValueError, RecursionError):
            # invalid syntax, null byte, absurdly deep nesting
            return self.default_split()
        return self._split_body(body, 0, len(self.text), "")

    def _split_body(self, nodes: Sequence[_Node], start: int, end: int,
                    scope: str) -> list[PreChunk]:
        """Split sibling statements covering [start, end).

        Each statement owns the lines above it (blank lines, comments,
        decorators), the last one also those below it. Small ones are
        packed together, a too big one is split on its own.
        """
        if not nodes:  # file with comments only
            return self.cut_prechunk(start, end, scope)
        pieces: list[PreChunk] = []
        # small statements since the last big one, packed together.
        # Kept apart from pieces so they never merge into a split
        # statement's last piece (it has the inner scope as context).
        run: list[PreChunk] = []
        prev = start
        for i, node in enumerate(nodes, 1):
            assert node.end_lineno is not None  # for the typechecker
            # stop is the offset of the node's last line
            stop = (end if i == len(nodes) else self.newlines[node.end_lineno])
            if stop <= prev:  # shares a line with the previous one
                # eg: import os; import sys
                continue
            # if its bigger than the size limit, go one depth deeper
            if stop - prev > self.max_size:
                pieces += run + self._split_node(node, prev, stop, scope)
                run = []
            else:
                self._append(run, PreChunk(prev, stop, scope))
            prev = stop
        return pieces + run

    def _split_node(self, node: _Node, start: int, end: int,
                    scope: str) -> list[PreChunk]:
        """Split one too big statement on its child statements.

        The first child owns the header (`class X(Base):`).
        """
        # is the node a class def or function def? (could be an If, For etc)
        if isinstance(node, _SCOPES):
            scope = f"{scope}.{node.name}" if scope else node.name
        # body, else, except, finally... in source order
        kids = [n for n in ast.iter_child_nodes(node)
                if isinstance(n, (ast.stmt, ast.excepthandler))]
        # note: ast.For, ast.If, ast.Assign, ast.FunctionDef
        # all inherit from ast.stmt
        if not kids:  # huge literal, match statement...
            return self.cut_prechunk(start, end, scope)
        return self._split_body(kids, start, end, scope)

    # ---------------------------------------------------------------- .md

    def markdown_split(self) -> list[PreChunk]:
        """Split a .md file: pack whole heading sections, as many as fit.

        A section too big is cut at line ends. A `#` line inside a ```
        code block is not a heading.

        context is the breadcrumb at the chunk start ("Title > Section").
        """
        sections = self._markdown_sections()
        pieces: list[PreChunk] = []
        for start, end in pairwise([*sections, len(self.text)]):
            # can we merge with the previous chunk without exceeding
            # max_size?
            if pieces and end - pieces[-1].start <= self.max_size:
                pieces[-1] = pieces[-1]._replace(end=end)
            else:  # otherwise, add chunk(s)
                pieces += self.cut_prechunk(start, end, sections[start])
        return pieces

    def _markdown_sections(self) -> dict[int, str]:
        """Find where each heading section starts, with its breadcrumb.

        Returns:
            Char offset of each section start -> its heading context,
            e.g. {0: "", 654: "Installation > macOS"}.
        """
        # sections is the filtered newlines
        sections = {0: ""}
        # current_titles is the context of the current titles
        current_titles: list[tuple[int, str]] = []
        in_code = False
        for start, end in pairwise(self.newlines):  # go line by line
            line = self.text[start:end]
            # does this line starts/ends a code section? ``` in markdown
            in_code ^= line.lstrip().startswith("```")
            # does this line starts a section?
            heading = None if in_code else _HEADING.match(line)
            if heading:
                level = len(heading[1])
                current_titles = [t for t in current_titles
                                  if t[0] < level]
                current_titles.append((level, heading[2].strip()))
                sections[start] = " > ".join(
                    title for _, title in current_titles)
        return sections
