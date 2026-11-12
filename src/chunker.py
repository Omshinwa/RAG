"""Chunking: cut each selected file into spans of at most max_chunk_size.

PYTHON: small top-level statements are packed together; a statement too
    big for one chunk (class, def, if, try...) is split on its own, its
    body the same way. Then lines, then every max_size chars.
TEXT: one chunk per Markdown heading section, split at blank lines when
    too big, then at lines, then every max_size chars.

Spans are [first_character_index, last_character_index) on the raw file:
chunk.text == content[chunk.first_character_index:chunk.last_character_index]
"""

import ast
import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator, Sequence
from itertools import pairwise
from typing import NamedTuple

from pydantic import BaseModel

from src.indexer import FileKind, SourceFile

DEFAULT_MAX_CHUNK_SIZE = 2000

# "## Title" -> ("##", "Title"). The corpus has no other heading style.
_HEADING = re.compile(r"(#+) (.*)")
_SCOPES = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
_Node = ast.stmt | ast.excepthandler


class Chunk(BaseModel):
    """A span of a corpus file.

    context is the enclosing Python scope ("Class.method") or the
    Markdown heading breadcrumb ("Title > Section").
    """

    file_path: str
    first_character_index: int
    last_character_index: int
    text: str
    context: str = ""


class _Piece(NamedTuple):
    start: int
    end: int
    context: str


class _Splitter:
    """Offset helpers shared by both strategies, for one file."""

    def __init__(self, text: str, max_size: int) -> None:
        self.text = text
        self.max_size = max_size
        # line_starts[n] is where line n + 1 starts (line_starts[lineno]
        # is just past ast line lineno), closed by a len(text) sentinel.
        self.line_starts = [0, *(m.end() for m in re.finditer("\n", text)),
                            len(text)]

    def pack(self, cuts: list[int], context: str,
             by_line: bool = True) -> list[_Piece]:
        """Greedily join consecutive [cuts[i], cuts[i + 1]) units.

        A unit too big is first packed on its own from its lines, then
        (by_line False) cut every max_size chars.
        """
        units: list[_Piece] = []
        for a, b in pairwise(cuts):
            if b - a <= self.max_size:
                units.append(_Piece(a, b, context))
            elif by_line:
                lo = bisect_right(self.line_starts, a)
                hi = bisect_left(self.line_starts, b)
                units += self.pack([a, *self.line_starts[lo:hi], b], context,
                                   by_line=False)
            else:
                units += (_Piece(i, min(i + self.max_size, b), context)
                          for i in range(a, b, self.max_size))
        pieces: list[_Piece] = []
        for unit in units:
            if pieces and unit.end - pieces[-1].start <= self.max_size:
                pieces[-1] = pieces[-1]._replace(end=unit.end)
            else:
                pieces.append(unit)
        return pieces


def _first_line(node: _Node) -> int:
    """First line of a statement, decorators included."""
    decorators = getattr(node, "decorator_list", [])
    return decorators[0].lineno if decorators else node.lineno


class _PythonSplitter(_Splitter):
    def split(self) -> list[_Piece]:
        return self.split_body(ast.parse(self.text).body, 0, len(self.text),
                               "")

    def split_body(self, nodes: Sequence[_Node], start: int, end: int,
                   scope: str) -> list[_Piece]:
        """Split sibling statements covering [start, end).

        Each statement owns the lines above it (blank lines, comments,
        decorators), the last one also those below it. Small ones are
        packed together, a too big one is split on its own.
        """
        pieces: list[_Piece] = []
        cuts = [start]
        for i, node in enumerate(nodes, 1):
            stop = (end if i == len(nodes)
                    else self.line_starts[node.end_lineno or 0])
            if stop <= cuts[-1]:  # shares a line with the previous one
                continue
            if stop - cuts[-1] > self.max_size:
                pieces += self.pack(cuts, scope)
                pieces += self.split_node(node, cuts[-1], stop, scope)
                cuts = [stop]
            else:
                cuts.append(stop)
        if cuts[-1] < end:  # file with comments only
            cuts.append(end)
        return pieces + self.pack(cuts, scope)

    def split_node(self, node: _Node, start: int, end: int,
                   scope: str) -> list[_Piece]:
        """Split one too big statement: its header, then its body."""
        if isinstance(node, _SCOPES):
            scope = f"{scope}.{node.name}" if scope else node.name
        # body, else, except, finally... in source order
        kids = [n for n in ast.iter_child_nodes(node)
                if isinstance(n, (ast.stmt, ast.excepthandler))]
        if not kids:  # huge literal, match statement...
            return self.pack([start, end], scope)
        body_start = max(start, self.line_starts[_first_line(kids[0]) - 1])
        body = self.split_body(kids, body_start, end, scope)
        # Glue the header ("class X(Base):") to the first piece if it fits.
        if body and body[0].end - start <= self.max_size:
            body[0] = body[0]._replace(start=start)
            return body
        return self.pack([start, body_start], scope) + body


class _TextSplitter(_Splitter):
    def split(self) -> list[_Piece]:
        pieces: list[_Piece] = []
        titles: list[tuple[int, str]] = []  # open headings (level, title)
        cuts, context = [0], ""  # current section: start, paragraph starts
        in_code = prev_blank = False
        for start, end in pairwise(self.line_starts):
            line = self.text[start:end]
            blank = not line.strip()
            fence = line.lstrip().startswith("```")
            in_code ^= fence
            heading = None if in_code else _HEADING.match(line)
            if heading:  # "# comment" inside a code block is not one
                pieces += self.pack([*cuts, start], context)
                level = len(heading[1])
                titles = [t for t in titles if t[0] < level]
                titles.append((level, heading[2].strip()))
                context = " > ".join(title for _, title in titles)
                cuts = [start]
            elif prev_blank and not blank and (fence or not in_code):
                cuts.append(start)  # code blocks are never split at blanks
            prev_blank = blank
        return pieces + self.pack([*cuts, len(self.text)], context)


# :::::::::  :::    ::: :::::::::  :::        ::::::::::: ::::::::
# :+:    :+: :+:    :+: :+:    :+: :+:            :+:    :+:    :+:
# +:+    +:+ +:+    +:+ +:+    +:+ +:+            +:+    +:+
# +#++:++#+  +#+    +:+ +#++:++#+  +#+            +#+    +#+
# +#+        +#+    +#+ +#+    +#+ +#+            +#+    +#+
# #+#        #+#    #+# #+#    #+# #+#            #+#    #+#    #+#
# ###         ########  #########  ########## ########### ########


def chunk_text(file_path: str, text: str, kind: FileKind,
               max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE) -> list[Chunk]:
    """Split a file's content into chunks, in file order, trimmed of
    surrounding whitespace, never empty, at most max_chunk_size long."""
    splitter = (_PythonSplitter if kind is FileKind.PYTHON
                else _TextSplitter)(text, max_chunk_size)
    chunks: list[Chunk] = []
    for start, end, context in splitter.split():
        raw = text[start:end]
        stripped = raw.strip()
        if stripped:
            first = start + len(raw) - len(raw.lstrip())
            chunks.append(Chunk(
                file_path=file_path,
                first_character_index=first,
                last_character_index=first + len(stripped),
                text=stripped,
                context=context,
            ))
    return chunks


def chunk_files(sources: Iterable[SourceFile],
                max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE
                ) -> Iterator[Chunk]:
    """Read and chunk every file. Wrap sources in tqdm for a progress bar.

    Raises:
        OSError: If a file can't be read.
    """
    for source in sources:
        # newline="" keeps \r\n as two characters so offsets match the file.
        with open(source.path, encoding="utf-8", newline="") as f:
            text = f.read()
        yield from chunk_text(source.path, text, source.kind, max_chunk_size)
