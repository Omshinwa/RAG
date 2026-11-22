"""Chunking: cut each selected file into spans of at most max_chunk_size.

PYTHON: small top-level statements are packed together; a statement too
    big for one chunk (class, def, if, try...) is split on its own, its
    body the same way. Then lines, then every max_size chars.
MARKDOWN, TEXT: whole heading sections packed together, as many as fit.
    A section too big is cut at lines, then every max_size chars.
    TEXT (.txt) has no headings: "# " is a CMake comment there.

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
# m = _HEADING.match("## Installation\n")
# m[0]  # "## Installation"  -> le match complet
# m[1]  # "##"               -> groupe 1 : (#+)
# m[2]  # "Installation"     -> groupe 2 : (.*)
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
        # precompute the line breaks to self.line_2_offset
        self.newlines = [0, *(m.end() for m in re.finditer("\n", text)),
                         len(text)]
        # 0 is the first line, len(text) is sentinel
        # line n is always [line_starts[n-1], line_starts[n])

    def split(self) -> list[_Piece]:
        """by default for .txt: no structure, pack the whole file by lines."""
        return self.pack([0, len(self.text)], "")

    def pack(self, cuts: list[int], context: str,
             by_line: bool = True) -> list[_Piece]:
        """
        Returns a list of Pieces
        only 1 piece if everything fit inside one
        otherwise might cut to several
        
        Greedily join consecutive [cuts[i], cuts[i + 1]) units.

        A unit too big is first packed on its own from its lines, then
        (by_line False) cut every max_size chars.
        """
        units: list[_Piece] = []
        for a, b in pairwise(cuts):
            if b - a <= self.max_size:
                units.append(_Piece(a, b, context))
            elif by_line:
                lo = bisect_right(self.newlines, a)
                hi = bisect_left(self.newlines, b)
                units += self.pack([a, *self.newlines[lo:hi], b],
                                   context,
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
        """Split the module on its top-level statements.

        Small statements are packed together. A statement too big for
        one chunk (class, def, if, try...) is split alone: its body the
        same way, recursively, then its header glued to the first body
        piece, or left alone if that doesn't fit.

        context is the innermost class/def that had to be split
        ("Class.method"), "" at top level: a class that fits whole in
        one chunk keeps its enclosing scope.
        """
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
                    else self.newlines[node.end_lineno or 0])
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
        body_start = max(start, self.newlines[_first_line(kids[0]) - 1])
        body = self.split_body(kids, body_start, end, scope)
        # Glue the header ("class X(Base):") to the first piece if it fits.
        if body and body[0].end - start <= self.max_size:
            body[0] = body[0]._replace(start=start)
            return body
        return self.pack([start, body_start], scope) + body


class _MarkdownSplitter(_Splitter):
    def split(self) -> list[_Piece]:
        """Pack whole heading sections together, as many as fit.

        A section too big is cut at lines (see pack). "# lines" inside
        a ``` code block are not headings.

        context is the breadcrumb at the chunk start ("Title > Section").
        """

        def get_sections() -> dict[int, str]:
            """
            read the .md text, cut it into sections
            sections is a dict of char offset -> path description
            eg:
            # Installation          → "Installation"
            ## macOS                → "Installation > macOS"
            ### Homebrew            → "Installation > macOS > Homebrew"
            ## Linux                → "Installation > Linux"
            """
            sections = {0: ""}
            titles: list[tuple[int, str]] = []  # open headings (level, title)
            in_code = False
            for start, end in pairwise(self.newlines):
                line = self.text[start:end]
                # are we in code? ``` in markdown
                in_code ^= line.lstrip().startswith("```")
                heading = None if in_code else _HEADING.match(line)
                if heading:
                    level = len(heading[1])  # this is the number of '#'
                    titles = [t for t in titles if t[0] < level]
                    titles.append((level, heading[2].strip()))
                    sections[start] = " > ".join(title for _, title in titles)
            return sections

        sections = get_sections()
        pieces: list[_Piece] = []
        for start, end in pairwise([*sections, len(self.text)]):
            # if empty, chunk the first part
            if len(pieces) == 0:
                pieces += self.pack([start, end], sections[start])
            # can we merge with the previous chunk without exceeding
            # max_size?
            elif end - pieces[-1].start <= self.max_size:
                pieces[-1] = pieces[-1]._replace(end=end)
            # otherwise, just add the next chunk
            else:
                pieces += self.pack([start, end], sections[start])
        return pieces


# :::::::::  :::    ::: :::::::::  :::        ::::::::::: ::::::::
# :+:    :+: :+:    :+: :+:    :+: :+:            :+:    :+:    :+:
# +:+    +:+ +:+    +:+ +:+    +:+ +:+            +:+    +:+
# +#++:++#+  +#+    +:+ +#++:++#+  +#+            +#+    +#+
# +#+        +#+    +#+ +#+    +#+ +#+            +#+    +#+
# #+#        #+#    #+# #+#    #+# #+#            #+#    #+#    #+#
# ###         ########  #########  ########## ########### ########


def chunk_text(file_path: str, text: str, kind: FileKind,
               max_chunk_size: int) -> list[Chunk]:
    """Split a file's content into chunks, in file order, trimmed of
    surrounding whitespace, never empty, at most max_chunk_size long."""
    splitter: _Splitter
    if kind is FileKind.PYTHON:
        splitter = _PythonSplitter(text, max_chunk_size)
    elif kind is FileKind.MARKDOWN:
        splitter = _MarkdownSplitter(text, max_chunk_size)
    else:
        splitter = _Splitter(text, max_chunk_size)

    chunks: list[Chunk] = []
    for piece in splitter.split():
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
