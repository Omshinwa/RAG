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
    context is "Class.method" for .py
    or "Title > Section" heading context for .md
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


def get_newlines(text: str) -> list[int]:
    """Given a text string, Returns the char offsets where each line starts
    + len(text) as a sentinel.

    Line n is newlines[n-1] to newlines[n]
    """
    return [0, *(m.end() for m in re.finditer("\n", text)), len(text)]


def _pack(cuts: list[int], context: str, newlines: list[int],
          max_size: int, by_line: bool = True) -> list[_Piece]:
    """Greedily join consecutive [cuts[i], cuts[i + 1]) units.

    Returns one piece if everything fits, otherwise several.
    A unit too big is first packed on its own from its lines, then
    (by_line False) cut every max_size chars.
    """
    units: list[_Piece] = []
    for a, b in pairwise(cuts):
        if b - a <= max_size:
            units.append(_Piece(a, b, context))
        elif by_line:
            lo = bisect_right(newlines, a)
            hi = bisect_left(newlines, b)
            units += _pack([a, *newlines[lo:hi], b], context, newlines,
                           max_size, by_line=False)
        else:
            units += (_Piece(i, min(i + max_size, b), context)
                      for i in range(a, b, max_size))
    pieces: list[_Piece] = []
    for unit in units:
        if pieces and unit.end - pieces[-1].start <= max_size:
            pieces[-1] = pieces[-1]._replace(end=unit.end)
        else:
            pieces.append(unit)
    return pieces


def default_split(text: str, max_size: int) -> list[_Piece]:
    """For .txt: no structure, pack the whole file by lines."""
    return _pack([0, len(text)], "", get_newlines(text), max_size)


def _first_line(node: _Node) -> int:
    """First line of a statement, decorators included."""
    decorators = getattr(node, "decorator_list", [])
    return decorators[0].lineno if decorators else node.lineno


def python_split(text: str, max_size: int) -> list[_Piece]:
    """Split the module on its top-level statements.

    Small statements are packed together. A statement too big for
    one chunk (class, def, if, try...) is split alone: its body the
    same way, recursively, then its header glued to the first body
    piece, or left alone if that doesn't fit.

    context is the innermost class/def that had to be split
    ("Class.method"), "" at top level: a class that fits whole in
    one chunk keeps its enclosing scope.
    """
    newlines = get_newlines(text)

    def split_body(nodes: Sequence[_Node], start: int, end: int,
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
                    else newlines[node.end_lineno or 0])
            if stop <= cuts[-1]:  # shares a line with the previous one
                continue
            if stop - cuts[-1] > max_size:
                pieces += _pack(cuts, scope, newlines, max_size)
                pieces += split_node(node, cuts[-1], stop, scope)
                cuts = [stop]
            else:
                cuts.append(stop)
        if cuts[-1] < end:  # file with comments only
            cuts.append(end)
        return pieces + _pack(cuts, scope, newlines, max_size)

    def split_node(node: _Node, start: int, end: int,
                   scope: str) -> list[_Piece]:
        """Split one too big statement: its header, then its body."""
        if isinstance(node, _SCOPES):
            scope = f"{scope}.{node.name}" if scope else node.name
        # body, else, except, finally... in source order
        kids = [n for n in ast.iter_child_nodes(node)
                if isinstance(n, (ast.stmt, ast.excepthandler))]
        if not kids:  # huge literal, match statement...
            return _pack([start, end], scope, newlines, max_size)
        body_start = max(start, newlines[_first_line(kids[0]) - 1])
        body = split_body(kids, body_start, end, scope)
        # Glue the header ("class X(Base):") to the first piece if it fits.
        if body and body[0].end - start <= max_size:
            body[0] = body[0]._replace(start=start)
            return body
        return _pack([start, body_start], scope, newlines, max_size) + body

    return split_body(ast.parse(text).body, 0, len(text), "")


def markdown_split(text: str, max_size: int) -> list[_Piece]:
    """Strategy for a .md file
    Pack whole heading sections together, as many as fit.

    A section too big is cut at lines
    Takes into account ``` code block (so it ignores # then)

    context is the breadcrumb at the chunk start ("Title > Section").
    """

    def _markdown_sections(text: str, newlines: list[int]) -> dict[int, str]:
        """
        Filters newlines to only return section separations
        char offsets of section separation - heading context
        eg: char 654 - is the beginning of "Installation > macOS"
        """
        sections = {0: ""}
        # context of the current titles
        current_titles: list[tuple[int, str]] = []
        in_code = False
        for start, end in pairwise(newlines):
            line = text[start:end]
            # are we in code? ``` in markdown
            in_code ^= line.lstrip().startswith("```")
            heading = None if in_code else _HEADING.match(line)
            if heading:
                level = len(heading[1])  # this is the number of '#'
                current_titles = [t for t in current_titles if t[0] < level]
                current_titles.append((level, heading[2].strip()))
                sections[start] = " > ".join(
                    title for _, title in current_titles)
        return sections

    newlines = get_newlines(text)
    sections = _markdown_sections(text, newlines)
    pieces: list[_Piece] = []
    for start, end in pairwise([*sections, len(text)]):
        # can we merge with the previous chunk without exceeding max_size?
        if pieces and end - pieces[-1].start <= max_size:
            pieces[-1] = pieces[-1]._replace(end=end)
        else:
            pieces += _pack([start, end], sections[start], newlines, max_size)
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
    if kind is FileKind.PYTHON:
        splitter = python_split
    elif kind is FileKind.MARKDOWN:
        splitter = markdown_split
    else:
        splitter = default_split

    chunks: list[Chunk] = []
    for piece in splitter(text, max_chunk_size):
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
