"""Chunking: cut each selected file into spans of at most max_chunk_size.

Two strategies, picked by SourceFile.kind:
    PYTHON: follow the AST. Top-level statements are packed together;
        a class or function too big for one chunk is opened up and its
        body split the same way. Lines, then a hard cut, are the fallback.
    TEXT: one chunk per Markdown heading section (headings inside code
        fences don't count). A section too big for one chunk is split at
        blank lines, then lines, then a hard cut.

Spans are [first_character_index, last_character_index) on the file read
as UTF-8 with newlines untranslated, the datasets' convention:
chunk.text == content[chunk.first_character_index:chunk.last_character_index]
"""

import ast
import re
import sys
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator, Sequence
from itertools import pairwise
from typing import NamedTuple

from pydantic import BaseModel

from src.indexer import FileKind, SourceFile

DEFAULT_MAX_CHUNK_SIZE = 2000

# what ast counts as a line break:
_NEWLINE = re.compile(r"\r\n|\r|\n")
# détecte l'ouverture (ou la fermeture) d'un bloc de code
# ``` ou tab
_FENCE = re.compile(r"[ \t]*(`{3,}|~{3,})")
# détecte un titre Markdown de type ATX :
_HEADING = re.compile(r"[ \t]{0,3}(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")

_Span = tuple[int, int]


class Chunk(BaseModel):
    """A contiguous span of a corpus file.

    Attributes:
        file_path: Corpus path, verbatim from SourceFile.path.
        first_character_index: Span start, inclusive.
        last_character_index: Span end, exclusive.
        text: The span's content.
        context: Where the span sits, absent from text when the chunk is
            a piece of something bigger: the enclosing Python scope
            ("Class.method") or the Markdown heading breadcrumb
            ("Title > Section"). Worth indexing alongside text.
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
    """Offsets helpers shared by both strategies, for one file."""

    def __init__(self, text: str, max_size: int) -> None:
        self.text = text
        self.max_size = max_size
        # line_starts[i] is the offset of line i + 1 (ast numbering).
        self.line_starts: list[int] = [0]
        self.line_starts.extend(m.end() for m in _NEWLINE.finditer(text))

    def line_start(self, lineno: int) -> int:
        """Offset of the first character of a 1-based line."""
        return self.line_starts[lineno - 1]

    def line_end(self, lineno: int) -> int:
        """Offset just past a 1-based line, its newline included."""
        if lineno < len(self.line_starts):
            return self.line_starts[lineno]
        return len(self.text)

    def line_cuts(self, start: int, end: int) -> list[int]:
        """[start, every line start inside (start, end), end]."""
        lo = bisect_right(self.line_starts, start)
        hi = bisect_left(self.line_starts, end)
        return [start, *self.line_starts[lo:hi], end]

    def pack(self, cuts: list[int], by_line: bool = True) -> list[_Span]:
        """Greedily join consecutive [cuts[i], cuts[i+1]) units.

        A unit longer than max_size is first re-cut at its lines (when
        by_line), else hard-cut every max_size characters.
        """
        units: list[_Span] = []
        for a, b in pairwise(cuts):
            if b - a <= self.max_size:
                units.append((a, b))
            elif by_line:
                units.extend(self.pack(self.line_cuts(a, b), by_line=False))
            else:
                units.extend(
                    (i, min(i + self.max_size, b))
                    for i in range(a, b, self.max_size)
                )
        return _merge(units, self.max_size)


def _merge(spans: list[_Span], max_size: int) -> list[_Span]:
    """Join adjacent spans while the result stays within max_size."""
    out: list[_Span] = []
    for a, b in spans:
        if out and b - out[-1][0] <= max_size:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


# --- Python ---------------------------------------------------------------


def _children(node: ast.AST) -> list[ast.stmt | ast.excepthandler]:
    """Statements nested directly in node (body, else, except, finally)."""
    kids = [
        n for n in ast.iter_child_nodes(node)
        if isinstance(n, (ast.stmt, ast.excepthandler))
    ]
    return sorted(kids, key=_first_line)


def _first_line(node: ast.stmt | ast.excepthandler) -> int:
    """First line of a statement, decorators included."""
    decorators: list[ast.expr] = getattr(node, "decorator_list", [])
    return min([node.lineno, *(d.lineno for d in decorators)])


class _PythonSplitter(_Splitter):
    def split(self) -> list[_Piece]:
        try:
            tree = ast.parse(self.text)
        except (SyntaxError, ValueError):  # not Python 3, null bytes, ...
            return [_Piece(a, b, "") for a, b in
                    self.pack(self.line_cuts(0, len(self.text)))]
        return self.split_body(tree.body, 0, len(self.text), "")

    def split_body(
        self,
        nodes: Sequence[ast.stmt | ast.excepthandler],
        start: int,
        end: int,
        scope: str,
    ) -> list[_Piece]:
        """Split sibling statements covering [start, end).

        Each statement owns the comments and blank lines above it. Small
        statements are packed together; an oversized one is split on its
        own, and its pieces are never packed with its neighbours.
        """
        if not nodes:
            return [_Piece(a, b, scope)
                    for a, b in self.pack(self.line_cuts(start, end))]
        groups: list[list[_Piece]] = []
        loose: list[_Span] = []
        seg_start = start
        for i, node in enumerate(nodes):
            last = i == len(nodes) - 1
            seg_end = end if last else self.line_end(node.end_lineno or 0)
            if seg_end <= seg_start:  # shares a line with the previous one
                continue
            if seg_end - seg_start <= self.max_size:
                loose.append((seg_start, seg_end))
            else:
                if loose:
                    groups.append([_Piece(a, b, scope) for a, b in
                                   _merge(loose, self.max_size)])
                    loose = []
                groups.append(self.split_node(node, seg_start, seg_end, scope))
            seg_start = seg_end
        if loose:
            groups.append([_Piece(a, b, scope)
                           for a, b in _merge(loose, self.max_size)])
        return [piece for group in groups for piece in group]

    def split_node(
        self,
        node: ast.stmt | ast.excepthandler,
        start: int,
        end: int,
        scope: str,
    ) -> list[_Piece]:
        """Split one oversized statement: header, then its body."""
        name = getattr(node, "name", None)
        inner = f"{scope}.{name}" if scope and name else name or scope
        kids = _children(node)
        if kids:
            body_start = self.line_start(_first_line(kids[0]))
            if start < body_start < end:
                header = self.pack(self.line_cuts(start, body_start))
                body = self.split_body(kids, body_start, end, inner)
                # The header (e.g. "class X(Base):") is usually a line or
                # two: glue it to the first body piece when it fits.
                if (len(header) == 1 and body
                        and body[0].end - header[0][0] <= self.max_size):
                    body[0] = body[0]._replace(start=header[0][0])
                    return body
                return [_Piece(a, b, inner) for a, b in header] + body
        # One-liner, match statement, huge literal...: cut at lines.
        return [_Piece(a, b, inner)
                for a, b in self.pack(self.line_cuts(start, end))]


# --- Markdown / text ------------------------------------------------------


class _TextSplitter(_Splitter):
    def split(self) -> list[_Piece]:
        sections, paragraph_starts = self.scan()
        pieces: list[_Piece] = []
        for start, end, context in sections:
            if end - start <= self.max_size:
                pieces.append(_Piece(start, end, context))
                continue
            lo = bisect_right(paragraph_starts, start)
            hi = bisect_left(paragraph_starts, end)
            cuts = [start, *paragraph_starts[lo:hi], end]
            pieces.extend(_Piece(a, b, context) for a, b in self.pack(cuts))
        return pieces

    def scan(self) -> tuple[list[tuple[int, int, str]], list[int]]:
        """Find heading sections and paragraph starts outside fences.

        Returns:
            (sections, paragraph_starts). Sections are (start, end,
            breadcrumb) and tile the whole text. Paragraph starts are the
            offsets of lines that follow a blank line.
        """
        sections: list[tuple[int, int, str]] = []
        paragraph_starts: list[int] = []
        stack: list[tuple[int, str]] = []  # open headings (level, title)
        section_start, context = 0, ""
        fence = ""  # opening fence while inside a code block
        prev_blank = False
        for start, end in pairwise([*self.line_starts, len(self.text)]):
            line = self.text[start:end].rstrip("\r\n")
            blank = not line.strip()
            if fence:
                closing = line.strip()
                if (len(closing) >= len(fence)
                        and closing == fence[0] * len(closing)):
                    fence = ""
            elif match := _FENCE.match(line):
                fence = match.group(1)
            elif match := _HEADING.match(line):
                if start > section_start:
                    sections.append((section_start, start, context))
                level = len(match.group(1))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, match.group(2)))
                section_start = start
                context = " > ".join(title for _, title in stack)
            if prev_blank and not blank and (not fence or _FENCE.match(line)):
                paragraph_starts.append(start)
            prev_blank = blank
        if len(self.text) > section_start:
            sections.append((section_start, len(self.text), context))
        return sections, paragraph_starts


# :::::::::  :::    ::: :::::::::  :::        ::::::::::: ::::::::
# :+:    :+: :+:    :+: :+:    :+: :+:            :+:    :+:    :+:
# +:+    +:+ +:+    +:+ +:+    +:+ +:+            +:+    +:+
# +#++:++#+  +#+    +:+ +#++:++#+  +#+            +#+    +#+
# +#+        +#+    +#+ +#+    +#+ +#+            +#+    +#+
# #+#        #+#    #+# #+#    #+# #+#            #+#    #+#    #+#
# ###         ########  #########  ########## ########### ########


def chunk_text(
    file_path: str,
    text: str,
    kind: FileKind,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
) -> list[Chunk]:
    """Split a file's content into chunks.

    Args:
        file_path: Stored verbatim on every chunk.
        text: The whole file content.
        kind: Strategy to apply.
        max_chunk_size: Upper bound on each chunk's length, in characters.

    Returns:
        Chunks in file order, trimmed of surrounding whitespace, never
        empty, never overlapping, each at most max_chunk_size long.

    Raises:
        ValueError: If max_chunk_size is below 1.
    """
    if max_chunk_size < 1:
        raise ValueError(f"max_chunk_size must be >= 1, got {max_chunk_size}")
    splitter: _PythonSplitter | _TextSplitter
    if kind is FileKind.PYTHON:
        splitter = _PythonSplitter(text, max_chunk_size)
    else:
        splitter = _TextSplitter(text, max_chunk_size)

    chunks: list[Chunk] = []
    for start, end, context in splitter.split():
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            chunks.append(Chunk(
                file_path=file_path,
                first_character_index=start,
                last_character_index=end,
                text=text[start:end],
                context=context,
            ))
    return chunks


def chunk_file(
    source: SourceFile, max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE
) -> list[Chunk]:
    """Read one selected file and split it.

    Raises:
        OSError: If the file can't be read.
        ValueError: If max_chunk_size is below 1.
    """
    # newline="" keeps \r\n as two characters so offsets match the file.
    with open(source.path, encoding="utf-8", errors="replace",
              newline="") as f:
        text = f.read()
    return chunk_text(source.path, text, source.kind, max_chunk_size)


def chunk_files(
    sources: Iterable[SourceFile],
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
) -> Iterator[Chunk]:
    """Chunk every file, skipping (with a warning) those that can't be read.

    Wrap sources in tqdm for a progress bar.

    Raises:
        ValueError: If max_chunk_size is below 1.
    """
    for source in sources:
        try:
            yield from chunk_file(source, max_chunk_size)
        except OSError as e:
            print(f"warning: skipped {source.path}: {e}", file=sys.stderr)
