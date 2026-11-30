"""Chunk with both header strategies, to compare them in chunk_viewer.html.

    .venv/bin/python tools/chunk_variants.py 500 data/raw/.../generate_argparse.py

writes data/processed/chunks_body_start.jsonl and chunks_start.jsonl.
No file argument: the whole corpus.

body_start: current code. The body is split from the first child's line,
            then the header is glued to the first piece if it fits.
start:      the first child owns the header: _split_body(kids, start, ...).
"""
import ast
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import chunker  # noqa: E402
from src.indexer import select_files  # noqa: E402

OUT = "data/processed/chunks_{}.jsonl"


def split_node_start(self: chunker.Cutter, node: chunker._Node, start: int,
                     end: int, scope: str) -> list[chunker.PreChunk]:
    """Cutter._split_node, but the first child owns the header."""
    if isinstance(node, chunker._SCOPES):
        scope = f"{scope}.{node.name}" if scope else node.name
    kids = [n for n in ast.iter_child_nodes(node)
            if isinstance(n, (ast.stmt, ast.excepthandler))]
    if not kids:
        return self.cut_prechunk(start, end, scope)
    return self._split_body(kids, start, end, scope)


def main() -> None:
    size = int(sys.argv[1])
    only = set(sys.argv[2:])
    sources = [s for s in select_files() if not only or s.path in only]
    if not sources:
        sys.exit(f"no corpus file matches {sorted(only)}")
    variants = {"body_start": chunker.Cutter._split_node,
                "start": split_node_start}
    for name, split_node in variants.items():
        chunker.Cutter._split_node = split_node  # type: ignore[method-assign]
        path = OUT.format(name)
        with open(path, "w", encoding="utf-8") as f:
            for chunk in chunker.chunk_files(sources, size):
                f.write(chunk.model_dump_json() + "\n")
        print(path)


if __name__ == "__main__":
    main()
