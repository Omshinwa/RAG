"""CLI entry point: uv run python -m src <command> [options]."""

from typing import NoReturn
import os
import sys
import time

import fire  # type: ignore[import-untyped]
from tqdm import tqdm

from src.chunker import DEFAULT_MAX_CHUNK_SIZE, chunk_files
from src.indexer import select_files

# The moulinette rejects any retrieved source longer than this.
MAX_CONTEXT_LENGTH = 2000

CHUNKS_FILENAME = "chunks.jsonl"


def _fail(message: str) -> NoReturn:
    # NoReturn tells the type checker that _fail never returns
    """Print an error and exit without a traceback."""
    print(f"error: {message}", file=sys.stderr)
    sys.exit(1)


class Cli:
    """RAG over the vLLM codebase."""

    def index(
        self,
        max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
        raw_dir: str = "data/raw",
        processed_dir: str = "data/processed",
    ) -> None:
        """Chunk the corpus and save the chunks under processed_dir.

        Args:
            max_chunk_size: Upper bound on each chunk's length, in
                characters (1 to 2000).
            raw_dir: Corpus root to ingest.
            processed_dir: Where the index is written.
        """
        # Fire passes whatever was typed: "abc" is a str, a bare flag True.
        if type(max_chunk_size) is not int:
            _fail(f"--max_chunk_size must be an integer, "
                  f"got {max_chunk_size!r}")
        if not 1 <= max_chunk_size <= MAX_CONTEXT_LENGTH:
            _fail(f"--max_chunk_size must be between 1 and "
                  f"{MAX_CONTEXT_LENGTH}, got {max_chunk_size}")

        start = time.perf_counter()
        try:
            sources = select_files(raw_dir)
        except FileNotFoundError as e:
            _fail(str(e))
        if not sources:
            _fail(f"no file to index under {raw_dir}")

        out_path = os.path.join(processed_dir, CHUNKS_FILENAME)
        tmp_path = out_path + ".tmp"
        count = 0
        try:
            os.makedirs(processed_dir, exist_ok=True)
            # Write aside then swap, so a crash never leaves half an index.
            with open(tmp_path, "w", encoding="utf-8") as f:
                progress = tqdm(sources, desc="Chunking", unit="file")
                for chunk in chunk_files(progress, max_chunk_size):
                    f.write(chunk.model_dump_json() + "\n")
                    count += 1
            os.replace(tmp_path, out_path)
        except OSError as e:
            _fail(f"could not write the index: {e}")

        elapsed = time.perf_counter() - start
        print(f"{count} chunks from {len(sources)} files "
              f"in {elapsed:.1f}s -> {out_path}")
        print(f"Ingestion complete! Indices saved under {processed_dir}/")

    def search(self, query, k):
        # uv run python - m src search "how does paged attention work" - -k 5
        return "cool"


if __name__ == "__main__":
    fire.Fire(Cli)
