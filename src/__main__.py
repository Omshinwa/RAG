"""CLI entry point: uv run python -m src <command> [options]."""

from typing import NoReturn, TypeVar
import os
import sys
import time

import fire  # type: ignore[import-untyped]
from pydantic import BaseModel, ValidationError
from tqdm import tqdm

from src.chunker import DEFAULT_MAX_CHUNK_SIZE, Chunk, chunk_files
from src import evaluator
from src.indexer import select_files
from src.models import (MinimalSearchResults, MinimalSource, RagDataset,
                        StudentSearchResults)
from src.retriever import ChunkIndex
from src.generator import Generator

# The moulinette rejects any retrieved source longer than this.
MAX_CONTEXT_LENGTH = 2000

CHUNKS_FILENAME = "chunks.jsonl"

# evaluate reports recall at these k (and at the results' own k).
RECALL_KS = (1, 3, 5, 10)

M = TypeVar("M", bound=BaseModel)


def _fail(message: str) -> NoReturn:
    # NoReturn tells the type checker that _fail never returns
    """Print an error and exit without a traceback."""
    print(f"error: {message}", file=sys.stderr)
    sys.exit(1)


def _check_path(name: str, value: object) -> str:
    """Return value if it is a non-empty string, else exit.

    Fire turns a bare `--dataset_path` into True, `--dataset_path 1`
    into an int.
    """
    if not isinstance(value, str) or not value.strip():
        _fail(f"--{name} must be a path, got {value!r}")
    return value


def _check_k(k: object) -> int:
    """Return k if it is a positive integer, else exit."""
    # bool is an int subclass: a bare `--k` must not pass as 1.
    if type(k) is not int or k < 1:
        _fail(f"--k must be a positive integer, got {k!r}")
    return k


def _load_json(path: str, model: type[M]) -> M:
    """Read path and validate it as model, or exit with the reason."""
    try:
        with open(path, encoding="utf-8") as f:
            return model.model_validate_json(f.read())
    except FileNotFoundError:
        _fail(f"{path} not found")
    except (OSError, UnicodeDecodeError) as e:
        _fail(f"could not read {path}: {e}")
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "root"
        _fail(f"{path} is not a valid {model.__name__}: "
              f"{where}: {first['msg']}")


def _load_index(processed_dir: str) -> ChunkIndex:
    """Load the chunks `index` wrote and build the BM25 index over them."""
    chunks_path = os.path.join(processed_dir, CHUNKS_FILENAME)
    try:
        with open(chunks_path, encoding="utf-8") as f:
            chunks = [Chunk.model_validate_json(line) for line in f]
    except FileNotFoundError:
        _fail(f"{chunks_path} not found, run `index` first")
    except (OSError, UnicodeDecodeError) as e:
        _fail(f"could not read the index: {e}")
    except ValidationError:
        _fail(f"{chunks_path} is corrupted, run `index` again")
    return ChunkIndex(chunks)


class Cli:
    """RAG over the vLLM codebase."""

    def __init__(self) -> None:
        # Loaded on first use and kept, so a notebook pays for it once.
        self._llm: Generator | None = None

    def _generator(self) -> Generator:
        if self._llm is None:
            self._llm = Generator()
        return self._llm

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

    def _search(self, query: str, k: int = 10,
                processed_dir: str = "data/processed") -> list[tuple[Chunk, float]]:
        """
        search and return the Chunks (with their score)
        """
        # Fire turns `search 42` into an int, `search` alone into True.
        if not isinstance(query, str) or not query.strip():
            _fail(f"query must be a non-empty string, got {query!r}")
        _check_k(k)
        _check_path("processed_dir", processed_dir)

        index = _load_index(processed_dir)
        results = index.search(query, k)
        return results

    def search(self, query: str, k: int = 10,
               processed_dir: str = "data/processed") -> None:
        """Print the k chunks that best match query, best first.

        Args:
            query: The question, in natural language.
            k: Number of chunks to return.
            processed_dir: Where `index` wrote the chunks.
        """
        results = self._search(query, k, processed_dir)
        if not results:
            print("no chunk matches this query")
        for rank, (chunk, score) in enumerate(results, 1):
            print(f"{rank:>2}. {score:6.2f}  {chunk.file_path}:"
                  f"{chunk.first_character_index}-"
                  f"{chunk.last_character_index}  {chunk.context}")

    def search_dataset(self, dataset_path: str, k: int = 10,
                       save_directory: str = "data/output/search_results",
                       processed_dir: str = "data/processed") -> None:
        """Search every question of a dataset, save a StudentSearchResults.

        The output is save_directory/<dataset file name>: scope
        save_directory by dataset (AnsweredQuestions...), the public
        datasets share file names.

        Args:
            dataset_path: A RagDataset JSON file.
            k: Number of sources per question.
            save_directory: Where the results are written.
            processed_dir: Where `index` wrote the chunks.
        """
        _check_path("dataset_path", dataset_path)
        _check_k(k)
        _check_path("save_directory", save_directory)
        _check_path("processed_dir", processed_dir)

        start = time.perf_counter()
        dataset = _load_json(dataset_path, RagDataset)
        index = _load_index(processed_dir)
        search_results: list[MinimalSearchResults] = []
        for question in tqdm(dataset.rag_questions, desc="Searching",
                             unit="question"):
            sources = [MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.first_character_index,
                last_character_index=chunk.last_character_index,
            ) for chunk, _ in index.search(question.question, k)]
            search_results.append(MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources,
            ))
        output = StudentSearchResults(search_results=search_results, k=k)

        out_path = os.path.join(save_directory,
                                os.path.basename(dataset_path))
        try:
            os.makedirs(save_directory, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(output.model_dump_json(indent=2))
        except OSError as e:
            _fail(f"could not write the results: {e}")

        elapsed = time.perf_counter() - start
        print(f"{len(search_results)} questions in {elapsed:.1f}s")
        print(f"Saved student_search_results to {out_path}")

    def evaluate(self, student_search_results_path: str,
                 dataset_path: str) -> None:
        """Print recall@k of search results against an answered dataset.

        For testing only: the official score is the moulinette's.

        Args:
            student_search_results_path: What search_dataset wrote.
            dataset_path: The AnsweredQuestions dataset of the same
                questions.
        """
        _check_path("student_search_results_path",
                    student_search_results_path)
        _check_path("dataset_path", dataset_path)

        results = _load_json(student_search_results_path,
                             StudentSearchResults)
        dataset = _load_json(dataset_path, RagDataset)

        # The moulinette rejects the whole file for any of these.
        too_many = sum(len(r.retrieved_sources) > results.k
                       for r in results.search_results)
        too_long = sum(s.last_character_index - s.first_character_index
                       > MAX_CONTEXT_LENGTH
                       for r in results.search_results
                       for s in r.retrieved_sources)
        if too_many:
            print(f"warning: {too_many} questions have more than "
                  f"k={results.k} sources", file=sys.stderr)
        if too_long:
            print(f"warning: {too_long} sources are longer than "
                  f"{MAX_CONTEXT_LENGTH} characters", file=sys.stderr)

        ks = sorted({k for k in RECALL_KS if k <= results.k} | {results.k})
        evaluation = evaluator.evaluate(dataset, results, ks)
        if not evaluation.evaluated:
            _fail(f"{dataset_path} has no question with sources, "
                  f"use an AnsweredQuestions dataset")
        if evaluation.missing:
            print(f"warning: {evaluation.missing} questions have no "
                  f"search result, they score 0", file=sys.stderr)

        print(f"{evaluation.evaluated} questions, k={results.k}")
        print("  ".join(f"Recall@{k}: {recall:.3f}"
                        for k, recall in evaluation.recalls.items()))

    def answer(self, query: str, k: int = 10,
               processed_dir: str = "data/processed") -> None:
        print("it does load new code")
        return
        results = self._search(query, k, processed_dir)
        if not results:
            print("no chunk matches this query")
            return
        chunks = [chunk for chunk, _ in results]
        print(self._generator().answer(query, chunks))


if __name__ == "__main__":
    fire.Fire(Cli)
