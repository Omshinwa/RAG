"""CLI entry point: uv run python -m src <command> [options]."""

from typing import NoReturn, TypeVar
import os
import sys
import time

import fire
from pydantic import BaseModel, ValidationError
from tqdm import tqdm

from src.chunker import DEFAULT_MAX_CHUNK_SIZE, Chunk, chunk_file
from src import evaluator
from src.indexer import select_files
from src.models import (MinimalAnswer, MinimalSearchResults, MinimalSource,
                        RagDataset, StudentSearchResults,
                        StudentSearchResultsAndAnswer)
from src.retriever import ChunkIndex
from src.generator import MODEL_NAME, Generator

# The moulinette rejects any retrieved source longer than this.
MAX_CONTEXT_LENGTH = 2000

CHUNKS_FILENAME = "chunks.jsonl"

# answer_dataset's answer when a question has no readable source
NO_SOURCE_ANSWER = "No source was found to answer this question."
# and when the model failed on it
GENERATION_FAILED_ANSWER = "The answer could not be generated."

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


def _load_chunks(processed_dir: str) -> list[Chunk]:
    """Load the chunks `index` wrote."""
    chunks_path = os.path.join(processed_dir, CHUNKS_FILENAME)
    try:
        with open(chunks_path, encoding="utf-8") as f:
            return [Chunk.model_validate_json(line) for line in f]
    except FileNotFoundError:
        _fail(f"{chunks_path} not found, run `index` first")
    except (OSError, UnicodeDecodeError) as e:
        _fail(f"could not read the index: {e}")
    except ValidationError:
        _fail(f"{chunks_path} is corrupted, run `index` again")


def _load_index(processed_dir: str) -> ChunkIndex:
    """Load the chunks `index` wrote and build the BM25 index over them."""
    return ChunkIndex(_load_chunks(processed_dir))


def _read_span(source: MinimalSource,
               files: dict[str, str | None]) -> str | None:
    """Return the text of source's span, None if it can't be read.

    files caches each file's text (None: unreadable), many questions
    hit the same files.
    """
    path = source.file_path
    if path not in files:
        try:
            # newline="" like the chunker, so the offsets match.
            with open(path, encoding="utf-8", newline="") as f:
                files[path] = f.read()
        except (OSError, UnicodeDecodeError):
            files[path] = None
    text = files[path]
    if text is None:
        return None
    span = text[source.first_character_index:source.last_character_index]
    return span if span.strip() else None


class Cli:
    """RAG over the vLLM codebase."""

    def __init__(self) -> None:
        """Start without the model: only the answer commands load it."""
        # Loaded on first use and kept, so a notebook pays for it once.
        self._llm: Generator | None = None

    def _generator(self) -> Generator:
        """Return the Qwen generator, loading it on the first call.

        Exits with an error message if the model can't be loaded.
        """
        if self._llm is None:
            # Offline with no cached copy, a broken download, no memory:
            # transformers and torch raise many types, none should leak
            # out as a traceback.
            try:
                self._llm = Generator()
            except Exception as e:
                _fail(f"could not load {MODEL_NAME}: {e}")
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
        _check_path("raw_dir", raw_dir)
        _check_path("processed_dir", processed_dir)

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
        skipped = 0
        try:
            os.makedirs(processed_dir, exist_ok=True)
            # Write aside then swap, so a crash never leaves half an index.
            with open(tmp_path, "w", encoding="utf-8") as f:
                for source in tqdm(sources, desc="Chunking", unit="file"):
                    try:
                        chunks = chunk_file(source, max_chunk_size)
                    except (OSError, UnicodeDecodeError) as e:
                        # not UTF-8, deleted meanwhile, no permission...
                        tqdm.write(f"warning: skipped {source.path}: {e}",
                                   file=sys.stderr)
                        skipped += 1
                        continue
                    for chunk in chunks:
                        f.write(chunk.model_dump_json() + "\n")
                        count += 1
            os.replace(tmp_path, out_path)
        except OSError as e:
            _fail(f"could not write the index: {e}")

        elapsed = time.perf_counter() - start
        print(f"{count} chunks from {len(sources) - skipped} files "
              f"in {elapsed:.1f}s -> {out_path}")
        if skipped:
            print(f"warning: {skipped} files could not be read, "
                  f"they are not indexed", file=sys.stderr)
        print(f"Ingestion complete! Indices saved under {processed_dir}/")

    def _search(self, query: str, k: int = 10,
                processed_dir: str = "data/processed"
                ) -> list[tuple[Chunk, float]]:
        """Check the arguments, load the index and search it.

        Shared by search and answer. Exits on an invalid argument or a
        missing index.

        Args:
            query: The question, in natural language.
            k: Number of chunks to return.
            processed_dir: Where `index` wrote the chunks.

        Returns:
            Up to k (chunk, BM25 score) pairs, best first.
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
        """Print an answer to query, generated from the k best chunks.

        Args:
            query: The question, in natural language.
            k: Number of chunks retrieved; the model gets those that fit
                its token budget, best first.
            processed_dir: Where `index` wrote the chunks.
        """
        results = self._search(query, k, processed_dir)
        if not results:
            print("no chunk matches this query")
            return
        chunks = [chunk for chunk, _ in results]
        llm = self._generator()
        # Out of GPU memory, a tokenizer error...: torch and transformers
        # raise many types, none should leak out as a traceback.
        try:
            answer = llm.answer(query, chunks)
        except Exception as e:
            _fail(f"could not generate an answer: {e}")
        print(answer)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
        processed_dir: str = "data/processed",
    ) -> None:
        """Answer every question of search results.

        Saves a StudentSearchResultsAndAnswer to save_directory/<results
        file name>: scope save_directory by dataset, like search_dataset.

        Args:
            student_search_results_path: What search_dataset wrote.
            save_directory: Where the answers are written.
            processed_dir: Where `index` wrote the chunks.
        """
        _check_path("student_search_results_path",
                    student_search_results_path)
        _check_path("save_directory", save_directory)
        _check_path("processed_dir", processed_dir)

        start = time.perf_counter()
        results = _load_json(student_search_results_path,
                             StudentSearchResults)
        print(f"Loaded {len(results.search_results)} questions")
        # The results only hold spans: the index gives back their text
        # and context. A span it lacks (another --max_chunk_size) is read
        # from its file.
        by_span = {(c.file_path, c.first_character_index,
                    c.last_character_index): c
                   for c in _load_chunks(processed_dir)}
        files: dict[str, str | None] = {}
        unreadable = 0
        failed = 0
        llm = self._generator()

        answers: list[MinimalAnswer] = []
        for result in tqdm(results.search_results, desc="Answering",
                           unit="question"):
            chunks: list[Chunk] = []
            for source in result.retrieved_sources:
                chunk = by_span.get((source.file_path,
                                     source.first_character_index,
                                     source.last_character_index))
                if chunk is None:
                    text = _read_span(source, files)
                    if text is None:
                        unreadable += 1
                        continue
                    chunk = Chunk(**source.model_dump(), text=text)
                chunks.append(chunk)
            if not chunks:
                answer = NO_SOURCE_ANSWER
            else:
                # One failed question (out of GPU memory...) must not
                # lose the answers of all the others: see answer().
                try:
                    answer = llm.answer(result.question, chunks)
                except Exception as e:
                    tqdm.write(f"warning: question {result.question_id}: "
                               f"{e}", file=sys.stderr)
                    failed += 1
                    answer = GENERATION_FAILED_ANSWER
            answers.append(MinimalAnswer(
                question_id=result.question_id,
                question=result.question,
                retrieved_sources=result.retrieved_sources,
                answer=answer,
            ))
        output = StudentSearchResultsAndAnswer(search_results=answers,
                                               k=results.k)

        out_path = os.path.join(
            save_directory, os.path.basename(student_search_results_path))
        try:
            os.makedirs(save_directory, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(output.model_dump_json(indent=2))
        except OSError as e:
            _fail(f"could not write the answers: {e}")

        if unreadable:
            print(f"warning: {unreadable} sources could not be read, "
                  f"they were left out of the prompts", file=sys.stderr)
        if failed:
            print(f"warning: {failed} answers could not be generated",
                  file=sys.stderr)
        elapsed = time.perf_counter() - start
        print(f"Processed {len(answers)} of {len(results.search_results)} "
              f"questions in {elapsed:.1f}s")
        print(f"Saved student_search_results_and_answer to {out_path}")


if __name__ == "__main__":
    fire.Fire(Cli)
