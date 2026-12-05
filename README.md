`uv sync --no-dev`

# commands

## index
```sh
uv run python -m src index --max_chunk_size 500
uv run python -m src search "how does paged attention work" --k 5
```

## batch search
Search a whole dataset; scope --save_directory by dataset, file names repeat
```sh
uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 10 --save_directory data/output/search_results/UnansweredQuestions

uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
    --k 10 --save_directory data/output/search_results/UnansweredQuestions
```

## evaluate search retrieval
```sh
uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json
```

## answer + answer_dataset
```sh
uv run python -m src answer "how does paged attention work" --k 5

uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions

uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
```
answer_dataset reads each source's text back from the index (or from its file, for a span the index doesn't hold).

## Chunk viewer

`tools/chunk_viewer.html` shows how the chunker cut each file: the whole file in an editor view, each chunk on its own background color.

Build the index first, then serve the project root (not `tools/`, the page reads `data/`):

```sh
uv run python -m src index
python3 -m http.server -b 127.0.0.1 8000
```

Open http://localhost:8000/tools/chunk_viewer.html and pick a file in the tree.

- Hover a chunk to see its context, length and offsets; click to pin it.
- `j` / `k` next / previous chunk, `Esc` unpin, `/` filter files, `p` Markdown preview.
- "Check all files" verifies every chunk against its file (text matches the offsets, no uncovered text, no overlaps).
- After re-indexing, refresh the page.
- Opening the file directly from disk does not work: the browser blocks it from reading `data/`.
- Syntax highlighting and Markdown preview load from a CDN, so they need an internet connection.


# AI

stuff i removed:

for python strat, it used to add the header at the end to body[0] if we could fit it
i found it too complex and simplified the code
```py
        # Glue the header ("class X(Base):") to the first piece if it fits.
        # we calculate the size of the child nodes first, then
        # we decide where we add the header, if we can fit it with the
        # first chunk, we do, otherwise its its own chunk
        body_start = max(
            start, self.newlines[_first_line(kids[0]) - 1])
        body = self._split_body(kids, body_start, end, scope)
        if body and body[0].end - start <= self.max_size:
            body[0] = PreChunk(start, body[0].end, body[0].context)
            return body
        # else: we leave the header in its own chunk and add it at the
        # beginning
        return self.cut_prechunk(start, body_start, scope) + body
```

# BM25

to vizualise the influence of k1 
https://www.desmos.com/calculator/rih3fgne7h?lang=en
x(k_{1}+1)/(x\ +\ k_{1})

k1: more occurence of a word doesnt linearly increase its relevance
b: a match in a shorter chunk counts more than the same match in a long one

# removing common words

QUERY_STOPWORDS remove common words, idf isnt enough, because `how` is a common
word in english, but most of the indexed files are python code where `how` is uncommon

# difficulties

## choosing how to quote each chunk

# following the subjects instructions

Expected project layout for evaluation

All input and output paths (--dataset_path, --save_directory, --student_search_results_path)
must be configurable CLI arguments and must never be hard-coded: the evaluator points
them at the datasets and at dedicated output directories. If the structure or the command interface is not respected, the reference scripts cannot run and the corresponding
checks are considered failed by design.

# moulinette

Rename moulinette-ubuntu/-fedora to moulinette first, then run from the repo root.
The student results come first, the ground-truth AnsweredQuestions dataset second.

```sh
mv moulinette/moulinette/moulinette-fedora moulinette/moulinette/moulinette

./moulinette/moulinette/moulinette evaluate_student_search_results \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    data/datasets/AnsweredQuestions/dataset_docs_public.json \
    --k 10 --max_context_length 2000

./moulinette/moulinette/moulinette evaluate_student_search_results \
    data/output/search_results/UnansweredQuestions/dataset_code_public.json \
    data/datasets/AnsweredQuestions/dataset_code_public.json \
    --k 10 --max_context_length 2000
```

# flow

1. index the corpus

Choose files to ignore in the corpus. indexer.py:20-46
eg: tests/ benchmarks/ tools/
Folders skipped at any depth:
__pycache__/ and node_modules/
every hidden folder (name starts with .), such as .github and .buildkite
any other extension, such as .json, .yaml, .cu or .png

Using different strategy depending on the extension (for python files we use the `ast` library, for markdown we rely on # used for section marking ) to chunk them while keeping context

2. retrieval

Tokenizes the query with the same tokenizer as the chunks, and drops question words like "how", "does" and "vllm".
Looks each token up in the inverted index (token → the chunks containing it, with counts) and adds up the BM25 score for those chunks only. Chunks that share no word with the query are never scored.
Keeps the top k with `heapq.nlargest`.

-> `processed/chunks.jsonl`

# jsonl
Why .jsonl? It holds one JSON object per line. index writes each chunk as soon as the chunker produces it (f.write(chunk.model_dump_json() + "\n")), so the full list never has to sit in memory. A single .json file would be one big array, written all at once at the end. Reading also works line by line, and wc -l gives you the number of chunks. The catch is that the whole file isn't one valid JSON document, so json.load won't read it.