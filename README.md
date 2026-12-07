*This project has been created as part of the 42 curriculum by wiwu.*

# RAG against the machine

## Description

A Retrieval-Augmented Generation (RAG) system that answers questions about the
[vLLM](https://github.com/vllm-project/vllm) 0.10.1 codebase.

A language model only knows what it was trained on. Instead of retraining it,
RAG looks up the relevant passages at question time and hands them to the
model. This project does that in three steps:

1. **Index**: cut every useful file of the vLLM repository into chunks of at
   most 2000 characters, with a strategy for Python code and another for
   Markdown.
2. **Retrieve**: rank the chunks against a question with BM25 and return the
   top k as source locations (file path and character range).
3. **Generate**: give the best chunks to `Qwen/Qwen3-0.6B`, a small local
   model, and have it answer from them only.

On top of that, the project **Evaluate**s retrieval quality with recall@k against
reference datasets.

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Required Recall@5 |
|---|---|---|---|---|---|
| docs (100 questions) | 0.69 | 0.85 | **0.87** | 0.89 | 0.80 |
| code (99 questions) | 0.62 | 0.81 | **0.90** | 0.93 | 0.50 |

## Instructions

### Requirements

- [uv](https://docs.astral.sh/uv/), the only package manager used. It installs
  Python 3.12 or later if needed.
- A few GB of free disk space: PyTorch and the model weights (about 1.4 GB,
  downloaded from Hugging Face on the first `answer`) are large.

### Data layout

`data/` is not in the repository. Put the corpus and the datasets there,
and run every command from the repository root.

```
data/
├── raw/vllm-0.10.1/                 # the corpus
├── datasets/
│   ├── UnansweredQuestions/         # questions only
│   └── AnsweredQuestions/           # questions with reference sources
├── processed/                       # written by `index`
└── output/                          # written by `search_dataset` and `answer_dataset`
```

### Install

```sh
make install        # runs uv sync
```

### Run

Every command is `uv run python -m src <command> [options]`. Without a
command, the CLI lists them; `<command> --help` shows its options.

| Command | What it does |
|---|---|
| `index [--max_chunk_size 2000]` | Chunk `data/raw/` and save the index under `data/processed/` |
| `search <query> [--k 10]` | Print the k best chunks for one question |
| `search_dataset --dataset_path <file> [--k 10] --save_directory <dir>` | Search every question of a dataset, write a `StudentSearchResults` JSON file |
| `answer <query> [--k 10]` | Answer one question from its k best chunks |
| `answer_dataset --student_search_results_path <file> --save_directory <dir>` | Answer every question of a search results file, write a `StudentSearchResultsAndAnswer` JSON file |
| `evaluate --student_search_results_path <file> --dataset_path <file>` | Print recall@k of search results against an `AnsweredQuestions` dataset |

The output file keeps the input file's name, so scope `--save_directory` by
dataset: the public datasets share file names. `--raw_dir` and
`--processed_dir` move the corpus and the index away from their defaults.

### Makefile

| Rule | What it does |
|---|---|
| `make install` | Install the dependencies with uv |
| `make run ARGS='...'` | Run the CLI, e.g. `make run ARGS='search "what is LoRA" --k 5'` |
| `make debug ARGS='...'` | Same, under `pdb` |
| `make clean` | Remove `__pycache__/` and `.mypy_cache/` |
| `make lint` | `flake8 .` and `mypy .` with the subject's flags |

## Example usage

Index the corpus, then ask a question:

```console
$ uv run python -m src index --max_chunk_size 2000
10958 chunks from 985 files in 2.0s -> data/processed/chunks.jsonl
Ingestion complete! Indices saved under data/processed/

$ uv run python -m src search "How do I enable LoRA adapters when serving a model?" --k 5
 1.  37.52  data/raw/vllm-0.10.1/docs/features/lora.md:4070-4693  LoRA Adapters > Serving LoRA Adapters
 2.  32.40  data/raw/vllm-0.10.1/docs/features/lora.md:6100-8080  LoRA Adapters > Dynamically serving LoRA Adapters > Using Plugins
 3.  31.22  data/raw/vllm-0.10.1/docs/features/lora.md:2072-4069  LoRA Adapters > Serving LoRA Adapters
 4.  29.84  data/raw/vllm-0.10.1/docs/features/lora.md:13485-15147  LoRA Adapters > Default LoRA Models For Multimodal Models
 5.  29.52  data/raw/vllm-0.10.1/docs/features/lora.md:0-1882  LoRA Adapters

$ uv run python -m src answer "How do I enable LoRA adapters when serving a model?" --k 5
To enable LoRA adapters when serving a model, you can use the `--enable-lora` flag with the path to your LoRA adapter. For example, you can specify the adapter path in the server command line as follows: `vllm serve model --enable-lora --lora-modules sql-lora=$HOME/.cache/huggingface/hub/models--yard1--llama-2-7b-sql-lora-test/snapshots/0dfa347e8877a4d4ed19ee56c140fa518470028c/`.
```

Each search result is a rank, a BM25 score, the file and character range
`[first, last)`, and the chunk's context (its heading breadcrumb, or its
class and method).

Run the full pipeline on a dataset:

```console
$ uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 10 --save_directory data/output/search_results/UnansweredQuestions
100 questions in 2.2s
Saved student_search_results to data/output/search_results/UnansweredQuestions/dataset_docs_public.json

$ uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
100 questions, k=10
Recall@1: 0.690  Recall@3: 0.850  Recall@5: 0.870  Recall@10: 0.890

$ uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

The official score comes from the moulinette (Linux builds, so it does not run
on macOS). Rename `moulinette-ubuntu` or `moulinette-fedora` to `moulinette`,
then pass the search results first and the reference dataset second:

```sh
./moulinette/moulinette/moulinette evaluate_student_search_results \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    data/datasets/AnsweredQuestions/dataset_docs_public.json \
    --k 10 --max_context_length 2000
```

Bad input gives a one-line error, never a traceback:

```console
$ uv run python -m src search "paged attention" --k 0
error: --k must be a positive integer, got 0
$ uv run python -m src search_dataset --dataset_path nope.json
error: nope.json not found
```

### Chunk viewer

`tools/chunk_viewer.html` shows how the chunker cut each file: the whole file
in an editor view, each chunk on its own background color. Build the index,
then serve the repository root (the page reads `data/`):

```sh
uv run python -m src index
python3 -m http.server -b 127.0.0.1 8000
```

Open http://localhost:8000/tools/chunk_viewer.html and pick a file.

- Hover a chunk to see its context, length and offsets; click to pin it.
- `j` / `k` next / previous chunk, `Esc` unpin, `/` filter files, `p`
  Markdown preview.
- "Check all files" verifies every chunk against its file: the text matches
  the offsets, no text is left uncovered, no chunks overlap.
- Opening the file straight from disk does not work: the browser blocks it
  from reading `data/`. Syntax highlighting and the Markdown preview load from
  a CDN, so they need an internet connection.

## System architecture

```
          index                                   search, search_dataset
data/raw/ ───► indexer ───► chunker ───► data/processed/chunks.jsonl
                                                    │
                                                    ▼
                          question ───► retriever (BM25) ───► top-k chunks
                                                                  │
                          ┌───────────────────────────────────────┤
                          ▼                                       ▼
            spans ─► search results JSON            chunk text ─► generator
                          │                                    (Qwen3-0.6B)
                          ▼                                       │
               evaluator, moulinette                              ▼
                 (recall@k)                                     answer
```

| Module | Role |
|---|---|
| `src/indexer.py` | Walks `data/raw/` and picks the files to index, each with a chunking strategy |
| `src/chunker.py` | Cuts each file into `Chunk`s: file path, character range, text, context |
| `src/retriever.py` | Tokenizer and BM25 inverted index; `ChunkIndex` searches chunks with a question |
| `src/generator.py` | Loads Qwen3-0.6B and answers a question from chunks |
| `src/evaluator.py` | Recall@k, with the moulinette's overlap rule |
| `src/models.py` | The pydantic models exchanged between the stages, as given by the subject |
| `src/__main__.py` | The Fire CLI: checks arguments, reads and writes files, shows progress bars |

`index` streams chunks to `data/processed/chunks.jsonl`, one JSON object per
line. Each search command loads that file and builds the BM25 index in memory
(under 2 seconds), then answers each query in about 5 ms. `answer_dataset`
only gets character ranges from the search results file: it finds each
chunk's text and context back in the index, or reads the range from the
corpus file if the index was rebuilt with another chunk size.

### Answer generation

The best chunks go into the prompt in rank order, each wrapped in a tag that
names its file and context:

```
<source id="1" file="docs/features/lora.md" context="LoRA Adapters > Serving LoRA Adapters">
...chunk text...
</source>
```

Chunks are added until the next one would pass a budget of 3000 tokens, which
leaves out the weakest ones: a 0.6B model loses track in long contexts. The
system prompt tells the model to use only the sources, to say so when they do
not hold the answer, and to keep to a few sentences. Qwen3's thinking mode is
off and decoding is greedy, so the same question gives the same answer. The
model runs on Apple's GPU (MPS) or CUDA when available, otherwise on the CPU.

## Chunking strategy

### What gets indexed

832 Python files, 152 Markdown files and the root `CMakeLists.txt`, which
answers some docs questions. These are skipped:

- `tests/`, `benchmarks/`, `tools/`, `docker/`, `requirements/`, `csrc/`,
  `cmake/` and `examples/`: the public datasets only cite `vllm/`, `docs/`
  and files at the root, and every extra chunk can push a right one down the
  ranking;
- hidden folders (`.github`, `.buildkite`...), `__pycache__/`,
  `node_modules/` and empty files;
- every other extension (`.json`, `.yaml`, `.cu`, `.png`...).

### Python: cut on statements

Blank lines and `#` are not reliable boundaries in code, so Python files are
parsed with the standard `ast` module and cut between statements:

1. The module's top-level statements are packed together in file order, as
   many as fit in one chunk.
2. A statement too big for a chunk (a long class, function, `if`, `try`...)
   gets chunks of its own: its child statements are packed the same way, and
   so on down. Its header (`class X(Base):`) goes with the first child.
3. A statement with no child statement to cut on (a huge literal) is cut at
   line ends, and a line longer than a chunk every `max_chunk_size`
   characters.

Each statement owns the comments, decorators and blank lines above it, so a
comment stays with the code it describes. A chunk taken from
inside a split class or function gets its scope as context, for example
`PagedAttention.forward_decode`.

### Markdown: cut on headings

A Markdown file is read as sections that each start at a heading. Whole
sections are packed together, as many as fit in one chunk. A section too big
for one chunk is cut at line ends. Lines starting with `#` inside a fenced
code block are shell comments, not headings, and are ignored. Each chunk's
context is the heading breadcrumb where it starts, for example
`LoRA Adapters > Serving LoRA Adapters`.

`.txt` files have no headings (`#` starts a comment in `CMakeLists.txt`) and
are only cut at line ends.

### Common rules

Chunks are at most `--max_chunk_size` characters (default and maximum 2000,
the moulinette's limit), never empty, and trimmed of surrounding whitespace.
Their character ranges are exact: files are read with `newline=""`, so a
Windows `\r\n` counts as the two characters it is on disk. With
the default size, the corpus gives 10,958 chunks with a median length of
about 1,390 characters.

## Retrieval method

Retrieval uses [BM25](https://en.wikipedia.org/wiki/Okapi_BM25), a lexical
ranking function. A chunk's score for a query is the sum, over the query's
tokens t found in the chunk:

```
idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))
```

- `tf`: how many times t is in the chunk. With `k1 = 1.5`, each repetition
  adds less than the one before: the tenth "lora" matters less than the
  first.
- `idf(t)`: high for rare tokens ("pagedattention"), close to 0 for tokens
  in every chunk.
- `len / avg_len`: with `b = 0.75`, a match in a short chunk counts more than
  the same match in a long one.

The k1 curve can be explored [on Desmos](https://www.desmos.com/calculator/rih3fgne7h?lang=en).

**Tokens.** Words are lowercased. An identifier also gives its snake_case and
camelCase parts, so a question can match it whether it quotes it or
paraphrases it:

```
PagedAttention    -> pagedattention, paged, attention
trust_remote_code -> trust_remote_code, trust, remote, code
```

One-character tokens are dropped. Each chunk is indexed with its file path
and its context, not only its text: a question about LoRA matches
`docs/features/lora.md` and the `LoRA Adapters > ...` headings, even in a
chunk whose text never repeats the word.

**Query.** The query goes through the same tokenizer, minus question words
("how", "does", "what", "the"...). If nothing is left ("how does it work"),
the query is searched as typed.

**Ranking.** The index is inverted: for each token, the chunks that hold it
and how many times. Only those chunks are scored, and `heapq.nlargest` keeps
the top k. A chunk that shares no token with the query is never returned, so
a query can get fewer than k results.

## Performance analysis

### Recall@k

The scores in the Description are for `--max_chunk_size 2000` and `--k 10`,
measured with `evaluate`. It counts a reference source as found when a result
is in the same file and their character ranges have an IoU of at least 0.05,
like the moulinette. Every question of the public datasets has exactly one
reference source.

### Effect of the chunk size

| `--max_chunk_size` | Chunks | docs R@1 / R@5 / R@10 | code R@1 / R@5 / R@10 |
|---|---|---|---|
| 500 | 42,032 | 0.68 / 0.82 / 0.86 | 0.53 / 0.90 / 0.94 |
| 1000 | 21,636 | 0.71 / 0.85 / 0.87 | 0.68 / 0.86 / 0.94 |
| 1500 | 14,386 | 0.71 / 0.88 / 0.88 | 0.60 / 0.87 / 0.94 |
| 2000 | 10,958 | 0.69 / 0.87 / 0.89 | 0.62 / 0.90 / 0.93 |

- **Docs** recall@5 rises with the chunk size. Probably because an answer
  usually sits in one Markdown section: a bigger chunk keeps the section
  whole with its heading, so more of the question's words land in the same
  chunk.
- **Code** recall@1 is best at 1000, probably because a chunk is then often
  a single function. Recall@10 barely moves (0.93 to 0.94): the chunk size
  changes the ranking more than whether the right place is found at all.
- **2000** is kept as the default, as in the subject: best code recall@5,
  docs recall@5 within one question of the best, and the fewest chunks to
  load.

### Where it fails

The misses fall into a few patterns:

- **Similar files**: the right content, but a sibling file with the same
  vocabulary ranks higher, such as `deepseek_mtp.py` instead of `deepseek.py`,
  or another `fused_moe/` implementation.
- **Right file, wrong range**: the file comes first, but with a chunk of
  another part of it, for example in `linear.py` or `quark.md`.
- **Docs answered by code**: "What method does vLLM's LLM class provide for
  generating embedding vectors?" finds `vllm/entrypoints/llm.py` while the
  reference is `docs/models/pooling_models.md`.

Word counts alone can hardly tell these apart; semantic embeddings or a
reranker (see the subject's bonus part) could.

### Speed

| Step | Time | Limit |
|---|---|---|
| `index`, whole corpus (985 files) | about 2 s | 5 min |
| `search_dataset`, 100 questions | about 2 s, most of it building the index | 90 s for 200 questions |
| One query on a loaded index | about 5 ms | |

The index file, `chunks.jsonl`, is 16 MB. Answer generation is far slower
than retrieval, and its speed depends on the hardware.

## Design decisions

- **BM25 over TF-IDF.** The subject allows either; BM25 adds saturation and
  length normalization, which matter when chunks range from a few lines to
  2000 characters. Lexical search fits the questions, which often quote an
  identifier verbatim (`trust_remote_code`, `FusedMoE`), and runs on any CPU
  without a second model.
- **The index on disk is the chunks, not the BM25 tables.** `chunks.jsonl`
  holds each chunk's range, text and context; the inverted index is rebuilt
  from it on load in under 2 seconds. One readable file is simpler than
  serializing postings, and the chunk viewer reads it as is.
- **JSON Lines.** `index` writes each chunk as soon as it is cut, so the
  corpus never sits in memory as one list, and `wc -l` counts the chunks. It
  writes to a temporary file and swaps it in at the end, so an interrupted run
  never leaves half an index.
- **The header always goes with the first child.** A split class's header is
  glued to its first statement. An earlier version measured the children
  first and glued the header only when it fit; it was dropped as too complex.
- **Pydantic for data, plain classes for services.** The models exchanged
  between stages (`Chunk` and those in `models.py`) are validated on every
  read and write; `ChunkIndex`, `BM25`, `Generator` and the CLI are plain
  classes.
- **Defensive CLI.** Fire passes whatever was typed: `--k abc` arrives as a
  string, a bare `--k` as `True`, `search 42` as an int. Every argument is
  checked by hand; a bad argument, a missing or malformed file, a missing
  index or a model that cannot load prints one `error:` line and exits with
  status 1.
- **The model loads only when needed.** `search`, `search_dataset` and
  `evaluate` never load its weights; the answer commands load them once per
  run.

## Challenges faced

- **Question words.** idf alone does not remove "how" or "does": the corpus
  is mostly code, where those words are rare, so they scored higher than
  "attention". They are dropped from queries only. "vllm" needed nothing:
  every chunk's file path contains it, so its idf is 0.
- No understanding of words, plural and singular words are treated as different words (for example the question "What method does vLLM's LLM class provide for generating embedding vectors from prompts?" fails because of this). Use dense vectors (embeddings) from a semantic encoder instead of a lexical one?
- **Python boundaries.** Blank lines and comments say little about where
  code can be cut. `ast` gives exact statement boundaries, but edge cases
  remain: two statements on one line (`import os; import sys`), decorators
  and comments above a definition, files with only comments, huge literals
  with nothing to cut on.
- **Markdown code fences.** `# install` inside a fenced shell block looks
  like a heading. The splitter tracks whether it is inside a fence.
- **Shifted offsets.** By default Python's `open()` turns `\r\n` into `\n`,
  so every range after a Windows line ending was off. Reading with
  `newline=""` keeps the file's characters as they are.
- **Checking the chunks.** Offsets and boundaries are hard to check by
  reading JSON, which is why the chunk viewer exists: it shows every cut and
  checks that the chunks cover each file without gaps or overlaps.
- **Qwen3's thinking mode.** By default the model writes a `<think>` block
  before answering, which spends the token budget. The chat template is
  called with `enable_thinking=False`.
- **mypy and packages.** Python runs `src` without `__init__.py`, but
  `mypy .` needs it to resolve the `src.` imports.
- setting the BM25 values correctly

## Resources

- https://www.youtube.com/watch?v=ziiF1eFM3_4 - 
3 Vector-based Methods for Similarity Search (TF-IDF, BM25, SBERT)
- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), 2020: the paper that named RAG.
- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, Foundations and Trends in Information Retrieval, 2009.
- Manning, Raghavan and Schütze, [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/): chapter 6 (tf-idf) and chapter 11 (BM25).
- [Okapi BM25](https://en.wikipedia.org/wiki/Okapi_BM25) on Wikipedia.
- Python [`ast` module](https://docs.python.org/3/library/ast.html) documentation.
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B), and Hugging Face's guide to [chat templates](https://huggingface.co/docs/transformers/main/en/chat_templating).
- [Python Fire guide](https://github.com/google/python-fire/blob/master/docs/guide.md), [pydantic](https://docs.pydantic.dev/latest/) and [uv](https://docs.astral.sh/uv/) documentation.

### How AI was used

Claude (Claude Code) was used to:

- **Explain concepts**, such as BM25 and its parameters, IoU, how Python
  Fire passes arguments, and how `open()` translates newlines.
- **Draft plans** for how to organize the work and the code.
- **Build debug tools**, such as the chunk viewer (`tools/chunk_viewer.html`).
- **Debug and test** the pipeline: track down errors and try the CLI on edge
  cases.
- **Document**: write part of the docstrings, draft this README, and run the
  chunk-size comparison in Performance analysis.
- Helped me write the CLI - coz its rly boring
