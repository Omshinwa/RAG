```sh
uv run python -m src index --max_chunk_size 500
uv run python -m src search "how does paged attention work" --k 5
```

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