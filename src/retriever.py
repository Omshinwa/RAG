"""BM25 keyword retrieval over the chunks.

Every chunk and the query go through the same tokenize(), so a query word
matches a chunk word only if both turn into the same token.

BM25 score of a chunk for a query, summed over the query's tokens t:

    idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))

    tf       how many times t appears in the chunk
    idf(t)   high for rare tokens ("pagedattention"), ~0 for common ones
             ("the", "self")
    k1       saturation: the 10th "lora" in a chunk adds less than the 1st
    b        length normalization: a match in a short chunk counts more
"""

import heapq
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable

from src.chunker import Chunk

_WORD = re.compile(r"\w+")
# splits "PagedAttention" -> "Paged", "Attention"; "HTTPServer" -> "HTTP",
# "Server"
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

# Question phrasing, dropped from queries only. idf can't do it: the
# corpus is mostly code, where "how" or "does" are rare (idf ~4, more
# than "attention"). "vllm" needs no entry: it is in every chunk's file
# path (data/raw/vllm-0.10.1/...), so its idf is 0.
QUERY_IGNORE: frozenset[str] = frozenset("""
    a an the is are was be do does did what which who when where why how
    in of for to on at by with from and or as about can should must
    you i it its s
""".split())


def tokenize(text: str,
             ignore_words: frozenset[str] = frozenset()) -> list[str]:
    """Lowercase words; identifiers also give their snake/camel parts.

    A word in ignore_words is dropped, and so is any one-character
    token.
    """
    tokens: list[str] = []
    for word in _WORD.findall(text):
        if word.lower() in ignore_words:
            continue
        tokens.append(word.lower())
        parts = [p.lower() for piece in word.split("_")
                 for p in _CAMEL.findall(piece)]
        if len(parts) > 1:
            tokens += parts
    # remove tokens of len 1
    tokens = [t for t in tokens if len(t) > 1]
    return tokens


def chunk_token(chunk: Chunk) -> list[str]:
    """Tokenize a chunk with its file path and context, not only its text.

    The context is the class or function it was cut from (.py), or its
    heading breadcrumb (.md).
    """
    return tokenize(f"{chunk.file_path} {chunk.context} {chunk.text}")


class BM25:
    """BM25 ranking over tokenized docs, with an inverted index.

    self.postings: token -> [(doc_id, tf), ...] for the docs holding it.

    IDF(term)                 = self.idf[term]
    f(term, doc)              = self.postings[term][doc_id]
    1 - b + b * |D| / avgdl   = self.norms[doc_id]

    BM25(term, doc) = idf * tf * (k1 + 1) / (tf + k1 * norms[doc_id])
    """

    def __init__(self, docs: Iterable[list[str]],
                 k1: float = 1.5, b: float = 0.75) -> None:
        """Index tokenized docs; doc_id is the position in docs."""
        self.k1 = k1
        self.postings: dict[str, list[tuple[int, int]]] = {}
        # posting is {token : [(doc_id, occurences)]}
        # posting is an inverted index, it lists which docs contain what
        # words and how many times
        lengths: list[int] = []
        for doc_id, tokens in enumerate(docs):
            lengths.append(len(tokens))
            # Counter (from collections) counts how many times each item
            # appears in a list:
            # >>> Counter(["the", "cat", "sat", "the"])
            # Counter({'the': 2, 'cat': 1, 'sat': 1})
            for term, tf in Counter(tokens).items():
                if term not in self.postings:
                    self.postings[term] = []
                self.postings[term].append((doc_id, tf))

        n = len(lengths)
        avg_len = sum(lengths) / n if n else 0.0
        # length part of the denominator, depends only on the doc: computed
        # once per doc here instead of once per (query word, doc) in search
        self.norms = [1 - b + b * length / avg_len if avg_len else 1.0
                      for length in lengths]
        # +1 inside the log keeps idf > 0 even for a token in every doc
        self.idf = {term: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
                    for term, p in self.postings.items()}

    def search(self, query: list[str], k: int) -> list[tuple[int, float]]:
        """Return the k best (doc_id, score), best first.

        Docs sharing no token with the query are never returned, so
        fewer than k results is possible.
        """
        scores: dict[int, float] = defaultdict(float)
        for term in set(query):
            if term not in self.idf:  # token in no doc
                continue
            idf = self.idf[term]
            for doc_id, tf in self.postings[term]:
                scores[doc_id] += (idf * tf * (self.k1 + 1)
                                   / (tf + self.k1 * self.norms[doc_id]))
        return heapq.nlargest(k, scores.items(), key=lambda item: item[1])
        # keeps a heap of only k items while it scans,
        # sorted(...)[:k] builds a full n-length list only to throw most of it
        # away.


class ChunkIndex:
    """BM25 over the chunks, queried in natural language.

    Built once, searched for as many questions as needed.
    """

    def __init__(self, chunks: list[Chunk]) -> None:
        """Index chunks with chunk_token()."""
        self.chunks = chunks
        self.bm25 = BM25(chunk_token(chunk) for chunk in chunks)

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """Return the k chunks that best match query, with their score.

        Best first. Fewer than k when few chunks share a word with it.
        """
        # "how does it work" is all stopwords: search it as typed then.
        terms = tokenize(query, QUERY_IGNORE) or tokenize(query)
        return [(self.chunks[doc_id], score)
                for doc_id, score in self.bm25.search(terms, k)]


if __name__ == "__main__":
    print(tokenize("vLLM's"))
    print(tokenize("What's the default value of \
                   trust_remote_code in vLLM's LLM class?"))
