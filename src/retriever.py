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
# than "attention"). "vllm" is in most questions ("in vLLM") and says
# nothing: the whole corpus is vLLM.
QUERY_IGNORE: frozenset[str] = frozenset("""
    a an the is are was be do does did what which who when where why how
    in of for to on at by with from and or as about can should must
    you i it its s
""".split())


def tokenize(text: str,
             stopwords: frozenset[str] = frozenset()) -> list[str]:
    """Lowercase words; identifiers also give their snake/camel parts.

    A word in stopwords is dropped with its parts: "vLLM" gives neither
    "vllm" nor "v", "llm".
    """
    tokens: list[str] = []
    for word in _WORD.findall(text):
        if word.lower() in stopwords:
            continue
        tokens.append(word.lower())
        parts = [p.lower() for piece in word.split("_")
                 for p in _CAMEL.findall(piece)]
        if len(parts) > 1:
            tokens += parts
    # remove tokens of len 1
    tokens = [t for t in tokens if len(t) > 1]
    return tokens


def chunk_tokens(chunk: Chunk) -> list[str]:
    """
    We add context to each chunk:
    the file path
    and context (eg if was cut from a class, we give the class name)
    """
    return tokenize(f"{chunk.file_path} {chunk.context} {chunk.text}")


class BM25:
    """Inverted index: token -> [(doc_id, tf), ...] for the docs holding it.

    A search only visits the docs that share a token with the query,
    never the whole corpus.
    """

    def __init__(self, docs: Iterable[list[str]],
                 k1: float = 1.5, b: float = 0.75) -> None:
        """Index tokenized docs; doc_id is the position in docs."""
        self.k1 = k1
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths: list[int] = []
        for doc_id, tokens in enumerate(docs):
            lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self.postings[term].append((doc_id, tf))

        n = len(lengths)
        avg_len = sum(lengths) / n if n else 0.0
        # per-doc part of the denominator, computed once
        self.norms = [k1 * (1 - b + b * length / avg_len) if avg_len else k1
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
            idf = self.idf.get(term)
            if idf is None:  # token in no doc
                continue
            for doc_id, tf in self.postings[term]:
                scores[doc_id] += (idf * tf * (self.k1 + 1)
                                   / (tf + self.norms[doc_id]))
        return heapq.nlargest(k, scores.items(), key=lambda item: item[1])


class ChunkIndex:
    """BM25 over the chunks, queried in natural language.

    Built once, searched for as many questions as needed.
    """

    def __init__(self, chunks: list[Chunk]) -> None:
        """Index chunks under chunk_tokens()."""
        self.chunks = chunks
        self.bm25 = BM25(chunk_tokens(chunk) for chunk in chunks)

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """Return the k chunks that best match query, with their score,
        best first. Fewer than k when few chunks share a word with it."""
        # "how does it work" is all stopwords: search it as typed then.
        terms = tokenize(query, QUERY_IGNORE) or tokenize(query)
        return [(self.chunks[doc_id], score)
                for doc_id, score in self.bm25.search(terms, k)]


if __name__ == "__main__":
    print(tokenize("vLLM's"))
    # print(tokenize("What's the default value of trust_remote_code in vLLM's LLM class?"))
