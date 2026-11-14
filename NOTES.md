# IoU - Intersection over Union.
IoU = |A ∩ B| / |A ∪ B|

**Example**: the reference covers lines 100–200 and your chunk covers lines 150–300.

Intersection is lines 150–200, so 50 lines.
Union is lines 100–300, so 200 lines.
IoU = 50 / 200 = **0.25**

# python vs markdown

They need different strategy. Markdown boundaries are on titles and blank lines. In python # are comments and blank lines are only aesthetic, the real boundaries are `def/class`. use `ast.parse` for those.

# Fire library

Turns a Python class into a CLI: each method is a command, each parameter a `--flag`.

```python
class Cli:
    def index(self, max_chunk_size: int = 2000): ...
    def search(self, query: str, k: int = 10): ...

fire.Fire(Cli)
```

```sh
uv run python -m src index --max_chunk_size 500
uv run python -m src search "how does paged attention work" --k 5
```

Fire passes whatever was typed: `--max_chunk_size abc` arrives as a `str`, a bare `--max_chunk_size` as `True`, so arguments must be type-checked by hand.

# details

with open(source.path, encoding="utf-8", **newline=""**) as f:

`open()` on Python, if the `newline` arg is `None` (default), it will do universal newline translation. The Unix convention, `\n`, the Windows convention, `\r\n`, and the old Macintosh convention, `\r`, they will all get converted to `\n`