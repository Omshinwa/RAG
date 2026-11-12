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

```
uv run python -m src index --max_chunk_size 500
uv run python -m src search "how does paged attention work" --k 5
```

Fire passes whatever was typed: `--max_chunk_size abc` arrives as a `str`, a bare `--max_chunk_size` as `True`, so arguments must be type-checked by hand.