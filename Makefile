# Arguments for run and debug, e.g.
#   make run ARGS='search "how does paged attention work" --k 5'
# Without ARGS, the CLI lists its commands.
ARGS ?=

MYPY_FLAGS = --warn-return-any --warn-unused-ignores --ignore-missing-imports \
	--disallow-untyped-defs --check-untyped-defs

.PHONY: install run debug clean lint

install:
	uv sync

run:
	PAGER=cat uv run python -m src $(ARGS)

debug:
	PAGER=cat uv run python -m pdb -m src $(ARGS)

clean:
	find . -path ./.venv -prune -o -type d -name __pycache__ \
		-exec rm -rf {} +
	rm -rf .mypy_cache

lint:
	uv run flake8 .
	uv run mypy . $(MYPY_FLAGS)
