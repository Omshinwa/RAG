# flake8: noqa
# %%
from IPython import get_ipython
from src.__main__ import Cli
from src.generator import Generator

llm = Generator()
cli = Cli()
cli._llm = llm

# %%
cli.answer("what is life?")

# %%
# idk test some jupyter stuff if hotreload works
"IPython.extensions.autoreload" in get_ipython().extension_manager.loaded
# %%
llm.tokenizer("coucou hibou")
