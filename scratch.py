# flake8: noqa
# %%
from src.__main__ import Cli
from src.generator import Generator
llm = Generator()          # slow, run once
cli = Cli()

# %%
cli.answer("what is trust_remote_code? bearing")

# %%
# idk test some jupyter stuff if hotreload works
from IPython import get_ipython
"IPython.extensions.autoreload" in get_ipython().extension_manager.loaded
# %%
llm.tokenizer("coucou hibou")