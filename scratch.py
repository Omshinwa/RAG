# %%
%load_ext autoreload
%autoreload 2
from src.generator import Generator
llm = Generator()          # slow, run once

# %%
print(llm.generate("Be brief.", "What is BM25?"))   # fast, rerun freely