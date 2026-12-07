"""Answer generation: download Qwen3-0.6B and answer from chunks."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.chunker import Chunk


MODEL_NAME = "Qwen/Qwen3-0.6B"

CORPUS_PREFIX = "data/raw/vllm-0.10.1/"
SYSTEM = ("You answer questions about the vLLM codebase. Use only the "
          "sources given. If they do not contain the answer, say so. "
          "Answer in a few sentences.")


class Generator():
    """Qwen3 chat model that answers a question from retrieved chunks.

    Loading takes a few seconds and the weights stay in memory: build
    one Generator and reuse it for every question.
    """

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        """Load the tokenizer and the model on the best device available.

        The weights are downloaded from Hugging Face on first use, then
        read from its local cache.

        Args:
            model_name: Hugging Face model id.

        Raises:
            OSError: If the model can't be downloaded or read.
        """
        # Auto-select device with priority: mps > cuda > cpu
        # mps is for Mac, using GPU when available
        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

        dtype = torch.float32 if self.device == "cpu" else torch.float16

        # --- load tokenizer & model ------------------------------------------
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype)
        # .to() is wrapped with functools.wraps, which type checkers
        # misread as unbound
        self.model.to(self.device)  # type: ignore[arg-type]
        self.model.eval()

    def generate(self, system: str, user: str,
                 max_new_tokens: int = 300) -> str:
        """Reply to one chat turn, without Qwen's <think> block."""
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        # tokenize=False: return the string itself, not numbers yet.
        # add_generation_prompt=True: add <|im_start|>assistant at the end, so
        # the model knows it's its turn to speak.
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        # return_tensors="pt" returns PyTorch tensors instead of Python lists.
        # .to(self.device) moves them to the GPU (mps on a Mac), because they
        # must be on the same device as the model.
        with torch.no_grad():
            # using the model's generate, it caches the prompt with KV cache
            # do_sample=False turns on greedy decoding
            out = self.model.generate(  # pyright: ignore
                **inputs, max_new_tokens=max_new_tokens, do_sample=False)

        # slice out the prompt tokens
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        # decode returns a list only for a batch of sequences, this is one
        assert isinstance(text, str)
        return text.strip()

    def answer(self, question: str, chunks: list[Chunk],
               budget: int = 3000) -> str:
        """Answer question from the given chunks only.

        The chunks go into the prompt best-ranked first, each wrapped in
        a <source> tag, until the next one would pass the token budget;
        the first one always goes in. The system prompt (SYSTEM)
        tells the model to use only the sources and to say so when they
        don't hold the answer.

        The budget is kept low on purpose: too much context confuses a
        0.6B model.

        Args:
            question: The user's question.
            chunks: The retrieved chunks, best first.
            budget: Most tokens of sources put in the prompt.

        Returns:
            The model's answer.
        """
        sources: list[str] = []
        used = 0
        for rank, chunk in enumerate(chunks, 1):
            block = Generator._format_chunk(rank, chunk)
            size = len(self.tokenizer(block)["input_ids"])
            if sources and used + size > budget:
                break
            sources.append(block)
            used += size
        user = "\n\n".join(sources) + f"\n\nQuestion: {question}"
        return self.generate(SYSTEM, user)

    @staticmethod
    def _format_chunk(rank: int, chunk: Chunk) -> str:
        """Wrap a chunk in a <source> tag for the prompt.

        For example:
        <source id="1" file="docs/lora.md" context="LoRA > Adapters">
        ...chunk text...
        </source>
        """
        attrs = f'id="{rank}" file="{
            chunk.file_path.removeprefix(CORPUS_PREFIX)}"'
        if chunk.context:
            attrs += f' context="{chunk.context}"'
        return f"<source {attrs}>\n{chunk.text}\n</source>"


if __name__ == "__main__":
    llm = Generator()
    print(llm.generate("", "What the most common first name?"))
    print(llm.generate("", "What the most common first name?"))
    print(llm.generate("Be brief.", "What the most common first name?"))

    # print(Generator().generate('Be brief.', 'What is BM25?'))
