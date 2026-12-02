"""
Answer
Downloading and calling Qwen, used to reply to queries
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen3-0.6B"


class Generator():

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        """
        load the model, LLM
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
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            # using the model's generate, it caches the prompt with KV cache
            # do_sample=False turns on greedy decoding
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                      do_sample=False)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(
            new_tokens, skip_special_tokens=True).strip()
