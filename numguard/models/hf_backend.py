"""Local Hugging Face `transformers` backend, for open-weight models.

Requires `pip install numguard[hf]` (torch + transformers), which are not installed
by default since they are large and not everyone needs local inference.
"""

from __future__ import annotations

from ..registry import register_model_backend
from .base import ModelBackend


@register_model_backend("hf")
class HFBackend(ModelBackend):
    def __init__(self, model_id: str, device: str = "cpu", **kwargs):
        super().__init__(model_id, **kwargs)
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "The 'hf' backend needs torch and transformers: pip install numguard[hf]"
            ) from exc

        self._torch = torch
        self._device = device
        self._tokenizer = AutoTokenizer.from_pretrained(model_id)
        self._model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
        self._model.eval()

    def generate(self, prompt: str, max_tokens: int = 64, temperature: float = 0.0) -> str:
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._device)
        do_sample = temperature > 0
        generate_kwargs = {"temperature": temperature} if do_sample else {}
        with self._torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=do_sample,
                pad_token_id=self._tokenizer.eos_token_id,
                **generate_kwargs,
            )
        generated = output_ids[0][inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()
