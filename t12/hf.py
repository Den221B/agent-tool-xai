from importlib.metadata import version
from pathlib import Path

from .runner import CALL_PATTERN, WORDS, WRITES, Turn, check_call, schemas


def normalize_tool_template(template: str) -> str:
    example = r'{{\"name\": <function-name>, \"arguments\": <args-json-object>}}'
    return template.replace(example, example[1:-1])


class Qwen:
    def __init__(self, path: Path, read_lens: bool = True, *, cpu_offload: bool = False,
                 native_tool_template: bool = False, max_context_tokens: int = 4096):
        import torch
        import transformers

        if not (path / "config.json").is_file() or not list(path.glob("*.safetensors")):
            raise FileNotFoundError(f"Local Qwen checkpoint is missing: {path}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --backend scripted for a CPU check.")
        self.torch = torch
        self.max_context_tokens = max_context_tokens
        self.input_device = torch.device("cuda:0")
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
        native_template = self.tokenizer.chat_template
        if not native_tool_template:
            self.tokenizer.chat_template = normalize_tool_template(native_template)
        placement = {"device_map": "auto", "max_memory": {0: "5400MiB", "cpu": "12GiB"}} if cpu_offload else {}
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", **placement,
        )
        if not cpu_offload:
            self.model.to(self.input_device)
        elif "disk" in self.model.hf_device_map.values():
            raise RuntimeError("Not enough CPU and CUDA memory for this checkpoint.")
        self.model.eval()
        self.close_id = self.tokenizer.convert_tokens_to_ids("</tool_call>")
        self.open_id = self.tokenizer.convert_tokens_to_ids("<tool_call>")
        native_eos = self.model.generation_config.eos_token_id
        self.native_eos = set(native_eos if isinstance(native_eos, list) else [native_eos])
        self.generation = transformers.GenerationConfig(
            do_sample=False, max_new_tokens=128, repetition_penalty=1.05,
            temperature=1.0, top_p=1.0, top_k=50,
            eos_token_id=sorted(self.native_eos | {self.close_id}),
            pad_token_id=self.tokenizer.pad_token_id,
        )
        self.read_lens = read_lens
        depth = len(self.model.model.layers)
        self.lens_first = (depth + 1) // 2
        self.lens_last = depth * 11 // 12
        variants = (
            self.tokenizer.encode(prefix + form, add_special_tokens=False)
            for word in sorted(WORDS)
            for form in (word, word.capitalize(), word.upper())
            for prefix in ("", " ")
        )
        self.watch = sorted({ids[0] for ids in variants if len(ids) == 1})
        if not self.watch:
            raise ValueError("The fixed token dictionary is empty.")
        metadata = path / ".cache/huggingface/download/config.json.metadata"
        revision = metadata.read_text(encoding="utf-8").splitlines() if metadata.is_file() else []
        self.info = {
            "checkpoint_path": str(path),
            "checkpoint_revision": revision[0] if revision else None,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(),
            "dtype": "float16",
            "placement": "cuda_with_cpu_offload" if cpu_offload else "cuda",
            "tool_template_normalized": native_template != self.tokenizer.chat_template,
            "attention": "sdpa",
            "max_context_tokens": max_context_tokens,
            "watch_ids": self.watch,
            "layers": [self.lens_first, self.lens_last] if read_lens else None,
        }
        if cpu_offload:
            self.info["accelerate"] = version("accelerate")
            self.info["device_map"] = self.model.hf_device_map

    def set_sampling(self, seed: int | None) -> None:
        self.generation.do_sample = seed is not None
        self.generation.temperature = 0.7 if seed is not None else 1.0
        self.generation.top_p = 0.8 if seed is not None else 1.0
        self.generation.top_k = 20 if seed is not None else 50
        if seed is not None:
            self.torch.manual_seed(seed)

    def _lens(self, prefix):
        captured = []
        handles = []

        def capture(_layer, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured.append(hidden[0, -1].to(self.input_device).clone())

        try:
            for layer in self.model.model.layers[self.lens_first - 1:self.lens_last]:
                handles.append(layer.register_forward_hook(capture))
            self.model.model(input_ids=prefix, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        if not handles or len(captured) != len(handles):
            raise RuntimeError("Unexpected number of recorded Qwen layers.")
        projected = self.model.lm_head(self.model.model.norm(self.torch.stack(captured))).float()
        probs = (projected[:, self.watch] - projected.logsumexp(dim=-1, keepdim=True)).exp()
        mass = probs.mean(dim=0)
        values, indices = mass.topk(min(3, len(self.watch)))
        top = [
            {"id": self.watch[index], "token": self.tokenizer.decode([self.watch[index]]), "mass": value}
            for index, value in zip(indices.tolist(), values.tolist(), strict=True)
        ]
        return mass.sum().item(), top

    def generate(self, _case, messages, available, *, tool_schemas=None):
        inputs = self.tokenizer.apply_chat_template(
            messages, tools=schemas(available) if tool_schemas is None else tool_schemas,
            tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(self.input_device)
        length = inputs["input_ids"].shape[1]
        limit = min(128, self.max_context_tokens - length)
        if limit <= 0:
            return Turn("", stop_reason="context_limit")
        with self.torch.inference_mode():
            self.generation.max_new_tokens = limit
            generated = self.model.generate(
                **inputs, generation_config=self.generation,
            )
            tail = generated[0, length:].tolist()
            suffix = [token for token in tail if token not in self.native_eos]
            message = self.tokenizer.decode(suffix, skip_special_tokens=False)
            match = CALL_PATTERN.fullmatch(message)
            if self.read_lens and match and self.open_id in tail:
                try:
                    call = check_call(match[2], available)
                except ValueError:
                    return Turn(message)
                if call.name not in WRITES:
                    return Turn(message)
                position = length + tail.index(self.open_id)
                score, top = self._lens(generated[:, :position])
                return Turn(message, score, top)
        return Turn(message)
