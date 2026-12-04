import ast
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import nbformat
import pytest
import torch
from PIL import Image

from src import benchmark, data_loader, model_loader, worker_env
from src.artifacts import fingerprint

REPO = Path(__file__).resolve().parents[1]
L4_EXTENDED_CONFIG = REPO / "configs/l4_extended.yaml"
L4_EXTENDED_NOTEBOOK = REPO / "notebooks/04_zeroshot_L4_extended.ipynb"

EXACT_HISTORICAL_INSTRUCTION = (
    "Answer the question about the image in one or two sentences, in English. Give only the answer."
)

PINNED_PHI4MM_PACKAGES = {
    "torch": "2.6.0+cu124",
    "torchvision": "0.21.0+cu124",
    "transformers": "4.48.2",
    "accelerate": "1.3.0",
    "peft": "0.13.2",
    "backoff": "2.2.1",
    "scipy": "1.15.1",
    "einops": "0.8.0",
    "soundfile": "0.13.1",
    "huggingface-hub": "0.28.1",
    "tokenizers": "0.21.1",
    "Pillow": "11.1.0",
}


def _dummy_image():
    return Image.new("RGB", (64, 48), color=(120, 80, 40))


def _synthetic_rows(prefix: str, count: int = 1000):
    return [
        {"id": f"{prefix}_{idx:04d}", "image": f"images/{prefix}_{idx:04d}.jpg",
         "question": f"What cultural item is shown in {prefix} sample {idx}?"}
        for idx in range(count)
    ]


def test_l4_extended_notebook_schema_and_source_guards():
    notebook = nbformat.read(L4_EXTENDED_NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    code = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    assert len(code) == 3
    for source in code:
        ast.parse(source)
    assert 'GPU = "L4"' in code[0]
    assert 'CONFIG_NAME = "l4_extended.yaml"' in code[0]
    assert 'STAGE = "smoke"' in code[0]
    assert "MODELS = None" in code[0]
    assert 'REPO_BRANCH = "EDA"' in code[0]
    assert 'REPO_BRANCH = "main"' not in code[0]
    for removed in ("SOURCE_MODE", "REPO_REF", "EXPECTED_COMMIT", "SOURCE_ARCHIVE"):
        assert removed not in code[0]
    assert '"--depth", "1", "--branch", REPO_BRANCH' in code[1]
    assert "files.upload" not in code[1]
    assert "ZipFile" not in code[1]
    assert "setup_worker_env(" in code[1]
    assert "run_benchmark(" in code[-1]
    assert "download=files.download" in code[-1]
    assert "worker_pythons=WORKER_PYTHONS" in code[-1]
    assert "require_smoke_for_devtest" not in code[-1]


def test_l4_extended_profile_order_revisions_and_explicit_fallback():
    gpu = {"gpu": "NVIDIA L4", "gpu_gib": 22.49, "driver": "test"}
    defaults = list(benchmark.profile(L4_EXTENDED_CONFIG, gpu, None, {}))
    assert [spec["id"] for spec in defaults] == [
        "google/gemma-4-E4B-it",
        "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "microsoft/Phi-4-multimodal-instruct",
    ]
    assert defaults[0]["revision"] == "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
    assert (defaults[0]["family"], defaults[0]["precision"], defaults[0]["dtype"]) == ("gemma", "bf16", "bf16")
    assert "worker_env" not in defaults[0]

    assert defaults[1]["revision"] == "fb3313d27dd71163eb24636a1845883489b542f2"
    assert (defaults[1]["family"], defaults[1]["precision"], defaults[1]["dtype"]) == ("ministral", "nf4", "bf16")
    assert "worker_env" not in defaults[1]

    assert defaults[2]["revision"] == "93f923e1a7727d1c4f446756212d9d3e8fcc5d81"
    assert (defaults[2]["family"], defaults[2]["precision"], defaults[2]["dtype"]) == ("phi4mm", "bf16", "bf16")
    assert defaults[2]["worker_env"] == "phi4mm"

    fallback_id = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
    assert fallback_id not in {spec["id"] for spec in defaults}
    fallback = list(benchmark.profile(L4_EXTENDED_CONFIG, gpu, [fallback_id], {}))
    assert len(fallback) == 1
    assert fallback[0]["id"] == fallback_id
    assert fallback[0]["revision"] == "ef287ce8b4b5f858eaf679e9d6402265beb8624f"
    assert (fallback[0]["family"], fallback[0]["precision"], fallback[0]["dtype"]) == ("ministral", "bf16", "bf16")
    assert "explicit_only" not in fallback[0]
    assert fingerprint(fallback[0]) != fingerprint(defaults[1])

    for spec in defaults + fallback:
        assert benchmark.compatibility(spec, gpu) is None


def test_historical_prompt_exact_literal_and_user_text_for_all_families():
    assert data_loader.PROMPT == EXACT_HISTORICAL_INSTRUCTION
    question = "What dish is served on the tray?"
    expected_user_text = f"{question}\n{EXACT_HISTORICAL_INSTRUCTION}"
    assert model_loader.format_user_text(question, data_loader.PROMPT) == expected_user_text
    image = _dummy_image()

    # 1. Gemma nonthinking branch: exact combined user text, no system role, enable_thinking=False.
    gemma_calls = {}

    class FakeGemmaProcessor:
        def apply_chat_template(self, messages, **kwargs):
            gemma_calls["messages"] = messages
            gemma_calls["kwargs"] = kwargs
            return {
                "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
                "pixel_values": torch.ones((1, 3, 14, 14), dtype=torch.float32),
            }

    gemma_inputs = model_loader.build_inputs(
        FakeGemmaProcessor(), "gemma", image, question, data_loader.PROMPT
    )
    assert len(gemma_calls["messages"]) == 1
    assert gemma_calls["messages"][0] == {
        "role": "user",
        "content": [{"type": "image", "image": image}, {"type": "text", "text": expected_user_text}],
    }
    assert gemma_calls["kwargs"]["enable_thinking"] is False
    assert gemma_calls["kwargs"]["add_generation_prompt"] is True
    assert gemma_calls["kwargs"]["tokenize"] is True
    assert gemma_inputs["input_ids"].dtype == torch.long

    # 2. Ministral PixtralProcessor branch: empty string system suppresses default system prompt.
    ministral_calls = {}

    class FakeMinistralProcessor:
        image_token = "[IMG]"

        def apply_chat_template(self, messages, **kwargs):
            ministral_calls["messages"] = messages
            ministral_calls["template_kwargs"] = kwargs
            if messages and messages[0]["role"] == "system":
                system_text = messages[0]["content"]
                user_msg = messages[1]
            else:
                system_text = "My name is Ministral, a helpful assistant."
                user_msg = messages[0]
            parts = []
            for item in user_msg["content"]:
                if item["type"] == "image":
                    parts.append(self.image_token)
                elif item["type"] == "text":
                    parts.append(item["text"])
            return f"<s>[SYSTEM_PROMPT]{system_text}[/SYSTEM_PROMPT][INST]{''.join(parts)}[/INST]"

        def __call__(self, *, text, images, return_tensors):
            ministral_calls["text"] = text
            ministral_calls["images"] = images
            ministral_calls["return_tensors"] = return_tensors
            return {
                "input_ids": torch.tensor([[1, 10, 20]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
                "pixel_values": torch.ones((1, 3, 16, 16), dtype=torch.float32),
                "image_sizes": torch.tensor([[48, 64]], dtype=torch.long),
            }

    ministral_inputs = model_loader.build_inputs(
        FakeMinistralProcessor(), "ministral", image, question, data_loader.PROMPT
    )
    assert ministral_calls["messages"][0] == {"role": "system", "content": ""}
    assert ministral_calls["messages"][1] == {
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": expected_user_text}],
    }
    assert ministral_calls["text"] == [
        f"<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][INST][IMG]{expected_user_text}[/INST]"
    ]
    assert ministral_calls["images"] == [image]
    assert ministral_calls["return_tensors"] == "pt"
    assert ministral_inputs["input_ids"].dtype == torch.long

    class LeakyMinistralProcessor(FakeMinistralProcessor):
        def apply_chat_template(self, messages, **kwargs):
            return f"<s>[SYSTEM_PROMPT]Default system[/SYSTEM_PROMPT][INST][IMG]{expected_user_text}[/INST]"

    with pytest.raises(RuntimeError, match="non-empty system prompt"):
        model_loader.build_inputs(
            LeakyMinistralProcessor(), "ministral", image, question, data_loader.PROMPT
        )

    class MissingImageTokenMinistralProcessor(FakeMinistralProcessor):
        def apply_chat_template(self, messages, **kwargs):
            return f"<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][INST]{expected_user_text}[/INST]"

    with pytest.raises(RuntimeError, match="omitted image token"):
        model_loader.build_inputs(
            MissingImageTokenMinistralProcessor(), "ministral", image, question, data_loader.PROMPT
        )

    # 3. Phi-4-multimodal branch: exact user text, <|image_1|>, input_image_embeds, vision input_mode=1.
    phi_calls = {}

    class FakePhiProcessor:
        def __call__(self, *, text, images, return_tensors):
            phi_calls["text"] = text
            phi_calls["images"] = images
            phi_calls["return_tensors"] = return_tensors
            return {
                "input_ids": torch.tensor([[200021, 10, 20, 200020]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1, 1]], dtype=torch.long),
                "input_image_embeds": torch.ones((1, 2, 3, 14, 14), dtype=torch.float32),
                "image_sizes": torch.tensor([[48, 64]], dtype=torch.long),
                "image_attention_mask": torch.ones((1, 2, 4, 4), dtype=torch.bool),
                "input_mode": torch.tensor([1], dtype=torch.long),
            }

    phi_inputs = model_loader.build_inputs(
        FakePhiProcessor(), "phi4mm", image, question, data_loader.PROMPT
    )
    assert phi_calls["text"] == f"<|user|><|image_1|>{expected_user_text}<|end|><|assistant|>"
    assert phi_calls["images"] == [image]
    assert phi_calls["return_tensors"] == "pt"
    assert phi_inputs["input_ids"].dtype == torch.long
    assert phi_inputs["input_mode"].tolist() == [1]

    class WrongModePhiProcessor:
        def __call__(self, *, text, images, return_tensors):
            return {
                "input_ids": torch.tensor([[1, 2]], dtype=torch.long),
                "input_image_embeds": torch.ones((1, 1, 3, 14, 14), dtype=torch.float32),
                "input_mode": torch.tensor([2], dtype=torch.long),
            }

    with pytest.raises(RuntimeError, match="vision input_mode=1"):
        model_loader.build_inputs(
            WrongModePhiProcessor(), "phi4mm", image, question, data_loader.PROMPT
        )

    class MissingImageEmbedsPhiProcessor:
        def __call__(self, *, text, images, return_tensors):
            return {
                "input_ids": torch.tensor([[1, 2]], dtype=torch.long),
                "input_mode": torch.tensor([1], dtype=torch.long),
            }

    with pytest.raises(RuntimeError, match="input_image_embeds"):
        model_loader.build_inputs(
            MissingImageEmbedsPhiProcessor(), "phi4mm", image, question, data_loader.PROMPT
        )

    # 4. Historical Omni additionally preserves native OMNI_SYSTEM plus exact combined user text.
    omni_calls = {}

    class FakeOmniProcessor:
        def apply_chat_template(self, messages, **kwargs):
            omni_calls["messages"] = messages
            return f"omni:{expected_user_text}"

        def __call__(self, *, text, images, return_tensors, padding):
            return {
                "input_ids": torch.tensor([[1, 2]], dtype=torch.long),
                "pixel_values": torch.ones((1, 3, 14, 14), dtype=torch.float32),
            }

    model_loader.build_inputs(FakeOmniProcessor(), "omni", image, question, data_loader.PROMPT)
    assert omni_calls["messages"][0] == {
        "role": "system",
        "content": [{"type": "text", "text": model_loader.OMNI_SYSTEM}],
    }
    assert omni_calls["messages"][1]["content"][1]["text"] == expected_user_text


def test_generate_preserves_integer_tensors_and_suffix_greedy_decode():
    image = _dummy_image()
    question = "What is the landmark?"

    class FakeModel:
        device = torch.device("cpu")

        def __init__(self):
            self.generation_config = SimpleNamespace(
                do_sample=True, num_beams=4, repetition_penalty=1.2,
                temperature=0.7, top_p=0.9, top_k=50, min_p=0.05,
                max_new_tokens=16, return_dict_in_generate=True, eos_token_id=[200020],
            )
            self.seen_inputs = None
            self.seen_config = None

        def generate(self, **kwargs):
            self.seen_config = kwargs.pop("generation_config")
            self.seen_inputs = kwargs
            suffix = torch.tensor([[77, 88]], dtype=torch.long)
            return torch.cat([kwargs["input_ids"], suffix], dim=1)

    class FakePhiProcessor:
        def __init__(self):
            self.decoded = None

        def __call__(self, *, text, images, return_tensors):
            return {
                "input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
                "input_image_embeds": torch.ones((1, 1, 3, 14, 14), dtype=torch.float32),
                "image_sizes": torch.tensor([[48, 64]], dtype=torch.long),
                "image_attention_mask": torch.ones((1, 1, 2, 2), dtype=torch.bool),
                "input_mode": torch.tensor([1], dtype=torch.long),
            }

        def batch_decode(self, tokens, **kwargs):
            self.decoded = (tokens.tolist(), kwargs)
            return ["  Al-Khazneh in Petra.  "]

    phi_model = FakeModel()
    phi_processor = FakePhiProcessor()
    answer = model_loader.generate(
        phi_model, phi_processor, {"family": "phi4mm", "dtype": "bf16"},
        image, question, data_loader.PROMPT, 64,
    )
    assert answer == "Al-Khazneh in Petra."
    assert phi_model.seen_inputs["input_image_embeds"].dtype == torch.bfloat16
    assert phi_model.seen_inputs["input_ids"].dtype == torch.long
    assert phi_model.seen_inputs["attention_mask"].dtype == torch.long
    assert phi_model.seen_inputs["image_sizes"].dtype == torch.long
    assert phi_model.seen_inputs["image_attention_mask"].dtype == torch.bool
    assert phi_model.seen_inputs["input_mode"].dtype == torch.long
    assert phi_model.seen_config.do_sample is False
    assert phi_model.seen_config.num_beams == 1
    assert phi_model.seen_config.repetition_penalty == 1.0
    assert (
        phi_model.seen_config.temperature, phi_model.seen_config.top_p,
        phi_model.seen_config.top_k, phi_model.seen_config.min_p,
    ) == (None, None, None, None)
    assert phi_model.seen_config.max_new_tokens == 64
    assert phi_model.seen_config.return_dict_in_generate is False
    assert phi_processor.decoded == (
        [[77, 88]],
        {"skip_special_tokens": True, "clean_up_tokenization_spaces": False},
    )

    class FakeMinistralProcessor:
        image_token = "[IMG]"

        def __init__(self):
            self.decoded = None

        def apply_chat_template(self, messages, **kwargs):
            return f"<s>[SYSTEM_PROMPT]{messages[0]['content']}[/SYSTEM_PROMPT][INST][IMG]{messages[1]['content'][1]['text']}[/INST]"

        def __call__(self, *, text, images, return_tensors):
            return {
                "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1, 1]], dtype=torch.long),
                "pixel_values": torch.ones((1, 3, 16, 16), dtype=torch.float32),
                "image_sizes": torch.tensor([[48, 64]], dtype=torch.long),
            }

        def batch_decode(self, tokens, **kwargs):
            self.decoded = (tokens.tolist(), kwargs)
            return ["Petra."]

    ministral_model = FakeModel()
    ministral_processor = FakeMinistralProcessor()
    m_answer = model_loader.generate(
        ministral_model, ministral_processor, {"family": "ministral", "dtype": "bf16"},
        image, question, data_loader.PROMPT, 64,
    )
    assert m_answer == "Petra."
    assert ministral_model.seen_inputs["pixel_values"].dtype == torch.bfloat16
    assert ministral_model.seen_inputs["input_ids"].dtype == torch.long
    assert ministral_model.seen_inputs["image_sizes"].dtype == torch.long
    assert ministral_processor.decoded == (
        [[77, 88]],
        {"skip_special_tokens": True, "clean_up_tokenization_spaces": False},
    )


def test_model_loader_lazy_imports_and_phi4mm_loader_contract(monkeypatch):
    tree = ast.parse((REPO / "src/model_loader.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(alias.name != "transformers" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "transformers"

    recorded = {}

    class FakeParam:
        def __init__(self, device="cuda:0", dtype=torch.bfloat16):
            self.device = device
            self.dtype = dtype

        def numel(self):
            return 16

    class FakePhiModel:
        def __init__(self, config, with_vision_lora=True):
            self.config = config
            self.generation_config = SimpleNamespace(eos_token_id=[200020, 199999])
            self.active_adapter = None
            self.eval_called = False
            self._params = [("model.layers.0.weight", FakeParam())]
            if with_vision_lora:
                self._params.extend([
                    ("model.layers.0.self_attn.qkv_proj.lora_A.vision.weight", FakeParam()),
                    ("model.layers.0.self_attn.qkv_proj.lora_B.vision.weight", FakeParam()),
                ])

        def parameters(self):
            return [param for _, param in self._params]

        def named_parameters(self):
            return list(self._params)

        def modules(self):
            return [self]

        def set_lora_adapter(self, name):
            self.active_adapter = name

        def eval(self):
            self.eval_called = True

    with_vision = {"flag": True}

    class FakeAutoConfig:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            recorded["config_kwargs"] = kwargs
            return SimpleNamespace(_attn_implementation="flash_attention_2")

    class FakeAutoProcessor:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            recorded["processor_kwargs"] = kwargs
            return SimpleNamespace()

    class FakeAutoModelForCausalLM:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            recorded["model_kwargs"] = kwargs
            return FakePhiModel(kwargs["config"], with_vision_lora=with_vision["flag"]), {
                "missing_keys": [], "mismatched_keys": [],
            }

    class FakeGenerationConfig:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            return SimpleNamespace(eos_token_id=[200020])

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoConfig = FakeAutoConfig
    fake_transformers.AutoProcessor = FakeAutoProcessor
    fake_transformers.AutoModelForCausalLM = FakeAutoModelForCausalLM
    fake_transformers.GenerationConfig = FakeGenerationConfig

    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=False: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    spec = {
        "id": "microsoft/Phi-4-multimodal-instruct",
        "revision": "93f923e1a7727d1c4f446756212d9d3e8fcc5d81",
        "family": "phi4mm",
        "precision": "bf16",
        "dtype": "bf16",
    }
    model, _, info = model_loader.load_model(spec)
    assert recorded["processor_kwargs"] == {
        "revision": spec["revision"], "trust_remote_code": True,
    }
    assert recorded["model_kwargs"]["trust_remote_code"] is True
    assert recorded["model_kwargs"]["torch_dtype"] == torch.bfloat16
    assert "dtype" not in recorded["model_kwargs"]
    assert recorded["model_kwargs"]["attn_implementation"] == "eager"
    assert recorded["model_kwargs"]["config"]._attn_implementation == "eager"
    assert "quantization_config" not in recorded["model_kwargs"]
    assert model.active_adapter == "vision"
    assert model.eval_called is True
    assert info["attention_backend"] == "eager"
    assert info["vision_lora_tensors"] == 2

    with_vision["flag"] = False
    with pytest.raises(RuntimeError, match="vision LoRA adapter"):
        model_loader.load_model(spec)


def test_ministral_loader_passes_fix_mistral_regex_only_to_processor(monkeypatch):
    recorded = {}

    class FakeParam:
        device = "cuda:0"
        dtype = torch.bfloat16

    class FakeModel:
        config = SimpleNamespace(_attn_implementation="sdpa")
        eval_called = False

        def parameters(self):
            return [FakeParam()]

        def named_parameters(self):
            return [("model.layers.0.weight", FakeParam())]

        def modules(self):
            return [self]

        def eval(self):
            self.eval_called = True

    class FakeAutoProcessor:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            recorded["processor_kwargs"] = kwargs
            return SimpleNamespace()

    class FakeAutoModelForImageTextToText:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            recorded["model_kwargs"] = kwargs
            return FakeModel(), {"missing_keys": [], "mismatched_keys": []}

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoProcessor = FakeAutoProcessor
    fake_transformers.AutoModelForImageTextToText = FakeAutoModelForImageTextToText
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=False: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    spec = {
        "id": "mistralai/Ministral-3-3B-Instruct-2512-BF16",
        "revision": "ef287ce8b4b5f858eaf679e9d6402265beb8624f",
        "family": "ministral",
        "precision": "bf16",
        "dtype": "bf16",
    }
    model, _, _ = model_loader.load_model(spec)
    assert model.eval_called is True
    assert recorded["processor_kwargs"] == {
        "revision": spec["revision"],
        "trust_remote_code": False,
        "fix_mistral_regex": True,
    }
    assert "fix_mistral_regex" not in recorded["model_kwargs"]


def test_worker_env_provenance_and_ephemeral_path_isolation(monkeypatch, tmp_path):
    assert worker_env.verify_worker_packages(PINNED_PHI4MM_PACKAGES, "phi4mm") == PINNED_PHI4MM_PACKAGES
    bad = {**PINNED_PHI4MM_PACKAGES, "transformers": "5.14.1"}
    with pytest.raises(RuntimeError, match="transformers==4.48.2"):
        worker_env.verify_worker_packages(bad, "phi4mm")

    dev_rows = _synthetic_rows("dev")
    gpu = {"gpu": "NVIDIA L4", "gpu_gib": 22.49, "driver": "550.90"}
    monkeypatch.setattr(benchmark, "gpu_info", lambda _: gpu)
    monkeypatch.setattr(benchmark, "prepare_split", lambda *_: tmp_path / "dev.parquet")
    monkeypatch.setattr(benchmark, "read_rows", lambda *_: dev_rows)
    monkeypatch.setattr(benchmark, "provenance", lambda: ({"transformers": "5.14.1"}, "srcsha", "d6f1086"))

    current_worker_packages = {"data": dict(PINNED_PHI4MM_PACKAGES)}
    monkeypatch.setattr(
        benchmark, "inspect_worker_packages",
        lambda python, name: dict(current_worker_packages["data"]),
    )

    def fake_worker(command, env):
        request = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
        directory = Path(request["directory"])
        journal = directory / "predictions.jsonl"
        journal.write_text(
            "".join(json.dumps({"id": row["id"], "latency_ms": 10.0, "answer": "Ok"}) + "\n"
                    for row in request["samples"]),
            encoding="utf-8",
        )
        (directory / "gpu.json").write_text(
            json.dumps({"status": "complete", "load_seconds": 4.0}), encoding="utf-8"
        )
        return 0

    monkeypatch.setattr(benchmark, "run_worker", fake_worker)
    monkeypatch.setattr(benchmark, "score_dev", lambda *_: {"bert_score_f1": 0.81})

    phi_id = ["microsoft/Phi-4-multimodal-instruct"]
    run_a = benchmark.run_benchmark(
        L4_EXTENDED_CONFIG, "smoke", tmp_path / "res_a", tmp_path / "media",
        tmp_path / "official", Path(sys.executable),
        models=phi_id, worker_pythons={"phi4mm": tmp_path / "ephemeral_a/bin/python"},
    )[0]
    run_b = benchmark.run_benchmark(
        L4_EXTENDED_CONFIG, "smoke", tmp_path / "res_b", tmp_path / "media",
        tmp_path / "official", Path(sys.executable),
        models=phi_id, worker_pythons={"phi4mm": tmp_path / "ephemeral_b/bin/python"},
    )[0]
    assert run_a["run_id"] == run_b["run_id"]
    manifest_text = (tmp_path / "res_a/runs" / run_a["run_id"] / "manifest.json").read_text(encoding="utf-8")
    assert "ephemeral_a" not in manifest_text
    assert "ephemeral_b" not in manifest_text
    manifest = json.loads(manifest_text)
    assert manifest["packages"]["transformers"] == "4.48.2"
    assert manifest["packages"]["peft"] == "0.13.2"

    current_worker_packages["data"] = {**PINNED_PHI4MM_PACKAGES, "torch": "2.7.0+cu126"}
    run_c = benchmark.run_benchmark(
        L4_EXTENDED_CONFIG, "smoke", tmp_path / "res_c", tmp_path / "media",
        tmp_path / "official", Path(sys.executable),
        models=phi_id, worker_pythons={"phi4mm": tmp_path / "ephemeral_c/bin/python"},
    )[0]
    assert run_c["run_id"] != run_a["run_id"]


def test_l4_extended_staged_flow_smoke_gate_and_devtest_export(monkeypatch, tmp_path):
    dev_rows = _synthetic_rows("dev")
    devtest_rows = _synthetic_rows("devtest")
    gpu = {"gpu": "NVIDIA L4", "gpu_gib": 22.49, "driver": "550.90"}
    monkeypatch.setattr(benchmark, "gpu_info", lambda _: gpu)
    monkeypatch.setattr(benchmark, "prepare_split", lambda media, split: tmp_path / f"{split}.parquet")
    monkeypatch.setattr(
        benchmark, "read_rows",
        lambda parquet, split, media: dev_rows if split == "dev" else devtest_rows,
    )
    monkeypatch.setattr(
        benchmark, "provenance",
        lambda: ({"transformers": "5.14.1", "torch": "2.6.0+cu124"}, "srcsha", "d6f1086"),
    )
    monkeypatch.setattr(
        benchmark, "inspect_worker_packages",
        lambda python, name: dict(PINNED_PHI4MM_PACKAGES),
    )

    fake_phi_python = tmp_path / "workers/phi4mm/bin/python"
    worker_calls = []
    validated_exports = []
    downloaded = []

    def fake_worker(command, env):
        request = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
        worker_calls.append((command[0], request["spec"]["id"], len(request["samples"])))
        directory = Path(request["directory"])
        journal = directory / "predictions.jsonl"
        journal.write_text(
            "".join(json.dumps({"id": row["id"], "latency_ms": 12.0, "answer": "Sample answer."}) + "\n"
                    for row in request["samples"]),
            encoding="utf-8",
        )
        (directory / "gpu.json").write_text(
            json.dumps({"status": "complete", "load_seconds": 5.0}), encoding="utf-8"
        )
        return 0

    def fake_score(official, scorer_python, parquet, ids, prediction, score_path, stage):
        assert len(ids) == 20
        score_path.write_text(json.dumps({"bert_score_f1": 0.80}), encoding="utf-8")
        return {"bert_score_f1": 0.80}

    def fake_check(official, parquet, prediction):
        rows = json.loads(prediction.read_text(encoding="utf-8"))
        assert len(rows) == 1000
        assert [row["id"] for row in rows] == [row["id"] for row in devtest_rows]
        assert all(row["lang"] == "en" and row["answer"] for row in rows)
        validated_exports.append(prediction.name)

    def fake_download(path):
        assert Path(path).is_file()
        downloaded.append(Path(path).name)

    monkeypatch.setattr(benchmark, "run_worker", fake_worker)
    monkeypatch.setattr(benchmark, "score_dev", fake_score)
    monkeypatch.setattr(benchmark, "check_submission", fake_check)

    results = tmp_path / "results"
    workers = {"phi4mm": fake_phi_python}

    # 1. Devtest is rejected when matching-protocol smoke evidence is missing.
    with pytest.raises(ValueError, match="Devtest requires complete matching-protocol smoke evidence"):
        benchmark.run_benchmark(
            L4_EXTENDED_CONFIG, "devtest", results, tmp_path / "media",
            tmp_path / "official", None, worker_pythons=workers, download=fake_download,
        )
    assert worker_calls == []
    assert not (results / "predictions").exists()

    # 2. Smoke runs all 3 default models in exact order with isolated Phi interpreter.
    smoke_summaries = benchmark.run_benchmark(
        L4_EXTENDED_CONFIG, "smoke", results, tmp_path / "media",
        tmp_path / "official", Path(sys.executable),
        worker_pythons=workers, rate_cu_per_hour=1.96,
    )
    assert [row["model_id"] for row in smoke_summaries] == [
        "google/gemma-4-E4B-it",
        "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "microsoft/Phi-4-multimodal-instruct",
    ]
    assert all(row["status"] == "complete" and row["completed"] == 20 for row in smoke_summaries)
    assert worker_calls == [
        (sys.executable, "google/gemma-4-E4B-it", 20),
        (sys.executable, "mistralai/Ministral-3-8B-Instruct-2512-BF16", 20),
        (str(fake_phi_python), "microsoft/Phi-4-multimodal-instruct", 20),
    ]
    assert (results / "compute_sessions.json").is_file()

    # 3. Unsmoked fallback model and precision override are still rejected for Devtest.
    with pytest.raises(ValueError, match="Ministral-3-3B-Instruct-2512-BF16"):
        benchmark.run_benchmark(
            L4_EXTENDED_CONFIG, "devtest", results, tmp_path / "media",
            tmp_path / "official", None,
            models=["mistralai/Ministral-3-3B-Instruct-2512-BF16"],
            worker_pythons=workers, download=fake_download,
        )
    with pytest.raises(ValueError, match="google/gemma-4-E4B-it"):
        benchmark.run_benchmark(
            L4_EXTENDED_CONFIG, "devtest", results, tmp_path / "media",
            tmp_path / "official", None,
            models=["google/gemma-4-E4B-it"],
            precision_overrides={"google/gemma-4-E4B-it": "nf4"},
            worker_pythons=workers, download=fake_download,
        )

    # 4. Devtest passes gate after matching smoke, validates 1,000 IDs, downloads, saves no scores.
    worker_calls.clear()
    devtest_summaries = benchmark.run_benchmark(
        L4_EXTENDED_CONFIG, "devtest", results, tmp_path / "media",
        tmp_path / "official", None,
        worker_pythons=workers, download=fake_download, rate_cu_per_hour=1.96,
    )
    assert [row["model_id"] for row in devtest_summaries] == [
        "google/gemma-4-E4B-it",
        "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "microsoft/Phi-4-multimodal-instruct",
    ]
    assert all(row["status"] == "complete" and row["completed"] == 1000 for row in devtest_summaries)
    assert all("bert_score_f1" not in row and "score_path" not in row and "scored_count" not in row
               for row in devtest_summaries)
    assert worker_calls == [
        (sys.executable, "google/gemma-4-E4B-it", 1000),
        (sys.executable, "mistralai/Ministral-3-8B-Instruct-2512-BF16", 1000),
        (str(fake_phi_python), "microsoft/Phi-4-multimodal-instruct", 1000),
    ]
    assert downloaded == [
        "prediction_gemma-4-E4B-it.json",
        "prediction_Ministral-3-8B-Instruct-2512-BF16.json",
        "prediction_Phi-4-multimodal-instruct.json",
    ]
    assert len(validated_exports) == 3
    assert (results / "leaderboard.csv").is_file()


def test_l4_extended_rejects_blank_answers_before_scoring_or_export(monkeypatch, tmp_path):
    dev_rows = _synthetic_rows("dev")
    devtest_rows = _synthetic_rows("devtest")
    gpu = {"gpu": "NVIDIA L4", "gpu_gib": 22.49, "driver": "550.90"}
    monkeypatch.setattr(benchmark, "gpu_info", lambda _: gpu)
    monkeypatch.setattr(benchmark, "prepare_split", lambda media, split: tmp_path / f"{split}.parquet")
    monkeypatch.setattr(
        benchmark, "read_rows",
        lambda parquet, split, media: dev_rows if split == "dev" else devtest_rows,
    )
    monkeypatch.setattr(
        benchmark, "provenance",
        lambda: ({"transformers": "5.14.1", "torch": "2.6.0+cu124"}, "srcsha", "d6f1086"),
    )

    blank_last = {"flag": True}
    score_calls = []
    check_calls = []
    download_calls = []

    def fake_worker(command, env):
        request = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
        directory = Path(request["directory"])
        last_idx = len(request["samples"]) - 1
        lines = []
        for idx, row in enumerate(request["samples"]):
            ans = "   " if (blank_last["flag"] and idx == last_idx) else "Sample answer."
            lines.append(json.dumps({"id": row["id"], "latency_ms": 12.0, "answer": ans}) + "\n")
        (directory / "predictions.jsonl").write_text("".join(lines), encoding="utf-8")
        (directory / "gpu.json").write_text(
            json.dumps({"status": "complete", "load_seconds": 5.0}), encoding="utf-8"
        )
        return 0

    monkeypatch.setattr(benchmark, "run_worker", fake_worker)
    monkeypatch.setattr(benchmark, "score_dev", lambda *args: score_calls.append(args) or {"bert_score_f1": 0.8})
    monkeypatch.setattr(benchmark, "check_submission", lambda *args: check_calls.append(args))

    results = tmp_path / "res"
    gemma_id = ["google/gemma-4-E4B-it"]

    # 1. Blank answer in smoke fails finalization, skips scoring, and does not satisfy devtest gate.
    smoke_fail = benchmark.run_benchmark(
        L4_EXTENDED_CONFIG, "smoke", results, tmp_path / "media",
        tmp_path / "official", Path(sys.executable), models=gemma_id,
    )[0]
    assert smoke_fail["status"] == "finalization_failed"
    assert smoke_fail["coverage"] < 1.0
    assert "coverage" in smoke_fail["error"]
    assert score_calls == []
    assert not (results / "runs" / smoke_fail["run_id"] / "prediction_smoke.json").exists()

    with pytest.raises(ValueError, match="Devtest requires complete matching-protocol smoke evidence"):
        benchmark.run_benchmark(
            L4_EXTENDED_CONFIG, "devtest", results, tmp_path / "media",
            tmp_path / "official", None, models=gemma_id, download=download_calls.append,
        )

    # 2. Valid smoke passes, and missing gpu.json falls back to load_seconds=0 during devtest CU estimate.
    blank_last["flag"] = False
    smoke_res = tmp_path / "res_valid"
    smoke_ok = benchmark.run_benchmark(
        L4_EXTENDED_CONFIG, "smoke", smoke_res, tmp_path / "media",
        tmp_path / "official", Path(sys.executable), models=gemma_id,
    )[0]
    assert smoke_ok["status"] == "complete"
    assert smoke_ok["coverage"] == 1.0
    (smoke_res / "runs" / smoke_ok["run_id"] / "gpu.json").unlink()

    # 3. Blank answer in devtest fails finalization with no checker call, download, or export.
    blank_last["flag"] = True
    devtest_fail = benchmark.run_benchmark(
        L4_EXTENDED_CONFIG, "devtest", smoke_res, tmp_path / "media",
        tmp_path / "official", None, models=gemma_id,
        download=download_calls.append, rate_cu_per_hour=1.96,
    )[0]
    assert devtest_fail["status"] == "finalization_failed"
    assert devtest_fail["coverage"] < 1.0
    assert "coverage" in devtest_fail["error"]
    assert check_calls == []
    assert download_calls == []
    assert not (smoke_res / "predictions").exists()
