"""Local image-to-text inference using the checkpoint's native processor."""
from collections import Counter
from copy import deepcopy

import torch

OMNI_SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
    "perceiving auditory and visual inputs, as well as generating text and speech."
)
PHI4MM_VISION_MODE = 1


def format_user_text(question: str, instruction: str) -> str:
    return f"{question}\n{instruction}"


def _quantization(precision, dtype):
    if precision not in {"nf4", "int8"}:
        return None
    from transformers import BitsAndBytesConfig

    if precision == "nf4":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    return BitsAndBytesConfig(load_in_8bit=True, llm_int8_enable_fp32_cpu_offload=False)


def _inspect(model, precision, dtype, family=None):
    placements = Counter(str(parameter.device) for parameter in model.parameters())
    if not placements or any(not device.startswith("cuda:") for device in placements):
        raise RuntimeError(f"CPU/disk/meta offload is disabled. Parameter devices: {dict(placements)}")
    experts = Counter()
    vision_lora = 0
    for name, parameter in model.named_parameters():
        if ".experts." in name:
            experts[str(parameter.dtype)] += parameter.numel()
        if family == "phi4mm" and "lora_" in name and "vision" in name:
            vision_lora += 1
    modules = Counter(type(module).__name__ for module in model.modules())
    linear_type = {"nf4": "Linear4bit", "int8": "Linear8bitLt"}.get(precision)
    quantized_count = modules[linear_type] if linear_type else 0
    if linear_type and not quantized_count:
        raise RuntimeError(f"{precision} requested but no {linear_type} modules were loaded")
    if precision == "nf4":
        if any(getattr(getattr(module.weight, "quant_state", None), "quant_type", None) != "nf4"
               for module in model.modules() if type(module).__name__ == linear_type):
            raise RuntimeError("At least one 4-bit layer has no loaded NF4 quantization state")
    if family == "phi4mm" and not vision_lora:
        raise RuntimeError("Phi-4-multimodal vision LoRA adapter weights were not loaded")
    info = {"compute_dtype": str(dtype).removeprefix("torch."),
            "quantized_layers": quantized_count, "expert_dtypes": dict(experts),
            "parameter_devices": dict(placements),
            "attention_backend": getattr(model.config, "_attn_implementation", None)}
    if family == "phi4mm":
        info["vision_lora_tensors"] = vision_lora
    return info


def load_model(spec):
    dtype = getattr(torch, {"bf16": "bfloat16", "fp16": "float16"}[spec["dtype"]])
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 compute is unavailable on this GPU")
    family = spec["family"]
    if family == "omni":
        from transformers import (
            Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration,
        )
        processor_class = Qwen2_5OmniProcessor
        model_class = Qwen2_5OmniThinkerForConditionalGeneration
        trust_remote_code = False
    elif family == "phi4mm":
        from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor, GenerationConfig
        processor_class = AutoProcessor
        model_class = AutoModelForCausalLM
        trust_remote_code = True
    else:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        processor_class = AutoProcessor
        model_class = AutoModelForImageTextToText
        trust_remote_code = False

    revision = {"revision": spec["revision"], "trust_remote_code": trust_remote_code}
    processor_kwargs = dict(revision)
    if family == "ministral":
        processor_kwargs["fix_mistral_regex"] = True
    processor = processor_class.from_pretrained(spec["id"], **processor_kwargs)
    options = {"device_map": {"": torch.cuda.current_device()}, **revision}
    if family == "phi4mm":
        config = AutoConfig.from_pretrained(spec["id"], **revision)
        # Use eager attention so the isolated Phi worker does not require flash-attn.
        config._attn_implementation = "eager"
        options.update(config=config, torch_dtype=dtype, attn_implementation="eager")
    else:
        options.update(dtype=dtype, attn_implementation="sdpa")
    quantization = _quantization(spec["precision"], dtype)
    if quantization is not None:
        options["quantization_config"] = quantization
    model, loading = model_class.from_pretrained(spec["id"], output_loading_info=True, **options)
    if loading.get("missing_keys") or loading.get("mismatched_keys"):
        missing = sorted(loading.get("missing_keys", []))[:8]
        mismatches = list(loading.get("mismatched_keys", []))[:8]
        raise RuntimeError(f"Checkpoint did not initialize all model weights: "
                           f"missing={missing}, mismatched={mismatches}")
    if family == "phi4mm":
        if getattr(getattr(model, "generation_config", None), "eos_token_id", None) is None:
            model.generation_config = GenerationConfig.from_pretrained(spec["id"], **revision)
        if hasattr(model, "set_lora_adapter"):
            model.set_lora_adapter("vision")
        elif hasattr(getattr(model, "model", None), "set_lora_adapter"):
            model.model.set_lora_adapter("vision")
    model.eval()
    return model, processor, _inspect(model, spec["precision"], dtype, family=family)


def _assert_ministral_prompt(text: str, user_text: str, image_token: str):
    if "[SYSTEM_PROMPT]" in text:
        after_open = text.split("[SYSTEM_PROMPT]", 1)[1]
        if "[/SYSTEM_PROMPT]" not in after_open:
            raise RuntimeError("Ministral chat template has unclosed [SYSTEM_PROMPT]")
        system_body = after_open.split("[/SYSTEM_PROMPT]", 1)[0]
        if system_body.strip():
            raise RuntimeError(
                f"Ministral chat template injected non-empty system prompt: {system_body[:80]!r}"
            )
    if user_text not in text:
        raise RuntimeError("Ministral chat template did not preserve exact user prompt text")
    if image_token not in text:
        raise RuntimeError(f"Ministral chat template omitted image token {image_token!r}")


def build_inputs(processor, family, image, question, instruction):
    user_text = format_user_text(question, instruction)
    if family == "omni":
        content = [{"type": "image", "image": image},
                   {"type": "text", "text": user_text}]
        messages = [
            {"role": "system", "content": [{"type": "text", "text": OMNI_SYSTEM}]},
            {"role": "user", "content": content},
        ]
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    elif family == "ministral":
        messages = [
            {"role": "system", "content": ""},
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": user_text},
            ]},
        ]
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        image_token = getattr(processor, "image_token", None) or "[IMG]"
        _assert_ministral_prompt(text, user_text, image_token)
        inputs = processor(text=[text], images=[image], return_tensors="pt")
    elif family == "phi4mm":
        prompt = f"<|user|><|image_1|>{user_text}<|end|><|assistant|>"
        inputs = processor(text=prompt, images=[image], return_tensors="pt")
    else:
        content = [{"type": "image", "image": image},
                   {"type": "text", "text": user_text}]
        messages = [{"role": "user", "content": content}]
        options = {"enable_thinking": False} if family == "qwen_hybrid" else {}
        if family.startswith("gemma"):
            options["enable_thinking"] = False
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True,
                                               tokenize=True, return_dict=True,
                                               return_tensors="pt", **options)

    input_ids = inputs.get("input_ids") if hasattr(inputs, "get") else None
    if not isinstance(input_ids, torch.Tensor) or not input_ids.numel() or input_ids.is_floating_point():
        raise RuntimeError(f"{family} processor produced invalid input_ids tensor")

    if family == "phi4mm":
        image_embeds = inputs.get("input_image_embeds") if hasattr(inputs, "get") else None
        if not isinstance(image_embeds, torch.Tensor) or not image_embeds.numel():
            raise RuntimeError("phi4mm processor produced no input_image_embeds tensor")
        input_mode = inputs.get("input_mode") if hasattr(inputs, "get") else None
        if (not isinstance(input_mode, torch.Tensor) or not input_mode.numel()
                or input_mode.is_floating_point()
                or any(int(v) != PHI4MM_VISION_MODE for v in input_mode.reshape(-1).tolist())):
            raise RuntimeError(
                f"phi4mm processor did not produce vision input_mode={PHI4MM_VISION_MODE}: {input_mode!r}"
            )
    else:
        # Fail closed if an incompatible processor silently produces text-only input.
        if not any(name.startswith("pixel_values") and value.numel() for name, value in inputs.items()
                   if isinstance(value, torch.Tensor)):
            raise RuntimeError(f"{family} processor produced no image tensors")
    return inputs


def generate(model, processor, spec, image, question, instruction, max_new_tokens):
    inputs = build_inputs(processor, spec["family"], image, question, instruction)
    dtype = getattr(torch, {"bf16": "bfloat16", "fp16": "float16"}[spec["dtype"]])
    inputs = {name: (value.to(device=model.device, dtype=dtype) if value.is_floating_point()
                     else value.to(device=model.device)) if isinstance(value, torch.Tensor)
              else value for name, value in inputs.items()}
    config = deepcopy(model.generation_config)
    config.do_sample = False
    config.num_beams = 1
    config.repetition_penalty = 1.0
    config.temperature = config.top_p = config.top_k = config.min_p = None
    config.max_new_tokens = max_new_tokens
    config.return_dict_in_generate = False
    generated = model.generate(**inputs, generation_config=config)
    suffix = generated[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(suffix, skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)[0].strip()
