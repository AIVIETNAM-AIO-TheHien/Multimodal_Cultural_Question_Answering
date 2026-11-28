"""Local image-to-text inference using the checkpoint's native processor."""
from collections import Counter
from copy import deepcopy

import torch
from transformers import (
    AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig,
    Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration,
)

OMNI_SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
    "perceiving auditory and visual inputs, as well as generating text and speech."
)


def _quantization(precision, dtype):
    if precision == "nf4":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    if precision == "int8":
        return BitsAndBytesConfig(load_in_8bit=True, llm_int8_enable_fp32_cpu_offload=False)
    return None


def _inspect(model, precision, dtype):
    placements = Counter(str(parameter.device) for parameter in model.parameters())
    if not placements or any(not device.startswith("cuda:") for device in placements):
        raise RuntimeError(f"CPU/disk/meta offload is disabled. Parameter devices: {dict(placements)}")
    experts = Counter()
    for name, parameter in model.named_parameters():
        if ".experts." in name:
            experts[str(parameter.dtype)] += parameter.numel()
    modules = Counter(type(module).__name__ for module in model.modules())
    linear_type = {"nf4": "Linear4bit", "int8": "Linear8bitLt"}.get(precision)
    quantized_count = modules[linear_type] if linear_type else 0
    if linear_type and not quantized_count:
        raise RuntimeError(f"{precision} requested but no {linear_type} modules were loaded")
    if precision == "nf4":
        if any(getattr(getattr(module.weight, "quant_state", None), "quant_type", None) != "nf4"
               for module in model.modules() if type(module).__name__ == linear_type):
            raise RuntimeError("At least one 4-bit layer has no loaded NF4 quantization state")
    return {"compute_dtype": str(dtype).removeprefix("torch."),
            "quantized_layers": quantized_count, "expert_dtypes": dict(experts),
            "parameter_devices": dict(placements),
            "attention_backend": model.config._attn_implementation}


def load_model(spec):
    dtype = getattr(torch, {"bf16": "bfloat16", "fp16": "float16"}[spec["dtype"]])
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 compute is unavailable on this GPU")
    omni = spec["family"] == "omni"
    processor_class = Qwen2_5OmniProcessor if omni else AutoProcessor
    model_class = Qwen2_5OmniThinkerForConditionalGeneration if omni else AutoModelForImageTextToText
    revision = {"revision": spec["revision"], "trust_remote_code": False}
    processor = processor_class.from_pretrained(spec["id"], **revision)
    options = {"device_map": {"": torch.cuda.current_device()}, "dtype": dtype,
               "attn_implementation": "sdpa", **revision}
    quantization = _quantization(spec["precision"], dtype)
    if quantization is not None:
        options["quantization_config"] = quantization
    model, loading = model_class.from_pretrained(spec["id"], output_loading_info=True, **options)
    if loading.get("missing_keys") or loading.get("mismatched_keys"):
        missing = sorted(loading.get("missing_keys", []))[:8]
        mismatches = list(loading.get("mismatched_keys", []))[:8]
        raise RuntimeError(f"Checkpoint did not initialize all model weights: "
                           f"missing={missing}, mismatched={mismatches}")
    model.eval()
    return model, processor, _inspect(model, spec["precision"], dtype)


def build_inputs(processor, family, image, question, instruction):
    content = [{"type": "image", "image": image},
               {"type": "text", "text": f"{question}\n{instruction}"}]
    messages = [{"role": "user", "content": content}]
    if family == "omni":
        messages.insert(0, {"role": "system", "content": [{"type": "text", "text": OMNI_SYSTEM}]})
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    else:
        options = {"enable_thinking": False} if family == "qwen_hybrid" else {}
        if family.startswith("gemma"):
            options["enable_thinking"] = False
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True,
                                               tokenize=True, return_dict=True,
                                               return_tensors="pt", **options)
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
