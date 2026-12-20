
import gc
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR.parent / "Qwen2.5-Coder-0.5B"
ADAPTER_PATH = PROJECT_DIR / "outputs" / "lora_adapter"
EVAL_FILE = PROJECT_DIR / "data" / "eval.jsonl"

RESULT_FILE = PROJECT_DIR / "outputs" / "evaluation_results.jsonl"

MAX_NEW_TOKENS = 200

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available.")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not ADAPTER_PATH.joinpath("adapter_config.json").exists():
    raise FileNotFoundError("LoRA adapter was not found.")

if not EVAL_FILE.exists():
    raise FileNotFoundError("Evaluation dataset was not found.")


# --------------------------------------------------
# 2. Load evaluation dataset
# --------------------------------------------------

print("Loading evaluation dataset...")

with EVAL_FILE.open("r", encoding="utf-8-sig") as file:
    eval_samples = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

print(f"Evaluation samples: {len(eval_samples)}")


# --------------------------------------------------
# 3. Load tokenizer
# --------------------------------------------------

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Tokenizer loaded successfully.")


# --------------------------------------------------
# 4. Prompt construction
# --------------------------------------------------

def create_prompt(sample):

    return (
        "### Instruction:\n"
        f"{sample['instruction']}\n\n"
        "### Code:\n"
        f"{sample['input']}\n\n"
        "### Explanation:\n"
    )


# --------------------------------------------------
# 5. Model loading
# --------------------------------------------------

def load_base_model():

    print("Loading base model...")

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )

    model.to("cuda")
    model.eval()

    return model


# --------------------------------------------------
# 6. Generate model response
# --------------------------------------------------

def generate_response(model, prompt):

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    )

    inputs = {
        key: value.to("cuda")
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]

    return tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()


# --------------------------------------------------
# 7. Evaluate base model
# --------------------------------------------------

print("\n================================")
print("Evaluating BASE model")
print("================================")

base_results = []

base_model = load_base_model()

for index, sample in enumerate(eval_samples, start=1):

    prompt = create_prompt(sample)

    response = generate_response(
        base_model,
        prompt,
    )

    base_results.append(response)

    print(f"\nBase model - Sample {index}")
    print(response)


# Release base model from GPU
del base_model
gc.collect()
torch.cuda.empty_cache()


# --------------------------------------------------
# 8. Evaluate fine-tuned model
# --------------------------------------------------

print("\n================================")
print("Evaluating FINE-TUNED model")
print("================================")

finetuned_model = load_base_model()

finetuned_model = PeftModel.from_pretrained(
    finetuned_model,
    str(ADAPTER_PATH),
    is_trainable=False,
)

finetuned_model.eval()

finetuned_results = []

for index, sample in enumerate(eval_samples, start=1):

    prompt = create_prompt(sample)

    response = generate_response(
        finetuned_model,
        prompt,
    )

    finetuned_results.append(response)

    print(f"\nFine-tuned model - Sample {index}")
    print(response)


# --------------------------------------------------
# 9. Save comparison results
# --------------------------------------------------

print("\nSaving evaluation results...")

with RESULT_FILE.open("w", encoding="utf-8") as file:

    for index, sample in enumerate(eval_samples):

        result = {
            "sample": index + 1,
            "instruction": sample["instruction"],
            "input": sample["input"],
            "reference_output": sample["output"],
            "base_model_output": base_results[index],
            "finetuned_model_output": finetuned_results[index],
        }

        file.write(
            json.dumps(result, ensure_ascii=False) + "\n"
        )


# --------------------------------------------------
# 10. Finish
# --------------------------------------------------

del finetuned_model
gc.collect()
torch.cuda.empty_cache()

print("\n================================")
print("Evaluation completed successfully.")
print(f"Results saved to: {RESULT_FILE}")
print("================================")

print(
    f"\nGPU memory allocated: "
    f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
)
