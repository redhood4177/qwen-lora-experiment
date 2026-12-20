
import json
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR.parent / "Qwen2.5-Coder-0.5B"
TRAIN_FILE = PROJECT_DIR / "data" / "train.jsonl"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "lora_adapter"

MAX_LENGTH = 160
NUM_EPOCHS = 5
LEARNING_RATE = 2e-4

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available.")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model directory not found: {MODEL_PATH}")

if not TRAIN_FILE.exists():
    raise FileNotFoundError(f"Training file not found: {TRAIN_FILE}")


# --------------------------------------------------
# 2. Load training data
# --------------------------------------------------

print("Loading training dataset...")

with TRAIN_FILE.open("r", encoding="utf-8-sig") as file:
    samples = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

if not samples:
    raise ValueError("Training dataset is empty.")

print(f"Training samples: {len(samples)}")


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

tokenizer.padding_side = "right"

print("Tokenizer loaded successfully.")


# --------------------------------------------------
# 4. Prepare prompts and labels
# --------------------------------------------------


class CodeExplanationDataset(torch.utils.data.Dataset):

    def __init__(self, data, tokenizer, max_length):
        self.items = []
        sequence_lengths = []

        for index, sample in enumerate(data, start=1):

            prompt = (
                "### Instruction:\n"
                f"{sample['instruction']}\n\n"
                "### Code:\n"
                f"{sample['input']}\n\n"
                "### Explanation:\n"
            )

            prompt_ids = tokenizer(
                prompt,
                add_special_tokens=False,
            )["input_ids"]

            response_ids = tokenizer(
                sample["output"],
                add_special_tokens=False,
            )["input_ids"]

            total_length = (
                len(prompt_ids) + len(response_ids) + 1
            )

            if total_length > max_length:
                raise ValueError(
                    f"Sample {index} exceeds MAX_LENGTH: "
                    f"{total_length} > {max_length}"
                )

            input_ids = (
                prompt_ids
                + response_ids
                + [tokenizer.eos_token_id]
            )

            labels = (
                [-100] * len(prompt_ids)
                + response_ids
                + [tokenizer.eos_token_id]
            )

            self.items.append({
                "input_ids": input_ids,
                "labels": labels,
            })

            sequence_lengths.append(total_length)

        print(
            f"Sequence lengths: "
            f"min={min(sequence_lengths)}, "
            f"max={max(sequence_lengths)}"
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]

train_dataset = CodeExplanationDataset(
    samples,
    tokenizer,
    MAX_LENGTH,
)

print(f"Prepared samples: {len(train_dataset)}")


# --------------------------------------------------
# 5. Data collator
# --------------------------------------------------

class CustomDataCollator:

    def __init__(self, tokenizer):
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, features):

        max_length = max(
            len(item["input_ids"])
            for item in features
        )

        input_ids = []
        attention_mask = []
        labels = []

        for item in features:

            padding_length = (
                max_length - len(item["input_ids"])
            )

            input_ids.append(
                item["input_ids"]
                + [self.pad_token_id] * padding_length
            )

            attention_mask.append(
                [1] * len(item["input_ids"])
                + [0] * padding_length
            )

            labels.append(
                item["labels"]
                + [-100] * padding_length
            )

        return {
            "input_ids": torch.tensor(
                input_ids, dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                attention_mask, dtype=torch.long
            ),
            "labels": torch.tensor(
                labels, dtype=torch.long
            ),
        }


data_collator = CustomDataCollator(tokenizer)


# --------------------------------------------------
# 6. Load base model
# --------------------------------------------------

print("\nLoading base model...")

model = AutoModelForCausalLM.from_pretrained(
    str(MODEL_PATH),
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    local_files_only=True,
)

model.config.use_cache = False

print("Base model loaded successfully.")


# --------------------------------------------------
# 7. Configure LoRA
# --------------------------------------------------

print("\nApplying LoRA...")

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)

model.gradient_checkpointing_enable()
model.enable_input_require_grads()

model.print_trainable_parameters()


# --------------------------------------------------
# 8. Training configuration
# --------------------------------------------------

training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),

    num_train_epochs=NUM_EPOCHS,

    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,

    learning_rate=LEARNING_RATE,
    weight_decay=0.01,
    warmup_ratio=0.03,

    fp16=True,

    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    },

    logging_strategy="steps",
    logging_steps=1,

    save_strategy="epoch",
    save_total_limit=2,

    optim="adamw_torch",

    report_to="none",
    dataloader_num_workers=0,
    remove_unused_columns=False,
)


# --------------------------------------------------
# 9. Start training
# --------------------------------------------------

print("\n================================")
print("Starting LoRA fine-tuning...")
print("================================\n")

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=data_collator,
)

trainer.train()


# --------------------------------------------------
# 10. Save adapter
# --------------------------------------------------

print("\nSaving LoRA adapter...")

trainer.save_model(str(OUTPUT_DIR))
tokenizer.save_pretrained(str(OUTPUT_DIR))

print("\n================================")
print("Training completed successfully.")
print(f"Adapter saved at: {OUTPUT_DIR}")
print("================================")

print(
    f"\nGPU memory allocated: "
    f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
)
