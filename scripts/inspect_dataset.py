
import json
from pathlib import Path
from statistics import median
from transformers import AutoTokenizer


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR.parent / "Qwen2.5-Coder-0.5B"


def load_dataset(filename):
    path = DATA_DIR / filename

    with path.open("r", encoding="utf-8-sig") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def create_prompt(sample):
    return (
        f"{sample['instruction']}\n\n"
        f"Code:\n{sample['input']}\n\n"
        f"Explanation:\n"
    )


def print_statistics(title, values):
    print(f"\n{title}")
    print(f"  Minimum: {min(values)}")
    print(f"  Median:  {median(values)}")
    print(f"  Maximum: {max(values)}")


def main():
    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    print("Tokenizer loaded successfully.")

    for filename in ["train.jsonl", "eval.jsonl"]:
        samples = load_dataset(filename)

        prompt_lengths = []
        output_lengths = []
        total_lengths = []

        for sample in samples:
            prompt = create_prompt(sample)
            output = sample["output"]

            full_text = (
                prompt
                + output
                + (tokenizer.eos_token or "")
            )

            prompt_tokens = tokenizer.encode(
                prompt,
                add_special_tokens=False
            )

            output_tokens = tokenizer.encode(
                output,
                add_special_tokens=False
            )

            full_tokens = tokenizer.encode(
                full_text,
                add_special_tokens=False
            )

            prompt_lengths.append(len(prompt_tokens))
            output_lengths.append(len(output_tokens))
            total_lengths.append(len(full_tokens))

        print("\n================================")
        print(f"Dataset: {filename}")
        print(f"Number of samples: {len(samples)}")

        print_statistics("Prompt token lengths:", prompt_lengths)
        print_statistics("Output token lengths:", output_lengths)
        print_statistics("Total token lengths:", total_lengths)

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
