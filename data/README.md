# Dataset

This directory contains the training and evaluation datasets used in the fine-tuning experiment.

## Files

| File | Description | Samples |
|---|---|---:|
| `train.jsonl` | Training dataset | 30 |
| `eval.jsonl` | Evaluation dataset | 5 |

## Data Format

Both files use JSON Lines (JSONL) format.

Each line represents one independent sample containing three fields:

- `instruction`: The task instruction.
- `input`: The Python source code.
- `output`: The expected explanation.

Example:

```json
{
  "instruction": "Explain the following Python function.",
  "input": "def add(a, b):\\n    return a + b",
  "output": "The function adds two values and returns their sum."
}
```

## Validation

The dataset was checked using:

`scripts/validate_dataset.py`

Both files passed the dataset validation process.

## Token Inspection

Token lengths were inspected using:

`scripts/inspect_dataset.py`

The maximum sequence length used during training was set to 160 tokens.

## Dataset Separation

The evaluation samples are separate from the training samples and are used to compare the base and fine-tuned models.
