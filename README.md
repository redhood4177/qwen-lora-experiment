# Qwen LoRA Fine-Tuning Experiment

A small-scale fine-tuning experiment using LoRA on the Qwen2.5-Coder-0.5B base model.

## Overview

This project demonstrates a practical experiment in fine-tuning a pretrained language model using Low-Rank Adaptation (LoRA).

The objective is to investigate whether a small, curated dataset can modify the model's behavior when generating explanations for Python functions.

This experiment focuses on Python code explanation, including:

- Function purpose
- Input parameters
- Execution logic
- Return values
- Detectable errors and limitations

## Model

- Model: Qwen2.5-Coder-0.5B
- Model type: Base pretrained model
- Fine-tuning method: LoRA
- Training approach: Supervised fine-tuning (SFT)
- Model precision: FP16

The original pretrained model is stored separately and is not included in this repository.

## Dataset

The dataset consists of two JSONL files:

- `data/train.jsonl`: 30 training samples
- `data/eval.jsonl`: 5 evaluation samples

The evaluation examples are separate from the training examples.

## Hardware and Software

- GPU: NVIDIA GeForce GTX 1650 Ti (4 GB VRAM)
- RAM: 16 GB
- Python: 3.12.7
- PyTorch: 2.7.1+cu126
- Transformers: 4.53.1
- PEFT: 0.22.0
- Accelerate: 1.8.1
- Safetensors: 0.5.3

## Project Structure

```text
qwen-lora-experiment/
│
├── data/
│   ├── train.jsonl
│   ├── eval.jsonl
│   └── README.md
│
├── scripts/
│   ├── validate_dataset.py
│   ├── inspect_dataset.py
│   ├── train.py
│   └── evaluate.py
│
├── outputs/
│   ├── lora_adapter/
│   ├── evaluation_results.jsonl
│   └── README.md
│
├── docs/
│   ├── experiment_design.md
│   ├── training_details.md
│   └── evaluation.md
│
└── README.md
```

## Workflow

1. Prepare the training and evaluation datasets.
2. Validate the JSONL files.
3. Inspect token lengths.
4. Load the pretrained model.
5. Apply LoRA adapters.
6. Fine-tune the model.
7. Save the trained adapter.
8. Compare the base and fine-tuned models using the same evaluation examples.

## Results

The LoRA training process completed successfully, and the adapter was saved.

The evaluation results are available in:

`outputs/evaluation_results.jsonl`

The experiment provides an initial qualitative comparison between the base model and the fine-tuned model.

The results do not establish general performance improvement because the evaluation dataset is small.

## Limitations

- The training dataset contains only 30 samples.
- The evaluation dataset contains only 5 samples.
- The evaluation is qualitative and limited in scope.
- Fine-tuning does not guarantee factual correctness.
- The experiment does not measure generalization across large or diverse code datasets.

## License

The base model is subject to its original license. The licensing terms for this experiment's code and data should be specified separately if the repository is distributed publicly.
