# Experiment Outputs

This directory contains the outputs generated during the LoRA fine-tuning and evaluation processes.

## Directory Structure

```text
outputs/
│
├── lora_adapter/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── ...
│
├── evaluation_results.jsonl
│
└── README.md
```

## 1. LoRA Adapter

The `lora_adapter/` directory contains the trained LoRA adapter and its configuration.

The adapter can be loaded together with the original pretrained model.

The original base model weights are not included in this directory.

Training checkpoints are also retained in the adapter output directory.

## 2. Evaluation Results

The file `evaluation_results.jsonl` contains the results of comparing the base model and the fine-tuned model.

Each record includes:

- Sample number
- Instruction
- Input code
- Reference output
- Base model output
- Fine-tuned model output

## 3. Reproducibility

To reproduce the evaluation, the original base model and the saved LoRA adapter are required.

The base model must be available locally at the path expected by the evaluation script.

## 4. Notes

The adapter and evaluation results represent the output of this specific experimental run.

They should not be interpreted as evidence of general model performance improvement.
