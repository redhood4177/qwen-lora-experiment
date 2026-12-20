# Experiment Design

## 1. Objective

The objective of this experiment is to demonstrate the fine-tuning of a pretrained code language model using a small custom dataset and the LoRA method.

The experiment investigates whether supervised fine-tuning can influence the model's responses when explaining Python functions.

## 2. Research Question

Can LoRA fine-tuning with a small curated dataset modify the behavior of Qwen2.5-Coder-0.5B when generating Python function explanations?

## 3. Model Selection

Qwen2.5-Coder-0.5B was selected as the base model.

The model is a pretrained language model designed for code-related tasks.

The base model was used without replacing its original weights. LoRA adapters were introduced to train a small number of additional parameters.

## 4. Task Definition

The selected task is Python function explanation.

For each input function, the model is expected to explain:

- The purpose of the function.
- Its input parameters.
- The main execution steps.
- Its return value.
- Detectable errors or limitations, when applicable.

## 5. Dataset Design

The dataset contains:

| Dataset | Number of samples |
|---|---:|
| Training | 30 |
| Evaluation | 5 |

The examples consist of short Python functions and their corresponding explanations.

The evaluation samples are kept separate from the training samples.

## 6. Experimental Comparison

Two models are compared:

1. The original base model.
2. The same base model with the trained LoRA adapter.

Both models receive identical evaluation examples and use the same generation configuration.

## 7. Expected Observation

The experiment aims to observe changes in:

- Response structure.
- Explanation style.
- Level of detail.
- Factual correctness.
- Consistency with the intended task.

No improvement in general model performance is assumed in advance.

## 8. Scope

This is a limited experimental demonstration, not a comprehensive benchmark or a full-scale model training project.
