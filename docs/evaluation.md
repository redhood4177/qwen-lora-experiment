# Evaluation

## 1. Evaluation Objective

The evaluation compares the original Qwen2.5-Coder-0.5B model with its LoRA fine-tuned version.

The purpose is to observe how fine-tuning changes the generated explanations for Python functions.

## 2. Evaluation Dataset

The evaluation dataset contains 5 samples that are separate from the training dataset.

The same samples are provided to both models.

## 3. Evaluation Procedure

The evaluation process consists of:

1. Loading the base model.
2. Generating explanations for the evaluation samples.
3. Loading the base model again with the trained LoRA adapter.
4. Generating explanations using the same prompts and generation settings.
5. Saving both outputs for comparison.

Generation uses deterministic decoding (`do_sample=False`).

The final evaluation uses a maximum generation length of 200 new tokens.

## 4. Qualitative Observations

The fine-tuned model generally produces shorter and more direct explanations.

Some responses show a clearer and more concise structure.

However, shorter explanations sometimes omit details about parameters or execution behavior.

A factual error was also observed in the `count_vowels` example: the fine-tuned model claimed that the input characters were converted to lowercase, although the evaluated code did not perform this operation.

This demonstrates that fine-tuning does not guarantee factual correctness.

## 5. Evaluation Criteria

The outputs can be assessed using the following criteria:

- Factual correctness
- Completeness
- Absence of unsupported claims
- Clarity and readability

A small manual scoring scheme may be used for exploratory comparison.

## 6. Limitations

- Only five evaluation samples were used.
- The evaluation is qualitative.
- The results are not statistically conclusive.
- The small dataset limits conclusions about generalization.
- Generation length limits can affect the completeness of responses.

## 7. Result File

The generated outputs are saved in:

`outputs/evaluation_results.jsonl`

Each record contains the input example, reference explanation, base model output, and fine-tuned model output.

## 8. Conclusion

The experiment demonstrates that LoRA fine-tuning can modify the response behavior of a pretrained code language model.

However, the available results are insufficient to establish a general improvement in code explanation quality.
