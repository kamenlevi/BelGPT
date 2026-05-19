# Translated benchmarks for lm-evaluation-harness

Drop YAML task definitions here. Each file follows the lm-eval-harness
schema (`task: ...`, `dataset_path: ...`, `doc_to_text: ...`,
`doc_to_choice: ...`, `metric_list: ...`).

To register them with the harness for a run:

```bash
export LM_EVAL_TASK_PATH=$(pwd)/eval/translated_benches
python -m lm_eval --model hf --model_args pretrained=... --tasks mmlu_be ...
```

Recommended tasks to translate (in priority order):

1. **MMLU-be** — multiple choice, 57 subjects. Use the published bgGPT
   translation pipeline as a reference: machine translate first, then
   manually fix ambiguous questions (especially Winogrande where
   grammatical gender can leak the answer).
2. **HellaSwag-be** — sentence completion, 10k validation set.
3. **ARC-Easy / ARC-Challenge -be** — grade-school science MCQs.
4. **Winogrande-be** — pronoun resolution; requires manual rewriting
   for ~30% of items to remove gender leakage.
5. **TruthfulQA-be** — optional, for hallucination measurement.

Place finished YAMLs as `mmlu_be.yaml`, `hellaswag_be.yaml`, etc., and
upload the translated splits to HuggingFace under
`belgpt/translated-benches`.
