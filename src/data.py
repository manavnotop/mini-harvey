import os
import json
from dataclasses import dataclass
from datasets import Dataset

def load_dataset(file_path: str) -> Dataset:
  """Loads JSON dataset with instruction/input/output format."""
  if not os.path.exists(file_path):
    raise FileNotFoundError(f"Dataset not found: {file_path}")

  with open(file_path, 'r', encoding='utf-8') as f:
    data = json.load(f)
  print(f"Loaded {len(data)} examples from {file_path}")
  return Dataset.from_list(data)

def apply_chat_template(examples, tokenizer):
  """Formats examples using Phi-3 style chat template."""
  instructions = examples["instruction"]
  inputs = examples["input"]
  outputs = examples["output"]
  texts = []

  for instruction, input_text, output_text in zip(instructions, inputs, outputs):
    full_prompt = f"{instruction}\n{input_text}".strip() if input_text and input_text.strip() else instruction
    text = f"<|user|>\n{full_prompt}<|end|>\n<|assistant|>\n{output_text}<|end|>"
    texts.append(text)

  return {"text": texts}