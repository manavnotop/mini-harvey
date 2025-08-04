from unsloth import FastLanguageModel
from .config import MODEL_NAME, MAX_SEQ_LENGTH, DTYPE, LOAD_IN_4BIT, \
  LORA_R, LORA_ALPHA, LORA_DROPOUT, TARGET_MODULES, USE_GRADIENT_CHECKPOINTING


def load_model_and_tokenizer():
  """Loads the base model and tokenizer with Unsloth optimizations."""
  print(f"🚀 Loading model: {MODEL_NAME}")
  model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=DTYPE,
    load_in_4bit=LOAD_IN_4BIT,
  )

  # Set chat template for Phi-3
  tokenizer.chat_template = """<|system|>
    You are a direct, confident, and no-nonsense advisor who gives bold, actionable advice.<|end|>
    <|user|>
    {{ prompt }}<|end|>
    <|assistant|>"""

  tokenizer.padding_side = "right"
  return model, tokenizer


def apply_lora_adapters(model):
  print("Applying LoRA adapters...")
  model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    target_modules=TARGET_MODULES,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    use_gradient_checkpointing=USE_GRADIENT_CHECKPOINTING,
    random_state=3407,
  )
  return model