from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import is_bfloat16_supported
from .config import BATCH_SIZE, GRADIENT_ACCUMULATION_STEPS, LEARNING_RATE, \
  NUM_TRAIN_EPOCHS, WARMUP_STEPS, OUTPUT_DIR


def create_trainer(model, tokenizer, dataset):
  """Creates the SFTTrainer with response template."""
  response_template_with_context = "<|assistant|>\n"

  trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=2048,
    dataset_num_proc=2,
    packing=False,
    response_template_with_context=response_template_with_context,

    args=TrainingArguments(
      per_device_train_batch_size=BATCH_SIZE,
      gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
      warmup_steps=WARMUP_STEPS,
      num_train_epochs=NUM_TRAIN_EPOCHS,
      learning_rate=LEARNING_RATE,
      fp16=not is_bfloat16_supported(),
      bf16=is_bfloat16_supported(),
      logging_steps=1,
      optim="adamw_8bit",
      weight_decay=0.01,
      lr_scheduler_type="linear",
      seed=3407,
      output_dir=OUTPUT_DIR,
      report_to="none",
      save_steps=99999,
      log_level="error",
    ),
  )
  return trainer