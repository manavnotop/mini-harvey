from src import config
from src.data import load_dataset, apply_chat_template
from src.model import load_model_and_tokenizer, apply_lora_adapters
from src.trainer import create_trainer
from src.inference import test_model, save_model

def main():
  print("🚀 Starting fine-tuning pipeline...")

  # 1. Load dataset
  dataset = load_dataset(config.DATASET_PATH)

  # 2. Load model & tokenizer
  model, tokenizer = load_model_and_tokenizer()

  # 3. Apply LoRA
  model = apply_lora_adapters(model)

  # 4. Format dataset
  print("Formatting dataset with chat template...")
  dataset = dataset.map(
    lambda x: apply_chat_template(x, tokenizer),
    batched=True,
    num_proc=2,
  )

  # 5. Create trainer
  trainer = create_trainer(model, tokenizer, dataset)

  # 6. Train
  print("Starting training...")
  trainer.train()

  # 7. Test
  test_model(model, tokenizer)

  # 8. Save
  save_model(model, tokenizer)

  print("Pipeline complete!")


if __name__ == "__main__":
  main()