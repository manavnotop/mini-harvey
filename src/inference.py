from .config import SAVE_MODEL_TO

def test_model(model, tokenizer):
  """Test function to generate responses."""
  model = FastLanguageModel.for_inference(model)

  def respond(instruction, input_text=""):
    full_content = f"{instruction}\n{input_text}".strip() if input_text.strip() else instruction
    messages = [{"role": "user", "content": full_content}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt], return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")

    outputs = model.generate(
      **inputs,
      max_new_tokens=150,
      use_cache=True,
      temperature=0.7,
      do_sample=True,
      top_p=0.9,
      repetition_penalty=1.2,
    )
    full_response = tokenizer.batch_decode(outputs, skip_special_tokens=False)[0]

    if "<|assistant|>" in full_response:
      reply = full_response.split("<|assistant|>")[1].replace("<|end|>", "").strip()
    else:
      reply = full_response
    return reply

  print("\n" + "="*60)
  print("TESTING MODEL")
  print("="*60)

  test_cases = [
    ("How can I make people take me seriously at work?", "I'm 23 and new to the job."),
    ("How do I deal with people undermining me?", ""),
    ("What’s the best way to negotiate a salary?", ""),
    ("How can I become more confident socially?", ""),
  ]

  for instruction, inp in test_cases:
    print("Q:", instruction)
    if inp: print("Input:", inp)
    print("A:", respond(instruction, inp))
    print("-" * 50)

  return model


def save_model(model, tokenizer, save_path=SAVE_MODEL_TO):
  """Saves the merged model."""
  print(f"Saving merged model to {save_path}...")
  model.save_pretrained_merged(save_path, tokenizer, save_method="merged_16bit")
  print(f"Model saved to {save_path}")