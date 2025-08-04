# Dataset
DATASET_PATH = "dataset.json"

# Model
MODEL_NAME = "unsloth/Phi-3-mini-4k-instruct"
MAX_SEQ_LENGTH = 2048
LOAD_IN_4BIT = True
DTYPE = None

# LoRA
LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.0
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

# Training
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8
LEARNING_RATE = 5e-5
NUM_TRAIN_EPOCHS = 2
WARMUP_STEPS = 5

# System
USE_GRADIENT_CHECKPOINTING = "unsloth"

# Output
OUTPUT_DIR = "outputs"
SAVE_MODEL_TO = "final_model"