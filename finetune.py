import os
import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# ── performance flags ─────────────────────────────────────────────────────────
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ── config ────────────────────────────────────────────────────────────────────
MODEL_NAME = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"

DATA_FILE = r"D:\Chat-Model\training\training_v2.jsonl"

OUTPUT_DIR = r"D:\Chat-Model\model\qwen_checkpoints"
FINAL_DIR  = r"D:\Chat-Model\model\qwen_final"

MAX_SEQ_LEN  = 1024
LOAD_IN_4BIT = True

TEST_RUN     = False   # True = 10-step test run
                       # False = full training

# ── load model ────────────────────────────────────────────────────────────────
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name     = MODEL_NAME,
    max_seq_length = MAX_SEQ_LEN,
    load_in_4bit   = LOAD_IN_4BIT,
    dtype          = None,
)

# important for gradient checkpointing
model.config.use_cache = False

# ── tokenizer setup ───────────────────────────────────────────────────────────
tokenizer.pad_token    = tokenizer.eos_token
tokenizer.padding_side = "right"

# ── LoRA adapters ─────────────────────────────────────────────────────────────
model = FastLanguageModel.get_peft_model(
    model,
    r                          = 16,
    target_modules             = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_alpha                 = 16,
    lora_dropout               = 0,
    bias                       = "none",
    use_gradient_checkpointing = "unsloth",
    random_state               = 42,
)

# safer checkpointing on Windows
model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={"use_reentrant": False}
)

# ── load dataset ──────────────────────────────────────────────────────────────
dataset = load_dataset(
    "json",
    data_files=DATA_FILE,
    split="train",
)

# ── format dataset into chat template ────────────────────────────────────────
def format_sample(sample):
    turns = sample["conversations"]

    messages = []

    for t in turns:
        role = "user" if t["from"] == "human" else "assistant"

        messages.append({
            "role": role,
            "content": t["value"],
        })

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    tokens = tokenizer(
    text,
    truncation=True,
    max_length=MAX_SEQ_LEN-16,
    )

    decoded = tokenizer.decode(tokens["input_ids"])

    return {"text": decoded}

dataset = dataset.map(format_sample)

# remove unused columns
dataset = dataset.remove_columns(
    [col for col in dataset.column_names if col != "text"]
)

# ── sanity checks ─────────────────────────────────────────────────────────────
print("\n=== SAMPLE CHECK ===\n")
print(dataset[0]["text"])
print("\n====================\n")

sample_count = min(1000, len(dataset))

lengths = [
    len(x["text"])
    for x in dataset.select(range(sample_count))
]

print(f"Avg chars: {sum(lengths)/len(lengths):.1f}")
print(f"Max chars: {max(lengths)}")
print(f"Dataset ready: {len(dataset)} samples")
print(f"MAX_SEQ_LEN = {MAX_SEQ_LEN}")
print(f"MODEL = {MODEL_NAME}")

# ── training args ─────────────────────────────────────────────────────────────
args = TrainingArguments(
    output_dir                  = OUTPUT_DIR,

    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 8,

    warmup_steps                = 100,

    num_train_epochs            = 1,

    max_steps                   = 10 if TEST_RUN else -1,

    learning_rate               = 2e-4,

    fp16                        = not torch.cuda.is_bf16_supported(),
    bf16                        = torch.cuda.is_bf16_supported(),

    logging_steps               = 1 if TEST_RUN else 50,

    save_steps                  = 200,
    save_total_limit            = 2,

    optim                       = "adamw_8bit",

    weight_decay                = 0.01,
    lr_scheduler_type           = "cosine",

    seed                        = 42,

    report_to                   = "none",
)

# ── trainer ───────────────────────────────────────────────────────────────────
trainer = SFTTrainer(
    model              = model,
    tokenizer          = tokenizer,

    train_dataset      = dataset,

    dataset_text_field = "text",

    max_seq_length     = MAX_SEQ_LEN,

    packing            = False,

    args               = args,
)

# ── train ─────────────────────────────────────────────────────────────────────
mode = "TEST RUN (10 steps)" if TEST_RUN else "FULL TRAINING"

print(f"\nStarting {mode}...\n")

trainer.train(resume_from_checkpoint=True)
# trainer.train()

# ── save model ────────────────────────────────────────────────────────────────
if not TEST_RUN:

    os.makedirs(FINAL_DIR, exist_ok=True)

    model.save_pretrained(FINAL_DIR)
    tokenizer.save_pretrained(FINAL_DIR)

    print(f"\nModel saved to:\n{FINAL_DIR}")

else:
    print("\nTest run complete.")
    print("Set TEST_RUN = False for full training.")