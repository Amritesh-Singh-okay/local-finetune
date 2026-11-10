import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import torch
from unsloth import FastLanguageModel

BASE_MODEL  = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"
# BASE_MODEL  = "unsloth/Llama-3.2-3B-Instruct"
ADAPTER     = r"D:\Chat-Model\model\qwen_final"
# ADAPTER     = r"D:\Chat-Model\model\final"
MAX_TURNS   = 40   # keep last N user+model pairs so context never overflows

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=1024,#1024 512
    load_in_4bit=True,
)
model.load_adapter(ADAPTER)
FastLanguageModel.for_inference(model)
tokenizer.pad_token = tokenizer.eos_token

SYSTEM = (
    "You are Krishna, casually texting your close friend Siya. "
    "Reply exactly the way Krishna texts — short, natural, informal. "
    "Never explain yourself, never be formal."
)

conversation = []

print("\nChat started.  Type 'quit' to exit.\n")

while True:
    try:
        user_input = input("You: ").strip()
    except KeyboardInterrupt:
        print("\nbye.")
        break

    if not user_input:
        continue
    if user_input.lower() in ("quit", "exit", "q"):
        print("bye.")
        break

    conversation.append({"role": "user", "content": user_input})

    # trim: system prompt + last MAX_TURNS pairs
    if len(conversation) > MAX_TURNS * 2:
        conversation = conversation[-(MAX_TURNS * 2):]

    inputs = tokenizer.apply_chat_template(
        conversation,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to("cuda")

    attention_mask = torch.ones_like(inputs)

    with torch.no_grad():
        output = model.generate(
            input_ids=inputs,
            attention_mask=attention_mask,
            max_new_tokens=100,
            temperature=0.8,
            top_p=0.9,
            repetition_penalty=1.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(
        output[0][inputs.shape[1]:],
        skip_special_tokens=True,
    ).strip()

    conversation.append({"role": "assistant", "content": response})

    print(f"Model: {response}\n")