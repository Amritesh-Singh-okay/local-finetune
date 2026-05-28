import json
from datetime import datetime, timedelta

INPUT_FILE  = r"D:\Chat-Model\merged\merged.json"
OUTPUT_FILE = r"D:\Chat-Model\training\training.jsonl"

SESSION_GAP_HOURS = 4   
WINDOW_SIZE       = 6   
STEP              = 3  
MAX_CHARS         = 800 


with open(INPUT_FILE, "r", encoding="utf-8") as f:
    raw = json.load(f)


messages = [m for m in raw if "Sender" in m and "datetime" in m and "text" in m]

dropped = len(raw) - len(messages)
print(f"Loaded {len(messages)} messages ({dropped} malformed dropped)")

print(f"Loaded {len(messages)} messages")


sessions = []
current  = [messages[0]]

for msg in messages[1:]:
    prev_dt = datetime.strptime(current[-1]["datetime"], "%Y-%m-%d %H:%M:%S")
    curr_dt = datetime.strptime(msg["datetime"],         "%Y-%m-%d %H:%M:%S")
    if curr_dt - prev_dt > timedelta(hours=SESSION_GAP_HOURS):
        sessions.append(current)
        current = [msg]
    else:
        current.append(msg)

sessions.append(current)
print(f"Split into {len(sessions)} sessions")


samples = []

for session in sessions:
    if len(session) < WINDOW_SIZE:
        continue                         

    for i in range(0, len(session) - WINDOW_SIZE + 1, STEP):
        window = session[i : i + WINDOW_SIZE]

      
        if not any(m["Sender"] == "Krishna" for m in window):
            continue

        total_chars = sum(len(m["text"]) for m in window)
        if total_chars > MAX_CHARS:
            continue


        turns = []
        for m in window:
            role = "gpt" if m["Sender"] == "Krishna" else "human"
            turns.append({"from": role, "value": m["text"]})

        samples.append({"conversations": turns})

print(f"Generated {len(samples)} training samples")

import os
os.makedirs(r"D:\Chat-Model\training", exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for sample in samples:
        f.write(json.dumps(sample, ensure_ascii=False) + "\n")

print(f"Saved to {OUTPUT_FILE}")