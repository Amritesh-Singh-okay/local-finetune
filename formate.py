import json
import os
from datetime import datetime, timedelta


INPUT_FILE = r"D:\Chat-Model\merged\merged.json"
OUTPUT_FILE = r"D:\Chat-Model\training\training_v2.jsonl"


SESSION_GAP_HOURS = 4
#i could lower the window so shorter convos stay
WINDOW_SIZE = 30
#how much window moves each time
STEP = 10
MAX_CHARS = 99999

TARGET_PERSON = "Krishna"


with open(INPUT_FILE, "r", encoding="utf-8") as f:
    raw = json.load(f)

#remove broken msgs
messages = [
    m for m in raw
    if "Sender" in m
    and "datetime" in m
    and "text" in m
]

print(f"Loaded {len(messages)} messages")

sessions = []

#start first session
current = [messages[0]]

for msg in messages[1:]:

    prev_dt = datetime.strptime(current[-1]["datetime"],"%Y-%m-%d %H:%M:%S")

    curr_dt = datetime.strptime(msg["datetime"],"%Y-%m-%d %H:%M:%S")

    if curr_dt - prev_dt > timedelta(hours=SESSION_GAP_HOURS):
        sessions.append(current)
        current = [msg]
    else:
        current.append(msg)

sessions.append(current)

print(f"Split into {len(sessions)} sessions")


def merge_consecutive(session):

    merged = []

    for msg in session:

        text = str(msg["text"]).strip()

        if not text:
            continue

        if not merged:

            merged.append({
                "Sender": msg["Sender"],
                "datetime": msg["datetime"],
                "text": text,
            })

            continue

        if merged[-1]["Sender"] == msg["Sender"]:

            merged[-1]["text"] += "\n" + text

        else:

            merged.append({
                "Sender": msg["Sender"],
                "datetime": msg["datetime"],
                "text": text,
            })

    return merged


merged_sessions = []

for session in sessions:
    merged_sessions.append(
        merge_consecutive(session)
    )


print("Merged consecutive messages")


samples = []

for session in merged_sessions:

    if len(session) < WINDOW_SIZE:
        continue

    for i in range(0,len(session) - WINDOW_SIZE + 1,STEP):

        window = session[i:i + WINDOW_SIZE]

        if not any(msg["Sender"] == TARGET_PERSON for msg in window):
            continue

        total_chars = sum(
            len(msg["text"])
            for msg in window
        )

        if total_chars > MAX_CHARS:
            continue

        conversations = []

        for msg in window:

            role = ("gpt" if msg["Sender"] == TARGET_PERSON else "human")

            conversations.append({
                "from": role,
                "value": msg["text"]
            })

        samples.append({
            "conversations": conversations
        })

print(f"Generated {len(samples)} samples")


os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

with open(OUTPUT_FILE,"w",encoding="utf-8") as f:

    for sample in samples:
        f.write(
            json.dumps(sample,ensure_ascii=False) + "\n"
        )