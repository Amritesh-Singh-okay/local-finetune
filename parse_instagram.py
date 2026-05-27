import json
import glob
from datetime import datetime
import re

file_path = glob.glob(r"D:\Chat-Model\data\instagram\*.json")

def fix_encoding(text):
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeDecodeError, UnicodeEncodeError):
        return text

all_messages = []

for file in file_path:
    with open(file,"r", encoding="utf-8") as f:
        data = json.load(f)
    
    messages = data.get("messages", [])

    for msg in messages:
        sender = "Krishna" if msg["sender_name"] == "Krishna" else "Siya"
        dt = datetime.fromtimestamp(msg["timestamp_ms"] / 1000)

        # print(msg)
        if "content" in msg:
            content = msg["content"]

            if content == "Liked a message":
                continue
            if content.startswith("Reacted ") and "to your message" in content:
                continue
            if content.endswith("sent an attachment."):
                text = "[shared reel]"
            else:
                text = fix_encoding(content)
                text = re.sub(r'\n{3,}', '\n\n', text)
                text = text.strip()
        elif "photos" in msg:
            text = "[photo]"
        else:
            continue
        
        all_messages.append({
            "datetime": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "Sender": sender,
            "text": text
        })

all_messages = [msg for msg in all_messages if msg["text"] not in ("[photo]", "[shared reel]")]

all_messages.sort(key=lambda x: x["datetime"])


print(f"Parsed {len(all_messages)} Instagram messages")


with open(r'D:\Chat-Model\parsed_data\messages_instagram.json','w',encoding='utf-8') as file:
    json.dump(all_messages,file,ensure_ascii=False, indent=2)
print("Saved to messages_instagram.json")