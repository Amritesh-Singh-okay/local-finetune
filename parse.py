import re
import json
import glob


MY_NAME = "Amritesh Singh"

def parse_whatsapp(filepath):
    messages = []
    pattern = r'^(\d{1,2}/\d{1,2}/\d{2}), (\d{1,2}:\d{2}\s?[AP]M) - ([^:]+): (.+)$'
    with open(filepath, 'r', encoding='utf-8') as file:
        for line in file:
            line = line.strip()
            match = re.match(pattern,line)
            if match:
                date , time , sender , text = match.groups()
                messages.append({
                    "datetime": f"{date} {time}".replace('\u202f', ' '),
                    "Sender": "Krishna" if sender == MY_NAME else "Siya",
                    "text": text.replace('<Media omitted>', '[media]')
                })
    return messages

all_messages = []

files = glob.glob(r"D:\Chat-Model\data\Whatsapp\*.txt")

for file in files:
    all_messages+=parse_whatsapp(file) 

all_messages = [m for m in all_messages if 'This message was deleted' not in m['text']]

print(f"Total messages: {len(all_messages)}")


