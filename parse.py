import re
import json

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

list1 = parse_whatsapp(r"D:\Chat-Model\data\Whatsapp\WhatsApp Chat with Shishimaru.txt")
list2 = parse_whatsapp(r"D:\Chat-Model\data\Whatsapp\WhatsApp Chat with BING BONG.txt")
list3 = parse_whatsapp(r"D:\Chat-Model\data\Whatsapp\WhatsApp Chat with Bitch.txt")

all_messages = list1 + list2 + list3
all_messages = [m for m in all_messages if 'This message was deleted' not in m['text']]


