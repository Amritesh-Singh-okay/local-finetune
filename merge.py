import glob
from datetime import datetime
import json

files_path = glob.glob(r"D:\Chat-Model\parsed_data\*.json")

merged = []
for file in files_path:
    with open(file,"r", encoding="utf-8") as f:
        data = json.load(f)
    
    merged+=data

for msg in merged:
    try:
        dt = datetime.strptime(msg["datetime"], '%m/%d/%y %I:%M %p')
    except ValueError:
        dt = datetime.strptime(msg["datetime"], '%Y-%m-%d %H:%M:%S')
    msg["datetime"] = dt.strftime('%Y-%m-%d %H:%M:%S')

merged.sort(key=lambda x: x["datetime"])

print(f"Final count = {len(merged)} ")

with open(r'D:\Chat-Model\merged\merged.json','w',encoding='utf-8') as file:
    json.dump(merged,file,ensure_ascii=False, indent=2)
print("Saved to merged.json")