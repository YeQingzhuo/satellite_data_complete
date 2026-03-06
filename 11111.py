import re
from pathlib import Path

# 
pattern = re.compile(r'[\u4e00-\u9fff]')

#  .py 
for file in Path(".").rglob("*.py"):
    text = file.read_text(encoding="utf-8", errors="ignore")
    
    # 
    new_text = pattern.sub("", text)
    
    # 
    file.write_text(new_text, encoding="utf-8")
    
    print(f"Processed: {file}")