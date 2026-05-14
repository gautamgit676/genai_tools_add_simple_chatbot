from pathlib import Path

for i in range(1, 5):
    Path(f"chat{i}").mkdir(exist_ok=True)