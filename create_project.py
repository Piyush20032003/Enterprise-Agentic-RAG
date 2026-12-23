from pathlib import Path

## Current working directory
root = Path(".")

## Folder to create

folders = [
    "app/api",
    "app/core",
    "app/rag",
    "app/services",
    "data",
    "templates",
    "static",
    "uplaods",
    "tests"
]

files = [
    "app/main.py",
    "ingest_sample_kb.py",
    "run.py",
    ".env"
]

# for folder
for folder in folders:
    (root/folder).mkdir(parents=True, exist_ok=True)

# for file
for file in files:
    (root/file).touch(exist_ok=True)

print("Project structure created sucessfully")