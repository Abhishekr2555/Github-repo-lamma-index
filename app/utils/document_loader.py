from pathlib import Path
from llama_index.core import SimpleDirectoryReader

def load_documents(base_path, file_extensions=None):
    reader = SimpleDirectoryReader(str(base_path), recursive=True)
    documents = reader.load_data()

    if file_extensions:
        allowed = {ext if ext.startswith('.') else f".{ext}" for ext in file_extensions}
        filtered = []
        for d in documents:
            path = d.extra_info.get("file_path") or d.extra_info.get("source")
            if path:
                ext = Path(path).suffix.lower()
                if ext in allowed:
                    filtered.append(d)
            else:
                filtered.append(d)
        documents = filtered
        print(f"Filtered documents to {len(documents)} based on extensions {allowed}")
    return documents

