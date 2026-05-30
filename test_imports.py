"""Testa diferentes import paths para RecursiveCharacterTextSplitter."""
paths = [
    "langchain_text_splitters",
    "langchain_core.text_splitters", 
    "langchain.text_splitter",
]
for path in paths:
    try:
        mod = __import__(path, fromlist=["RecursiveCharacterTextSplitter"])
        cls = getattr(mod, "RecursiveCharacterTextSplitter")
        print(f"OK: from {path} import RecursiveCharacterTextSplitter")
        break
    except (ImportError, AttributeError) as e:
        print(f"FAIL: {path} -> {e}")
