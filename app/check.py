"""Checks your key, model name and search setup. Run with: python -m app.check"""
from app import config
from app.llm import LLM
from app.retrieval import Retriever
from app.tools import TOOLS


def main():
    print("1/3 Search index (the first run downloads a small embedding model)...")
    hits = Retriever().search("how long do I have to return something")
    print("    top result:", hits[0].id)

    print("2/3 API key...")
    llm = LLM()
    models = llm.list_models()
    print(f"    key works, {len(models)} models available")

    print(f"3/3 Tool calling with {config.LLM_MODEL}...")
    try:
        reply = llm.chat([{"role": "user", "content": "Search the docs for: return window"}], TOOLS)
    except Exception as e:
        print("    FAILED:", e)
        print("    Set LLM_MODEL in .env to one of these:")
        for m in models:
            print("     -", m)
        raise SystemExit(1)
    calls = reply.choices[0].message.tool_calls
    print("    OK, the model called:", calls[0].function.name if calls else "nothing (try another model)")


if __name__ == "__main__":
    main()
