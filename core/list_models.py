"""Print the models your API key can use:   python -m core.list_models"""
import os

from .llm import LLM


def main():
    os.environ.setdefault("LLM_MODEL", "unused")
    llm = LLM()
    print(f"Models available at {llm.client.base_url}:")
    for m in sorted(x.id for x in llm.client.models.list()):
        print("  ", m)


if __name__ == "__main__":
    main()
