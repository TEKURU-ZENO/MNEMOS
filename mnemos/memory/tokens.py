"""One fixed tokenizer for every storage and reading limit."""
from functools import lru_cache

import tiktoken


@lru_cache(maxsize=1)
def _encoding():
    return tiktoken.get_encoding("o200k_base")


@lru_cache(maxsize=200_000)
def count_tokens(text: str) -> int:
    # disallowed_special=() counts strings like "<|endoftext|>" as plain text.
    return len(_encoding().encode(text, disallowed_special=()))
