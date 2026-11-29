"""轻量确定性向量化（可选案例记忆检索用，不依赖外部 embedding 服务）。

用 hashing trick 把文本映射到固定维度并 L2 归一化：离线、可复现、无网络依赖。
"""

from __future__ import annotations

import hashlib
import math
import re

DIM = 64
_TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+")


def _tokens(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    # 中文按 2-gram 补充，避免整句一个 token
    grams = [text[i : i + 2] for i in range(len(text) - 1)] if re.search(r"[\u4e00-\u9fff]", text) else []
    return tokens + grams


def embed_text(text: str) -> list[float]:
    vector = [0.0] * DIM
    for token in _tokens(text):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % DIM
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    return sum(a * b for a, b in zip(left, right))
