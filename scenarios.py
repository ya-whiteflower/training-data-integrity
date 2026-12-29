"""Условия опыта. Одни и те же записи и маски для всех методов внутри повтора."""

import numpy as np
from itertools import combinations
import struct, hashlib

DEMOS = {
    "1": (None, "Штатное функционирование"),
    "2": ("A1", "Подмена при получении данных"),
    "3": ("A2", "Подмена при предобработке"),
    "4": ("A3", "Подмена при формировании выборки"),
    "5": ("A4", "Подмена на входе модели"),
}
HISTORY = {
    "full": "Полная история",
    "no_A2": "Частичная история (без A2)",
    "none": "Без истории",
}


def design(ids: np.ndarray, seeds: dict, c: dict) -> tuple[dict, dict]:
    """Выбрать записи без повторений для каждой доли подмены и задать доступность истории."""
    rng = np.random.default_rng(seeds["scenario"])
    changes = {
        f: rng.choice(ids, round(len(ids) * f), replace=False)
        for f in c["change_fractions"]
    }
    m = np.ones((len(ids), 5), bool)
    masks = dict(
        full=m,
        no_A2=m.copy(),
        none=~m,
    )
    masks["no_A2"][:, 2] = False
    assert list(masks) == c["masks"]
    return changes, masks


def flip(labels: np.ndarray, positions: np.ndarray) -> None:
    """Инвертировать бинарные метки только в рабочей копии."""
    labels[positions] ^= 1


def checkpoint(labels: np.ndarray) -> np.ndarray:
    """Сохранить независимую копию на границе этапа."""
    return labels.copy()


def visible(ids: np.ndarray, log: np.ndarray, mask: np.ndarray) -> dict:
    """Убрать недоступные значения и пустые записи до передачи в A5."""
    return {
        int(i): {int(j): int(v[j]) for j in np.flatnonzero(m)}
        for i, v, m in zip(ids, log, mask)
        if m.any()
    }


def hashes(rows: dict):
    """SHA-256 общих групп. Кодировка ID и метки — 8 и 1 байт, big-endian."""
    for i, k in combinations(range(5), 2):
        group = sorted((r, v) for r, v in rows.items() if i in v and k in v)

        def digest(j):
            return (
                hashlib.sha256(
                    b"".join(struct.pack(">QB", int(r), int(v[j])) for r, v in group)
                ).hexdigest()
                if group
                else None
            )

        yield i, k, len(group), digest(i), digest(k)
