"""A5. Обнаружение и локализация. Эталон сценария в модуль не поступает."""

from itertools import pairwise
import numpy as np


def answer(d, c, reason, **e):
    return dict(
        detected=int(d),
        candidate_stages=sorted(set(c)) if d else [],
        reason=reason,
        evidence=e,
    )


def localize(diff: list, n: int, total: int) -> dict:
    """Каждое расхождение i → k задаёт этапы (i, k]. Пересечь все интервалы."""
    candidates = set(range(1, 5))
    for before, after, *_ in diff:
        candidates.intersection_update(range(before + 1, after + 1))
    if not diff:
        reason = "нет расхождений"
    elif candidates:
        reason = "расхождение меток"
    else:
        reason = "наблюдения противоречат модели одного вмешательства"
    return answer(
        bool(diff),
        [f"A{stage}" for stage in candidates],
        reason,
        available=n,
        unavailable=total - n,
        mismatches=len(diff),
        bounds=diff,
    )


def hash_control(pairs, adjacent: bool = False) -> dict:
    """H. Сравнить хеши только при наличии общей группы."""
    valid = [
        (i, k, x, y)
        for i, k, n, x, y in pairs
        if n and x and y and (not adjacent or k == i + 1)
    ]
    return localize(
        [(i, k) for i, k, x, y in valid if x != y], len(valid), 4 if adjacent else 10
    )


def analyze_history(rows: dict, size: int = 800) -> dict:
    """P. Сравнить последовательные доступные метки каждой записи."""
    diff = []
    n = 0
    for record_id, history in rows.items():
        for i, k in pairwise(sorted(history)):
            n += 1
            if history[i] != history[k]:
                diff.append((i, k, record_id, history[i], history[k]))
    return localize(diff, n, 4 * size)


def score(feat, f0, n):
    """Относительная оценка s = 1 − F0 с учётом равных значений."""
    if (
        feat is None
        or "aum_proxy" not in feat
        or "ids" not in feat
        or len(np.unique(feat["ids"])) != n
        or len(feat["ids"]) != n
        or np.shape(feat["aum_proxy"]) != (n,)
        or not np.isfinite(feat["aum_proxy"]).all()
        or not len(f0)
    ):
        raise ValueError("ошибка входа динамики")
    return 1 - np.searchsorted(f0, feat["aum_proxy"], side="right") / len(f0)


def burden(feat, f0, c):
    """Доля подозрительных записей среди всех обучающих ID."""
    return float(np.mean(score(feat, f0, c["training_size"]) >= c["record_threshold"]))


def training_alarm(B: float, tau: float, window: int) -> dict:
    """T. Равенство порогу не вызывает тревогу."""
    if B is None or not 0 <= B <= 1:
        raise ValueError("ошибка входа динамики")
    return answer(
        B > tau,
        [],
        "аномалия без сведений об этапе" if B > tau else "порог не превышен",
        B=B,
        tau=tau,
        window=window,
    )


def combine(p: dict, t: dict) -> dict:
    """J. Объединить тревоги, сохранив множество этапов P."""
    a, b = p["detected"], t["detected"]
    reason = ["нет тревоги", "только обучение", "только история", "оба источника"][
        2 * a + b
    ]
    if a and not p["candidate_stages"]:
        reason += ": " + p["reason"]
    return answer(
        a or b,
        p["candidate_stages"],
        reason,
        history=p["evidence"],
        training=t["evidence"],
    )


def decide(h: dict, p: dict, B: dict, settings: dict) -> dict:
    """Сформировать четыре решения до сопоставления с эталоном."""

    def alarm(method):
        s = settings[method]
        return training_alarm(B[str(s["window"])], **s)

    return dict(H=h, P=p, T=alarm("T"), J=combine(p, alarm("J")))
