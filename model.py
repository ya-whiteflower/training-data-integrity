"""Подготовка выборки и обучение нейронной сети на CPU."""

import json, numpy as np
import torch
from torch import nn
from pathlib import Path
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from scenarios import design, flip
from scenarios import checkpoint

groups = ["reference", "calibration", "evaluation"]


def config(mode: str) -> dict:
    """Параметры pilot заданы в JSON. Smoke сокращает число повторов и эпох."""
    c = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    small = c.pop("smoke")
    if mode == "smoke":
        c.update(small)
    elif mode != "pilot":
        raise ValueError(mode)
    return dict(c, mode=mode)


def prepare(c: dict, g: str, r: int) -> tuple:
    """Создать данные и зафиксировать идентификаторы обучающих записей до любых изменений меток."""
    base = c["base_seed"] + 10000000 * groups.index(g) + 10 * r
    seeds = dict(
        zip(
            [
                "data",
                "split",
                "scenario",
                "mask",
                "model",
                "order",
                "key",
                "sparse_mask",
            ],
            range(base, base + 8),
        )
    )
    X, y = make_classification(**c["generator"], random_state=seeds["data"])
    ids, test = train_test_split(
        np.arange(len(y)),
        train_size=c["training_size"],
        random_state=seeds["split"],
        stratify=y,
    )
    changes, masks = design(ids, seeds, c)
    return X, y, ids, test, changes, masks, seeds


def stages(data: tuple, stage: str | None = None, f: float = 0) -> tuple:
    """Воспроизвести один сценарий. Столбцы журнала соответствуют D0, A1–A4."""
    X, y, ids, test, changes, _, _ = data
    labels = y.copy()
    log = [checkpoint(labels[ids])]

    def register(point: str):
        if stage == point:
            flip(labels, changes[f])
        log.append(checkpoint(labels[ids]))

    register("A1")
    X = StandardScaler().fit(X[ids]).transform(X)
    register("A2")
    train = X[ids].astype("float32")
    holdout = X[test], labels[test]
    register("A3")

    # A4 фиксируем непосредственно по меткам, передаваемым модели.
    actual = labels[ids].copy()
    if stage == "A4":
        flip(actual, np.isin(ids, changes[f]))
    log.append(checkpoint(actual))
    return (train, actual, ids), np.column_stack(log), holdout


def setup(c: dict) -> None:
    torch.set_num_threads(c["threads"])
    torch.use_deterministic_algorithms(True)


def key(inputs, c, seeds):
    """Полное состояние для безопасного повторного использования обучения."""
    return tuple((a.shape, a.dtype.str, a.tobytes()) for a in inputs) + (
        str(c),
        seeds["model"],
        seeds["order"],
    )


def measurements(z, y):
    j = torch.arange(len(y))
    return torch.stack(
        [
            z.softmax(1)[j, y],
            nn.functional.cross_entropy(z, y, reduction="none"),
            z[j, y] - z[j, 1 - y],
        ],
        1,
    ).numpy()


def fit(
    inputs: tuple, c: dict, seeds: dict, collect: bool = True, progress=None
) -> dict | None:
    """Обучить новую MLP и измерить каждый пример после каждой эпохи."""
    X, y, ids = inputs
    X = torch.from_numpy(X)
    y = torch.from_numpy(y).long()
    torch.manual_seed(seeds["model"])
    rng = torch.Generator().manual_seed(seeds["order"])
    a, b = c["hidden"]
    model = nn.Sequential(
        nn.Linear(X.shape[1], a), nn.ReLU(), nn.Linear(a, b), nn.ReLU(), nn.Linear(b, 2)
    )
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"])
    loss = nn.CrossEntropyLoss()
    zs = []
    stats = []
    for epoch in range(c["epochs"]):
        model.train()
        for batch in torch.randperm(len(y), generator=rng).split(c["batch_size"]):
            opt.zero_grad()
            loss(model(X[batch]), y[batch]).backward()
            opt.step()
        if collect:
            model.eval()
            with torch.no_grad():
                z = model(X)
                zs.append(z.numpy())
                stats.append(measurements(z, y))
                if progress is not None:
                    progress(epoch + 1, float(stats[-1][:, 1].mean()))
    if not collect:
        return
    assert (
        len(np.unique(ids)) == len(ids) == c["training_size"]
        and len(stats) == c["epochs"]
    )
    p, ce, margin = np.stack(stats).transpose(2, 0, 1)
    return dict(
        ids=ids,
        epoch=np.arange(1, len(stats) + 1),
        p=p,
        ce=ce,
        margin=margin,
        z=np.stack(zs),
    )


def features(raw: dict, w: int) -> dict:
    """Средние характеристики за первые w эпох в исходном порядке ID."""
    p = raw["p"][:w]
    if len(p) != w:
        raise ValueError("нет полного окна")
    return dict(
        ids=raw["ids"],
        confidence=p.mean(0),
        std=p.std(0),
        loss=raw["ce"][:w].mean(0),
        aum_proxy=raw["margin"][:w].mean(0),
    )
