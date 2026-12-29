"""Управление серией. Настройка, независимая оценка, сохранение и продолжение."""

import gzip, json, hashlib, platform, sys
from pathlib import Path
from importlib.metadata import version
import numpy as np
from model import config, prepare, stages, groups
from scenarios import visible, hashes
from model import setup, fit, key, features
from detection import hash_control, analyze_history, burden, decide
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from scenarios import HISTORY


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pack(path, obj):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def unpack(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def tune(rows, c, path):
    """Выбор окна и порога с ограничением FPR для каждого режима истории."""
    v = np.array([bool(x["stage"]) for x in rows])
    mask = np.array([x["mask"] for x in rows])
    p = np.array([x["detected"] for x in rows], bool)
    exact = np.mean([x["candidate_stages"] == [x["stage"]] for x in rows if x["stage"]])
    grid = np.arange(c["training_size"] + 1) / c["training_size"]
    tables = []
    best = {}
    for method in ["T", "J"]:
        for w in c["windows"]:
            B = np.array([x["B"][str(w)] for x in rows])
            alarms = (B[None, :] > grid[:, None]) | ((method == "J") & p)
            rates = {m: alarms[:, (~v) & (mask == m)].mean(1) for m in c["masks"]}
            tables.append(
                pd.DataFrame(
                    dict(
                        method=method,
                        window=w,
                        tau=grid,
                        Q_DL=exact if method == "J" else 0,
                        Recall=alarms[:, v].mean(1),
                        FPR=np.mean(list(rates.values()), 0),
                        valid=np.max(list(rates.values()), 0) <= c["target_fpr"],
                        **rates,
                    )
                )
            )
    df = pd.concat(tables)
    df.to_csv(path, index=False)
    for method in ["T", "J"]:
        ok = df[(df.method == method) & df.valid].sort_values(
            ["Q_DL", "Recall", "FPR", "window", "tau"],
            ascending=[False, False, True, True, True],
        )
        if ok.empty:
            raise ValueError("Нет допустимой настройки " + method)
        best[method] = dict(window=int(ok.iloc[0].window), tau=float(ok.iloc[0].tau))
    return best


def repeat(path, c, g, r, F, settings):
    """Один независимый повтор с парными сценариями, журналами и решениями."""
    data = prepare(c, g, r)
    _, _, ids, _, changes, masks, seeds = data
    rng = np.random.default_rng(seeds["key"])
    scenarios = [(None, 0)]
    if g != "reference":
        scenarios += [(a, f) for a in c["stages"] for f in changes]
    rng.shuffle(scenarios)
    cache = {}
    truth = {}
    obs = {}
    records = []
    logs = {}
    for stage, f in scenarios:
        uid = rng.bytes(12).hex()
        inputs, log, _ = stages(data, stage, f)
        k = key(inputs, c, seeds)
        if k not in cache:
            raw = fit(inputs, c, seeds)
            name = rng.bytes(12).hex() + ".npz"
            feats = {str(w): features(raw, w) for w in c["windows"]}
            np.savez_compressed(
                path / name,
                **raw,
                **{
                    w + "_" + a: v
                    for w, d in feats.items()
                    for a, v in d.items()
                    if a != "ids"
                },
            )
            cache[k] = (
                name,
                {w: burden(d, F[w], c) for w, d in feats.items()} if F else {},
            )
        name, B = cache[k]
        logs[uid] = log
        truth[uid] = dict(
            stage=stage, fraction=f, changed=changes[f].tolist() if f else []
        )
        obs[uid] = name
        if g == "reference":
            continue
        for m, mask in masks.items():
            rows = visible(ids, log, mask)
            pairs = list(hashes(rows))
            h, p = hash_control(pairs), analyze_history(rows, len(ids))
            assert (h["detected"], h["candidate_stages"]) == (
                p["detected"],
                p["candidate_stages"],
            )
            info = dict(
                uid=uid,
                repeat_id=r,
                mask=m,
                points=int(mask.any(0).sum()),
                available_cells=int(mask.sum()),
                availability=float(mask.mean()),
                pairs=h["evidence"]["available"],
                common_sizes=[a[2] for a in pairs],
            )
            if g == "calibration":
                records.append(dict(**info, method="P", **p, B=B))
            else:
                answers = decide(h, p, B, settings)
                assert (
                    answers["J"]["candidate_stages"] == p["candidate_stages"]
                    and answers["J"]["detected"] >= p["detected"]
                )
                for method, d in answers.items():
                    records.append(
                        dict(**info, method=method, **d, **settings.get(method, {}))
                    )
    np.savez_compressed(path / "history.npz", ids=ids, **masks, **logs)
    pack(path / "decisions.json.gz", records)
    save(path / "truth.json", truth)
    save(path / "done.json", dict(seeds=seeds, files=obs, trainings=len(cache)))


def joined(path):
    truth = read(path / "truth.json")
    return [dict(**x, **truth[x["uid"]]) for x in unpack(path / "decisions.json.gz")]


def run(mode="smoke", root="results", plots=True, limit=None):
    """Последовательно построить F0, настроить параметры и оценить решения."""
    c = config(mode)
    setup(c)
    versions = {
        lib: version(lib)
        for lib in [
            "numpy",
            "torch",
            "scikit-learn",
            "pandas",
            "matplotlib",
            "scipy",
        ]
    }
    code = hashlib.sha256(
        b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))
    ).hexdigest()
    meta = dict(
        config=c,
        python=sys.version,
        versions=versions,
        device="cpu",
        platform=platform.platform(),
        code=code,
    )
    dest = Path(root) / mode
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dest / "manifest.json"
    if manifest.exists() and read(manifest) != meta:
        raise ValueError(
            "Изменились условия. Переименуйте папку results и повторите запуск."
        )
    save(manifest, meta)
    F = {}
    settings = {}
    total = 0
    if mode == "smoke":
        print("smoke — проверка программы, не оценка эффективности")
    for g in groups:
        paths = []
        for r in range(c[g + "_repeats"]):
            path = dest / g / str(r)
            paths.append(path)
            if not (path / "done.json").exists():
                tmp = path.with_name(str(r) + ".partial")
                tmp.mkdir(parents=True, exist_ok=True)
                repeat(tmp, c, g, r, F, settings)
                tmp.rename(path)
            total += read(path / "done.json")["trainings"]
            label = {
                "reference": "1/3  Эталон",
                "calibration": "2/3  Настройка",
                "evaluation": "3/3  Оценка",
            }[g]
            print(
                label,
                f"{r+1}/{c[g+'_repeats']}",
                flush=True,
            )
            if limit and total >= limit:
                return dest
        if g == "reference":
            fp = dest / "F0.npz"
            if not fp.exists():
                arrays = []
                for p in paths:
                    with np.load(
                        p / next(iter(read(p / "done.json")["files"].values()))
                    ) as raw:
                        arrays.append(
                            {str(w): raw[str(w) + "_aum_proxy"] for w in c["windows"]}
                        )
                with open(dest / "F0.tmp", "wb") as out:
                    np.savez_compressed(
                        out,
                        **{
                            w: np.sort(np.concatenate([a[w] for a in arrays]))
                            for w in arrays[0]
                        },
                    )
                (dest / "F0.tmp").replace(fp)
            with np.load(fp) as file:
                F = dict(file)
            digest = hashlib.sha256(fp.read_bytes()).hexdigest()
        elif g == "calibration":
            frozen = dest / "settings.json"
            if not frozen.exists():
                settings = tune(
                    sum((joined(p) for p in paths), []), c, dest / "grid.csv"
                )
                save(frozen, dict(F0=digest, settings=settings))
            assert read(frozen)["F0"] == digest
            settings = read(frozen)["settings"]
        else:
            rows = sum((joined(p) for p in paths), [])
            assert (
                len(rows)
                == len({(x["uid"], x["mask"], x["method"]) for x in rows})
                == c["evaluation_repeats"]
                * (1 + len(c["stages"]) * len(c["change_fractions"]))
                * len(c["masks"])
                * 4
            )
            pack(dest / "cases.json.gz", rows)
            save(dest / "counts.json", dict(trainings=total, decisions=len(rows)))
            if plots:

                report(rows, c, dest)
    return dest


names = ["Q_DL", "Recall", "FPR", "Coverage", "Average Set Size", "nonempty_rate"]
fields = ["V", "S", "TP", "TN", "FP", "FN", "exact", "hits", "nonempty", "sizes"]


def counts(rows: list[dict]) -> np.ndarray:
    """Сосчитать исходы по запускам. Каждый элемент rows — одно решение."""
    totals = dict.fromkeys(fields, 0)
    for row in rows:
        stage = row["stage"]
        alarm = row["detected"]
        candidates = row["candidate_stages"]
        assert (
            (alarm or not candidates)
            and candidates == sorted(set(candidates))
            and len(candidates) <= 4
        )
        if stage:
            totals["V"] += 1
            totals["TP" if alarm else "FN"] += 1
            totals["exact"] += candidates == [stage]
            totals["hits"] += stage in candidates
            totals["nonempty"] += bool(candidates)
            totals["sizes"] += len(candidates)
        else:
            totals["S"] += 1
            totals["FP" if alarm else "TN"] += 1
    return np.array([totals[name] for name in fields], dtype=int)


def ratios(a: np.ndarray) -> np.ndarray:
    """Показатели качества диагностики и доля непустых ответов. При 0/0 сохраняем NaN."""
    violations, normal, tp, tn, fp, fn, exact, hits, nonempty, sizes = np.asarray(a).T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.array(
            [
                exact / violations,
                tp / violations,
                fp / normal,
                hits / violations,
                sizes / nonempty,
                nonempty / violations,
            ]
        ).T


def metrics(rows):
    a = counts(rows)
    r = ratios(a)
    if a[0]:
        assert 0 <= r[0] <= r[3] <= r[1] <= 1
    if a[8]:
        assert 1 <= r[4] <= 4
    return dict(zip(fields + names, [*a, *r]))


def report(rows, c, dest):
    """Сформировать сводки и графики по уже сопоставленным решениям."""
    n = c["evaluation_repeats"]
    idx = np.random.default_rng(c["bootstrap_seed"]).integers(
        n, size=(c["bootstrap_samples"], n)
    )
    summary = []
    details = []
    intervals = []
    paired = []
    gains = []
    outcomes = []

    stratified = []
    differences = []

    def interval(method, point, rep, boot, group=None):
        for j, name in enumerate(names[:5]):
            if group and name == "FPR":
                continue
            valid = boot[:, j][np.isfinite(boot[:, j])]
            lo, hi = (
                np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
            )
            sd = pd.Series(rep[:, j]).std()
            goal = 0.25 if j == 4 else 0.05
            (stratified if group else intervals).append(
                dict(
                    mask=m,
                    method=method,
                    metric=name,
                    **(group or {}),
                    repeats=n,
                    defined=int(np.isfinite(rep[:, j]).sum()),
                    estimate=point[j],
                    sd=sd,
                    valid=len(valid),
                    low=lo,
                    high=hi,
                    half=(hi - lo) / 2,
                    target=goal,
                    within=(hi - lo) / 2 <= goal if len(valid) else None,
                )
            )

    for m in c["masks"]:
        by = {}
        pool = [x for x in rows if x["mask"] == m]
        for method in c["methods"]:
            sub = [x for x in pool if x["method"] == method]
            z = metrics(sub)
            cp = binomtest(z["FP"], z["S"]).proportion_ci(method="exact")
            summary.append(
                dict(
                    mask=m,
                    method=method,
                    **z,
                    CP_low=cp.low,
                    CP_high=cp.high,
                    CP_half=(cp.high - cp.low) / 2,
                    CP_within=(cp.high - cp.low) / 2 <= 0.05,
                    exceeds=z["FPR"] > c["target_fpr"],
                )
            )
            for a in c["stages"]:
                for f in c["change_fractions"]:
                    d = metrics(
                        [x for x in sub if x["stage"] == a and x["fraction"] == f]
                    )
                    details.append(
                        dict(
                            mask=m,
                            method=method,
                            stage=a,
                            fraction=f,
                            **d,
                            FPR_control=z["FPR"],
                        )
                    )
            mat = np.array(
                [counts([x for x in sub if x["repeat_id"] == r]) for r in range(n)]
            )
            by[method] = (ratios(mat.sum(0)), ratios(mat), ratios(mat[idx].sum(1)))
            interval(method, *by[method])
            sizes = np.array(
                [
                    len(x["candidate_stages"]) if x["detected"] else -1
                    for x in sub
                    if x["stage"]
                ]
            )
            outcomes.append(
                [
                    m,
                    method,
                    *[
                        v.mean()
                        for v in [
                            sizes < 0,
                            sizes == 0,
                            sizes == 1,
                            (sizes >= 2) & (sizes <= 3),
                            sizes == 4,
                        ]
                    ],
                ]
            )
        for stage in c["stages"]:
            for fraction in c["change_fractions"]:
                group = dict(stage=stage, fraction=fraction)
                sample = [
                    x for x in pool if x["stage"] == stage and x["fraction"] == fraction
                ]
                stats = {}
                for method in c["methods"]:
                    ordered = sorted(
                        (x for x in sample if x["method"] == method),
                        key=lambda x: x["repeat_id"],
                    )
                    assert [x["repeat_id"] for x in ordered] == list(range(n))
                    mat = np.array([counts([x]) for x in ordered])
                    stats[method] = (
                        ratios(mat.sum(0)),
                        ratios(mat),
                        ratios(mat[idx].sum(1)),
                    )
                    interval(method, *stats[method], group)
                diff = [j - p for j, p in zip(stats["J"], stats["P"])]
                interval("J−P", *diff, group)
                for r, v in enumerate(diff[1]):
                    differences.append(
                        dict(
                            mask=m,
                            repeat_id=r,
                            **group,
                            **{k: x for k, x in zip(names, v) if k != "FPR"},
                        )
                    )
        delta = [a - b for a, b in zip(by["J"], by["P"])]
        assert delta[0][0] == 0
        interval("J−P", *delta)
        for r, v in enumerate(delta[1]):
            paired.append(dict(mask=m, repeat_id=r, **dict(zip(names, v))))
        for f in [0, *c["change_fractions"]]:
            samples = [x for x in pool if x["fraction"] == f]
            alarms = {
                k: sum(x["detected"] for x in samples if x["method"] == k)
                for k in ["J", "P"]
            }
            size = len(samples) // 4
            gains.append(
                dict(
                    mask=m,
                    fraction=f,
                    N=size,
                    missed_P=size - alarms["P"] if f else None,
                    added=alarms["J"] - alarms["P"],
                    delta=(alarms["J"] - alarms["P"]) / size,
                    **alarms,
                )
            )
    s = pd.DataFrame(summary)
    g = pd.DataFrame(gains)
    o = pd.DataFrame(
        outcomes,
        columns=[
            "mask",
            "method",
            "пропуск",
            "без локализации",
            "один",
            "два-три",
            "четыре",
        ],
    )
    for name, table in dict(
        summary=s,
        details=details,
        detail_intervals=stratified,
        detail_paired=differences,
        intervals=intervals,
        paired=paired,
        gains=g,
        outcomes=o,
    ).items():
        pd.DataFrame(table).to_csv(dest / (name + ".csv"), index=False)

    grid = pd.read_csv(dest / "grid.csv", float_precision="round_trip")
    settings = json.loads((dest / "settings.json").read_text(encoding="utf-8"))[
        "settings"
    ]
    comparison = []
    for method, params in settings.items():
        best = grid[
            (grid.method == method)
            & (grid.window == params["window"])
            & (grid.tau == params["tau"])
        ].iloc[0]
        for row in s[s.method == method].itertuples():
            comparison.append(
                dict(
                    method=method,
                    mask=row.mask,
                    **params,
                    calibration=best[row.mask],
                    evaluation=row.FPR,
                    exceeds=row.exceeds,
                )
            )
    pd.DataFrame(comparison).to_csv(dest / "thresholds.csv", index=False)
    publish(s, rows, dest, c)


METHODS = {
    "H": "Хеш-контроль",
    "P": "История меток",
    "T": "Обучение",
    "J": "Совместный анализ",
}


def publish(summary, rows, dest, cfg):
    """Сохранение сводных показателей и графиков для каждого режима истории."""

    folder = dest.parent.parent / dest.name if dest.parent.name == "_data" else dest
    folder.mkdir(exist_ok=True)
    lines = [
        (
            "Техническая проверка smoke"
            if cfg["mode"] == "smoke"
            else "Сравнительный эксперимент"
        )
    ]
    lines.append(
        f"Повторов оценки — {cfg['evaluation_repeats']}. Целевой FPR ≤ {cfg['target_fpr']:.0%}."
    )
    for mask, label in HISTORY.items():
        lines.extend(
            ["", label, f"{'Метод':22}  Q_DL   Recall     FPR  Coverage    ASS"]
        )
        for _, z in summary[summary["mask"] == mask].iterrows():
            size = z["Average Set Size"]
            ass = f"{size:.2f}" if np.isfinite(size) else "—"
            lines.append(
                f"{METHODS[z.method]:22} {z.Q_DL:6.1%} {z.Recall:7.1%} {z.FPR:7.1%} {z.Coverage:9.1%} {ass:>6}"
            )
    lines.extend(
        [
            "",
            "Q_DL — точная локализация, Recall — обнаружение, FPR — ложные тревоги.",
            "Coverage — истинный этап среди указанных, ASS — среднее число этапов",
            "в непустом ответе при нарушениях. Прочерк означает отсутствие таких ответов.",
            "",
            "Совместный анализ · полнота обнаружения по масштабу нарушения",
            f"{'История':30}     1%     10%",
        ]
    )
    for mask, label in HISTORY.items():
        rates = [
            np.mean(
                [
                    x["detected"]
                    for x in rows
                    if x["mask"] == mask
                    and x["method"] == "J"
                    and x["fraction"] == fraction
                ]
            )
            for fraction in cfg["change_fractions"]
        ]
        lines.append(f"{label:30} {rates[0]:6.1%} {rates[1]:7.1%}")
    lines.append(
        "При малом числе штатных случаев оценка FPR неточна. Интервалы FPR приведены в summary.csv."
    )
    message = "\n".join(lines)
    print(message)
    (folder / "report.txt").write_text(message, encoding="utf-8-sig")
    summary.to_csv(folder / "summary.csv", index=False, encoding="utf-8-sig")
    for metric, title in [
        ("Recall", "Полнота обнаружения"),
        ("Q_DL", "Точная локализация"),
    ]:
        values = summary.pivot(index="mask", columns="method", values=metric)
        values = values.loc[list(HISTORY), list(METHODS)].rename(
            index=HISTORY, columns=METHODS
        )
        fig, ax = plt.subplots(figsize=(10, 5))
        (values * 100).plot.bar(
            ax=ax, rot=0, color=["#426998", "#4b9686", "#db9148", "#765398"]
        )
        ax.set(
            xlabel="",
            ylabel="%",
            ylim=(0, 105),
            title=title
            + f" ({cfg['mode']}, повторов оценки — {cfg['evaluation_repeats']})",
        )
        ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.10))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(folder / (metric + ".png"), dpi=160)
        plt.close(fig)
