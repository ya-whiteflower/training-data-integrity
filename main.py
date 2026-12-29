"""Запуск сценариев контроля целостности меток и сравнительного эксперимента."""

from pathlib import Path
import hashlib
import json
import numpy as np
from detection import analyze_history, burden, decide, hash_control
from model import config, prepare, stages
from scenarios import DEMOS, hashes, visible
from model import setup, fit, features

BASE = Path(__file__).resolve().parent


def calibration(cfg: dict) -> tuple[dict, dict]:
    """Проверить совместимость модели с эталоном для демонстрационных сценариев."""
    folder = BASE / "reference"

    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    original = read("manifest.json")["config"]
    # Приводим параметры наблюдения к условиям эксперимента перед проверкой модели.
    original.pop("sparse_probability")
    original.update(masks=["full", "no_A2", "none"], evaluation_repeats=10)
    if cfg != original:
        raise ValueError("Для демо восстановите исходный config.json.")
    frozen = read("settings.json")
    path = folder / "F0.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != frozen["F0"]:
        raise ValueError("Файл F0 не соответствует настройкам")
    with np.load(path) as arrays:
        return dict(arrays), frozen["settings"]


def evaluate(stage: str | None, decision: dict) -> str:
    """Сверить уже полученный ответ J с эталоном."""
    if not stage:
        return "Ложная тревога" if decision["detected"] else "Штатно"
    if not decision["detected"]:
        return "Пропуск"
    candidates = decision["candidate_stages"]
    if not candidates:
        return "Без локализации"
    if stage not in candidates:
        return "Ошибочный этап"
    return "Точно" if len(candidates) == 1 else "Этап в множестве"


def demo(choice):
    """Один фиксированный пример с полной историей. Эталон раскрывается после решения."""
    stage, label = DEMOS[choice]
    cfg = config("pilot")
    reference, settings = calibration(cfg)
    setup(cfg)
    data = prepare(cfg, "evaluation", 0)
    X, y, ids, test, changes, masks, seeds = data
    fraction = 0.1 if stage else 0
    inputs, log, _ = stages(data, stage, fraction)
    print(f"\nS{int(choice)-1} · {label} · полная история")
    print(f"A1. Получено записей — {len(y)}")
    print(f"A2. Стандартизировано признаков — {X.shape[1]}")
    print(f"A3. Обучающая выборка — {len(ids)}, тестовая — {len(test)}")
    print(f"A4. Обучение на CPU · {cfg['epochs']} эпох", flush=True)
    raw = fit(inputs, cfg, seeds)
    signals = {
        str(w): burden(features(raw, w), reference[str(w)], cfg) for w in cfg["windows"]
    }
    rows = visible(ids, log, masks["full"])
    answers = decide(
        hash_control(hashes(rows)), analyze_history(rows, len(ids)), signals, settings
    )
    result = answers["J"]
    print("A5. Совместный контроль целостности")
    print("Тревога —", "да" if result["detected"] else "нет")
    print("Предполагаемый этап —", ", ".join(result["candidate_stages"]) or "не указан")
    print("\nПроверка по эталону")
    print("Фактический этап —", stage or "нарушения нет")
    print("Изменено меток —", len(changes[fraction]) if stage else 0)
    print("Результат —", evaluate(stage, result))
    return answers


def series(mode):
    from metrics import run

    folder = BASE / "results"
    run(mode, folder / "_data")
    print("Результаты сохранены в", folder / mode)


def main():
    while True:
        print("\nКОНТРОЛЬ ЦЕЛОСТНОСТИ ОБУЧАЮЩИХ ДАННЫХ")
        for number, (_, label) in DEMOS.items():
            print(f"{number}. {label}")
        print("6. Сравнительный эксперимент\n0. Выход")
        choice = input("Выбор > ").strip()
        if choice == "0":
            return
        if choice in DEMOS:
            demo(choice)
        elif choice == "6":
            print(
                "27 условий × 10 повторов оценки. Перед оценкой — построение эталона и настройка."
            )
            print("Готовые повторы будут использованы повторно.")
            if input("Запустить или продолжить? [да/нет] > ").strip().lower() in (
                "да",
                "д",
                "yes",
                "y",
            ):
                series("pilot")
        else:
            print("Введите число от 0 до 6.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Быстрая проверка на CPU")
    if parser.parse_args().smoke:
        series("smoke")
    else:
        main()
