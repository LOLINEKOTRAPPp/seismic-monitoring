"""Регрессии с пересечением дат и перезаписью полей признаков."""
import csv
from datetime import date, timedelta
import numpy as np
from environment import weather, fit, OUT, CONFIG


def check():
    values, _ = weather()
    with (OUT/"eco_windows.csv").open(encoding="utf-8") as file:
        data = list(csv.DictReader(file))
    start = date.fromisoformat(CONFIG["start"])
    for row in data:
        cut = date.fromisoformat(row["start"])
        assert date.fromisoformat(row["weather_through"]) == cut-timedelta(days=8)
        assert date.fromisoformat(row["weather_from"]) == cut-timedelta(days=35)
        left = (cut-start).days-35
        sample = values[:, left:left+28]
        assert np.isclose(float(row["temperature"]), sample[:,:,1].mean())
        assert np.isclose(float(row["precipitation"]), sample[:,:,0].sum()/4)
        for key in ("base","actual","sin","cos","temperature","precipitation"):
            row[key] = float(row[key])
    expected = [float(r["both"]) for r in data]
    for r in data:
        if r["part"]!="train":
            r["actual"] += 10000
    fit(data)
    assert np.allclose(expected,[r["both"] for r in data])
    print("Сверены 140 наборов признаков и независимость обучения от проверочных значений.")


if __name__ == "__main__":
    check()
