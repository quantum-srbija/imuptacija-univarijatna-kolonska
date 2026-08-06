#!/usr/bin/env python3

"""
V1 — kolonska imputacija nedostajućeg reda 4663.

Svaka od sedam sortiranih kolona tretira se kao zasebna vremenska serija.
Poslednji, nepoznati red se popunjava iz pune istorije prethodnih redova,
a zatim projektuje na skup od sedam različitih celih brojeva 1..39.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


CSV_PATH = Path(__file__).resolve().parent / "data" / "loto7_4662_k62.csv"
LAGS = 24
RIDGE = 12.0


def load_rows(path: Path) -> np.ndarray:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = [tuple(int(value.strip()) for value in row) for row in csv.reader(handle) if row]
    data = np.asarray(rows, dtype=float)
    if data.ndim != 2 or data.shape[1] != 7:
        raise ValueError(f"Očekivano je 7 kolona, dobijeno: {data.shape}")
    if np.any(data < 1) or np.any(data > 39) or any(len(set(row.astype(int))) != 7 for row in data):
        raise ValueError("CSV mora sadržati sedam različitih celih brojeva 1..39 po redu.")
    return np.sort(data, axis=1)


def ridge_reconstruct(series: np.ndarray) -> float:
    """Popunjava sledeću rupu jedne kolone koristeći samo njenu istoriju."""
    n = len(series)
    x_rows, y = [], []
    for end in range(LAGS, n):
        t = end / (n - 1)
        x_rows.append([1.0, t, t * t, *series[end - LAGS:end]])
        y.append(series[end])
    x = np.asarray(x_rows, dtype=float)
    target = np.asarray(y, dtype=float)
    penalty = np.eye(x.shape[1]) * RIDGE
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(x.T @ x + penalty, x.T @ target)
    t_next = n / (n - 1)
    return float(np.array([1.0, t_next, t_next * t_next, *series[-LAGS:]]) @ beta)


def project_to_valid_combo(values: np.ndarray) -> tuple[int, ...]:
    """Najbliža strogo rastuća kombinacija od 7 različitih brojeva 1..39."""
    values = np.sort(np.asarray(values, dtype=float))
    cost = np.full((8, 40), np.inf)
    back = np.zeros((8, 40), dtype=int)
    cost[0, 0] = 0.0
    for position in range(1, 8):
        for number in range(1, 40):
            previous = cost[position - 1, :number]
            best = int(np.argmin(previous))
            cost[position, number] = previous[best] + (number - values[position - 1]) ** 2
            back[position, number] = best
    number = int(np.argmin(cost[7, 1:]) + 1)
    chosen = []
    for position in range(7, 0, -1):
        chosen.append(number)
        number = back[position, number]
    return tuple(reversed(chosen))


def main() -> None:
    data = load_rows(CSV_PATH)
    raw = np.array([ridge_reconstruct(data[:, column]) for column in range(7)])
    combo = project_to_valid_combo(raw)
    print(f"REDOVA: {len(data)}")
    print("V1_KOLONSKA_IMPUTACIJA_SIROVO:", " ".join(f"{value:.3f}" for value in raw))
    print("V1_REKONSTRUISANI_RED_4663:", combo)


if __name__ == "__main__":
    main()



"""
RUN: 

REDOVA: 4662
V1_KOLONSKA_IMPUTACIJA_SIROVO: 4.763 9.286 14.447 19.270 24.819 30.226 35.444
V1_REKONSTRUISANI_RED_4663: (5, 9, 14, 19, 25, 30, 35)
"""



"""
ANALIZA: imuptacija univarijatna/kolonska 

Svaka od sedam sortiranih kolona rekonstruisana je nezavisno iz svoje pune
istorije i vremenskih zaostataka. Završna projekcija obezbeđuje strogo rastućih
sedam različitih celih brojeva 1..39. Ovo je bazna imputacija: koristi stabilnost
pozicije kolone, ali ne koristi međuzavisnost brojeva unutar iste kombinacije.
"""



# https://medium.com/@okanyenigun/before-you-fill-the-gaps-the-hidden-geometry-of-missing-data-adfedccd6848
