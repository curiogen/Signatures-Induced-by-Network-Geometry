"""Draw every panel as its own figure and save its source data.

Output: 2.0 Figures/individual/<panel>.{svg,pdf,png}
        2.0 Figures/source_data/<panel>.csv
Usage : python "2.0 Figures/scripts/make_individual.py" [panel ids ...]
"""
import sys

import matplotlib.pyplot as plt

import style
from panels import PANELS

style.apply()


def main(selected):
    for pid, (data_fn, draw_fn, size) in PANELS.items():
        if selected and pid not in selected:
            continue
        df = data_fn()
        (style.FIGURES / "source_data").mkdir(parents=True, exist_ok=True)
        df.to_csv(style.FIGURES / "source_data" / f"{pid}.csv", index=False, float_format="%.6g")
        fig = plt.figure(figsize=size)
        draw_fn(fig, fig.add_gridspec(1, 1)[0], df)
        style.save(fig, style.FIGURES / "individual" / pid)
        print("panel", pid)


if __name__ == "__main__":
    main(sys.argv[1:])
