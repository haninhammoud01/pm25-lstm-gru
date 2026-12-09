import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shiny import App, reactive, render, ui

ROOT = Path(__file__).resolve().parent
TAG = "w8"
df = pd.read_csv(ROOT / "results" / f"predictions_{TAG}.csv", parse_dates=["datetime"])
THR = json.load(open(ROOT / "results" / f"predictions_{TAG}.json"))["threshold"]

stations = sorted(df["station"].unique())
dmin, dmax = df["datetime"].min().date(), df["datetime"].max().date()
start_default = (pd.Timestamp(dmax) - pd.Timedelta(days=14)).date()

STYLE = {"naif": ("Naif", "gray", "--"), "lstm": ("LSTM", "tab:blue", "-"),
         "gru": ("GRU", "tab:red", "-")}

app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.input_select("station", "Stasiun", stations),
        ui.input_date_range("rng", "Rentang tanggal", start=start_default,
                            end=dmax, min=dmin, max=dmax),
        ui.input_checkbox_group(
            "models", "Tampilkan model",
            {k: v[0] for k, v in STYLE.items()}, selected=["lstm", "gru"]),
        ui.input_checkbox("only_high", "Metrik hanya saat polusi tinggi", False),
        ui.markdown(f"Data uji: **{dmin}** s/d **{dmax}**  \n"
                    f"Ambang polusi tinggi (P90 train): **{THR:.0f} µg/m³**  \n"
                    f"Model: loss berbobot W=8, rata-rata 5 seed."),
    ),
    ui.card(ui.card_header("Prediksi PM2.5 satu jam ke depan vs aktual"),
            ui.output_plot("plot", height="380px")),
    ui.card(ui.card_header("Metrik pada rentang terpilih"),
            ui.output_data_frame("tbl")),
    title="PM2.5 Beijing: LSTM vs GRU",
)


def server(input, output, session):
    @reactive.calc
    def sub():
        s, e = input.rng()
        d = df[(df["station"] == input.station())
               & (df["datetime"].dt.date >= s) & (df["datetime"].dt.date <= e)]
        d = d.sort_values("datetime").set_index("datetime").asfreq("h").reset_index()
        return d

    @render.plot
    def plot():
        d = sub()
        fig, ax = plt.subplots(figsize=(11, 4))
        if d.empty:
            ax.text(0.5, 0.5, "Tidak ada data pada rentang ini", ha="center")
            return fig
        ax.plot(d["datetime"], d["aktual"], "k", lw=2, label="Aktual")
        for m in input.models():
            lab, col, ls = STYLE[m]
            ax.plot(d["datetime"], d[m], color=col, ls=ls, lw=1.3, label=lab)
        ax.axhline(THR, color="orange", ls=":", label=f"Ambang P90 = {THR:.0f}")
        ax.set_ylabel("PM2.5 (µg/m³)")
        ax.legend(ncol=5, fontsize=8)
        fig.autofmt_xdate()
        fig.tight_layout()
        return fig

    @render.data_frame
    def tbl():
        d = sub()
        if input.only_high():
            d = d[d["aktual"] > THR]
        rows = []
        for m, (lab, _, _) in STYLE.items():
            e = d[m] - d["aktual"]
            rows.append({"Model": lab, "n": len(d),
                         "MAE": round(e.abs().mean(), 2),
                         "RMSE": round(float(np.sqrt((e ** 2).mean())), 2),
                         "Bias": round(e.mean(), 2)})
        return render.DataGrid(pd.DataFrame(rows))


app = App(app_ui, server)

