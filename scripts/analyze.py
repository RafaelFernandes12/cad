#!/usr/bin/env python3
"""Lê results/raw.log e gera tabelas (CSV) e gráficos (PNG) em results/.

Métricas: tempo médio ± desvio, speedup vs sequencial, eficiência, gap para o
ótimo do TSPLIB, fração de comunicação (MPI) e de transferência (GPU).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

# Ótimos conhecidos do TSPLIB (confira na página oficial antes de entregar)
OPTIMAL = {"berlin52": 7542, "pr1002": 259045, "rl5915": 565530}


def load(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or "=" not in line:
            continue
        rows.append(dict(kv.split("=", 1) for kv in line.split(",") if "=" in kv))
    df = pd.DataFrame(rows)
    num = ["cities", "pop", "gens", "seed", "best_cost", "time_sec", "kernel_sec",
           "transfer_sec", "cpu_sec", "comm_sec", "procs", "threads",
           "mig_interval", "migrants"]
    for c in num:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # versões sem MPI/OpenMP contam como 1 processo, 1 thread
    for c in ("procs", "threads"):
        if c not in df:
            df[c] = 1
        df[c] = df[c].fillna(1).astype(int)
    df["workers"] = df["procs"] * df["threads"]
    df["opt"] = df["instance"].map(OPTIMAL)
    df["gap_pct"] = (df["best_cost"] - df["opt"]) / df["opt"] * 100
    return df


def summarize(df, keys):
    g = df.groupby(keys).agg(
        time_mean=("time_sec", "mean"), time_std=("time_sec", "std"),
        cost_mean=("best_cost", "mean"), cost_min=("best_cost", "min"),
        gap_mean=("gap_pct", "mean"), n_runs=("seed", "count"),
        **{c + "_mean": (c, "mean") for c in ("comm_sec", "kernel_sec", "transfer_sec")
           if c in df})
    return g.reset_index()


def add_speedup(s, base, keys):
    """Speedup contra a média do sequencial (mesma instância, pop e gens)."""
    b = base.groupby(["instance", "pop", "gens"])["time_sec"].mean().rename("t_seq")
    s = s.merge(b, on=["instance", "pop", "gens"], how="left")
    s["speedup"] = s["t_seq"] / s["time_mean"]
    return s


def plot_lines(s, x, y, group, title, ylabel, fname, logx=False):
    for inst, d in s.groupby("instance"):
        fig, ax = plt.subplots(figsize=(6, 4))
        for g, dd in d.groupby(group):
            dd = dd.sort_values(x)
            ax.plot(dd[x], dd[y], marker="o", label=str(g))
        ax.set_title(f"{title} — {inst}")
        ax.set_xlabel(x)
        ax.set_ylabel(ylabel)
        if logx:
            ax.set_xscale("log")
        ax.grid(alpha=.3)
        ax.legend(title=group)
        fig.tight_layout()
        fig.savefig(RES / f"{fname}_{inst}.png", dpi=150)
        plt.close(fig)


def main(path):
    df = load(path)
    seq = df[df.version == "seq"]
    if seq.empty:
        print("Aviso: sem execuções sequenciais; speedup indisponível", file=sys.stderr)

    keys = ["exp", "version", "instance", "cities", "pop", "gens", "procs", "threads",
            "workers"]
    keys += [c for c in ("device",) if c in df]
    s = summarize(df, keys)
    if not seq.empty:
        s = add_speedup(s, seq, keys)
        s["efficiency"] = s["speedup"] / s["workers"]
    s.to_csv(RES / "summary.csv", index=False)
    print(s.to_string(index=False))

    if "mpi_strong" in s.exp.values and "speedup" in s:
        d = s[s.exp == "mpi_strong"].copy()
        d["config"] = "t=" + d.threads.astype(str)
        plot_lines(d, "procs", "speedup", "config", "Escalabilidade forte (speedup)",
                   "speedup vs seq", "strong_speedup")
        plot_lines(d, "procs", "efficiency", "config", "Eficiência (forte)",
                   "eficiência", "strong_efficiency")
        plot_lines(d, "procs", "gap_mean", "config", "Qualidade (forte)",
                   "gap p/ ótimo (%)", "strong_gap")

    if "mpi_weak" in s.exp.values:
        d = s[s.exp == "mpi_weak"].copy()
        d["config"] = "pop/ilha=" + (d["pop"] // d["procs"]).astype(str)
        plot_lines(d, "procs", "time_mean", "config", "Escalabilidade fraca (tempo)",
                   "tempo (s)", "weak_time")

    if "popsize" in s.exp.values:
        d = s[s.exp == "popsize"]
        plot_lines(d, "pop", "time_mean", "version", "Tempo vs tamanho da população",
                   "tempo (s)", "popsize_time", logx=True)

    if "gpu" in s.exp.values:
        d = s[s.exp == "gpu"].copy()
        cols = [c for c in ("instance", "version", "time_mean", "kernel_sec_mean",
                            "transfer_sec_mean", "speedup", "gap_mean") if c in d]
        d[cols].to_csv(RES / "gpu_breakdown.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else RES / "raw.log")
