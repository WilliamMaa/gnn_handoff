#!/usr/bin/env python3
"""Predict benchmark scenarios with saved path-GNN fold models."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import torch

from train_path_gnn import PathGNN, graph_from_raw, prediction_value, to_device

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "results" / "response_function" / "benchmark_v1"


def load_graphs(path: Path):
    graphs = []
    with gzip.open(path, "rt") as f:
        for line in f:
            graphs.append(graph_from_raw(json.loads(line)))
    return graphs


def predict_fold(model, graphs, device, checkpoint):
    model.eval(); output = {}
    with torch.no_grad():
        for g in graphs:
            value = float(model(to_device(g, device))) * checkpoint["y_std"] + checkpoint["y_mean"]
            if checkpoint.get("target_transform") == "log1p":
                value = math.expm1(min(max(value, -20.0), 20.0))
            output[g.name] = prediction_value(value, g, checkpoint["mode"])
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=192)
    parser.add_argument("--mode", default="residual", choices=["direct", "residual"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device); graphs = load_graphs(args.data)
    seed_predictions = {}
    for seed in args.seeds:
        fold_predictions = []
        for fold in (0, 1):
            path = args.model_dir / f"{args.mode}_b{args.budget}_fold{fold}_seed{seed}.pt"
            checkpoint = torch.load(path, map_location=device)
            model_args = checkpoint["args"]
            model = PathGNN(model_args["hidden"], model_args["rounds"], model_args["dropout"]).to(device)
            model.load_state_dict(checkpoint["state_dict"])
            fold_predictions.append(predict_fold(model, graphs, device, checkpoint))
        seed_predictions[seed] = {g.name: float(np_mean([fold_predictions[0][g.name], fold_predictions[1][g.name]])) for g in graphs}
    rows = []
    for g in graphs:
        values = [seed_predictions[seed][g.name] for seed in args.seeds]
        prediction = float(np_mean(values))
        rows.append({"scenario": g.name, "budget": args.budget, "mode": args.mode,
                     "base_ms": g.base, "prediction_ms": prediction,
                     "residual_ms": prediction - g.base,
                     "seed_std_ms": float(torch.tensor(values).std(unbiased=False))})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys())); writer.writeheader(); writer.writerows(rows)
    print(json.dumps({"scenarios": len(rows), "budget": args.budget, "mode": args.mode,
                      "seeds": args.seeds, "output": str(args.output)}, indent=2))


def np_mean(values):
    return sum(values) / len(values)


if __name__ == "__main__":
    main()
