#!/usr/bin/env python3
"""Path-aware graph neural baseline for benchmark v1 (pure PyTorch)."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT.parent / "NDN_benchmark_inputs_v1"
B = ROOT / "results" / "response_function" / "benchmark_v1"


@dataclass
class Graph:
    name: str
    graph_id: str
    node_x: torch.Tensor
    content_x: torch.Tensor
    content_producer: torch.Tensor
    link_x: torch.Tensor
    path_x: torch.Tensor
    path_links: torch.Tensor
    path_ids: torch.Tensor
    path_len: torch.Tensor
    path_entry: torch.Tensor
    path_content: torch.Tensor
    link_src: torch.Tensor
    link_dst: torch.Tensor
    target: float
    base: float
    globals: torch.Tensor


def load_graph(path: Path) -> Graph:
    with gzip.open(path, "rt") as f:
        raw = json.loads(f.readline())
    return graph_from_raw(raw)


def graph_from_raw(raw: dict) -> Graph:
    nodes = raw["nodes"]; contents = raw["contents"]; links = raw["links"]; paths = raw["paths"]
    node_x = torch.tensor([[n["degree"], n["is_producer"], math.log1p(n["local_rate_pps"]),
                            n["CS"], n["PIT"], n["TTL_ms"]] for n in nodes], dtype=torch.float32)
    content_x = torch.tensor([[math.log1p(c["popularity"])] for c in contents], dtype=torch.float32)
    content_producer = torch.tensor([c["producer"] for c in contents], dtype=torch.long)
    link_x = torch.tensor([[math.log1p(l["bandwidth_mbps"]), math.log1p(l["delay_ms"]),
                            math.log1p(l["cold_load_pps"])] for l in links], dtype=torch.float32)
    link_index = {(l["src"], l["dst"]): i for i, l in enumerate(links)}
    path_rows = []; path_links = []; path_ids = []; path_len = []; entries = []; path_contents = []
    for i, p in enumerate(paths):
        edges = [link_index[tuple(e)] for e in p["edges"]]
        path_rows.append([math.log1p(p["rate_pps"]), p["cold_rtt_s"], math.log1p(len(edges)),
                          math.log1p(p["rate_pps"] * p["cold_rtt_s"])])
        path_links.extend(edges); path_ids.extend([i] * len(edges)); path_len.append(len(edges))
        entries.append(p["entry"]); path_contents.append(p["content"])
    path_x = torch.tensor(path_rows, dtype=torch.float32)
    path_len_t = torch.tensor(path_len, dtype=torch.float32)
    globals_x = torch.tensor([[math.log1p(len(nodes)), math.log1p(len(contents)), math.log1p(len(links)), math.log1p(len(paths)),
                               float(path_x[:, 0].mean()), float(path_x[:, 1].mean()),
                               float(path_x[:, 2].mean()), float(path_x[:, 2].max())]], dtype=torch.float32)
    target = float(raw.get("labels", {}).get("mean_ms", 0.0))
    base = float(raw["analytical_base"]["Wait"]) if raw.get("analytical_base") else 0.0
    return Graph(raw["scenario"], raw["graph_id"], node_x, content_x, content_producer, link_x, path_x,
                 torch.tensor(path_links, dtype=torch.long), torch.tensor(path_ids, dtype=torch.long),
                 path_len_t, torch.tensor(entries, dtype=torch.long),
                 torch.tensor(path_contents, dtype=torch.long),
                 torch.tensor([l["src"] for l in links], dtype=torch.long),
                 torch.tensor([l["dst"] for l in links], dtype=torch.long), target, base, globals_x)


def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = src.new_zeros((dim_size, src.shape[1]))
    out.index_add_(0, index, src)
    return out


def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    total = scatter_sum(src, index, dim_size)
    count = torch.bincount(index, minlength=dim_size).clamp_min(1).to(src.dtype).unsqueeze(1)
    return total / count


class PathGNN(nn.Module):
    def __init__(self, hidden: int = 64, rounds: int = 2, dropout: float = 0.1):
        super().__init__()
        self.node_enc = nn.Sequential(nn.Linear(6, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.content_enc = nn.Sequential(nn.Linear(1, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.link_enc = nn.Sequential(nn.Linear(3, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.path_enc = nn.Sequential(nn.Linear(4, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.link_update = nn.ModuleList([nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden)) for _ in range(rounds)])
        self.node_update = nn.ModuleList([nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden)) for _ in range(rounds)])
        self.content_update = nn.ModuleList([nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden)) for _ in range(rounds)])
        self.path_update = nn.ModuleList([nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden)) for _ in range(rounds)])
        self.readout = nn.Sequential(nn.Linear(hidden * 6 + 8, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, g: Graph) -> torch.Tensor:
        node = self.node_enc(g.node_x); content = self.content_enc(g.content_x) + node[g.content_producer]
        link = self.link_enc(g.link_x); path = self.path_enc(g.path_x)
        for r in range(len(self.link_update)):
            path_expanded = path[g.path_ids]
            link_msg = scatter_mean(path_expanded, g.path_links, link.shape[0])
            link = link + self.link_update[r](link + link_msg)
            node_msg = scatter_sum(link, g.link_src, node.shape[0]) + scatter_sum(link, g.link_dst, node.shape[0])
            node_degree = (torch.bincount(g.link_src, minlength=node.shape[0]) + torch.bincount(g.link_dst, minlength=node.shape[0])).clamp_min(1).to(node.dtype).unsqueeze(1)
            node = node + self.node_update[r](node + node_msg / node_degree)
            content_msg = scatter_mean(path, g.path_content, content.shape[0])
            content = content + self.content_update[r](content + content_msg)
            path_link_sum = scatter_sum(link[g.path_links], g.path_ids, path.shape[0])
            path_msg = path_link_sum / g.path_len.clamp_min(1).unsqueeze(1) + node[g.path_entry] + content[g.path_content]
            path = path + self.path_update[r](path + path_msg)
        weights = F.softmax(g.path_x[:, 0], dim=0).unsqueeze(1)
        readout = torch.cat([(path * weights).sum(0), path.max(0).values, path.sum(0) / math.sqrt(max(path.shape[0], 1)),
                             node.mean(0), link.mean(0), content.mean(0), g.globals.squeeze(0)], dim=0)
        return self.readout(readout).squeeze(0)


def to_device(g: Graph, device: torch.device) -> Graph:
    return Graph(g.name, g.graph_id, g.node_x.to(device), g.content_x.to(device), g.content_producer.to(device), g.link_x.to(device),
                 g.path_x.to(device), g.path_links.to(device), g.path_ids.to(device), g.path_len.to(device),
                 g.path_entry.to(device), g.path_content.to(device), g.link_src.to(device), g.link_dst.to(device),
                 g.target, g.base, g.globals.to(device))


def target_value(g: Graph, mode: str) -> float:
    return g.target if mode == "direct" else g.target - g.base


def prediction_value(value: float, g: Graph, mode: str) -> float:
    return value if mode == "direct" else value + g.base


def run_fold(train_graphs, val_graphs, mode, seed, args, budget, fold, output_dir):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device(args.device)
    model = PathGNN(args.hidden, args.rounds, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    use_log_target = mode == "direct"
    raw_targets = np.asarray([target_value(g, mode) for g in train_graphs], dtype=float)
    transformed_targets = np.log1p(raw_targets) if use_log_target else raw_targets
    targets = torch.tensor(transformed_targets, dtype=torch.float32)
    y_mean = float(targets.mean()); y_std = float(targets.std()) or 1.0
    best = float("inf"); best_state = None; best_epoch = 0; stale = 0
    for epoch in range(1, args.epochs + 1):
        model.train(); order = list(range(len(train_graphs))); random.shuffle(order)
        optimizer.zero_grad(set_to_none=True); train_loss_sum = 0.0
        for pos, idx in enumerate(order):
            g = to_device(train_graphs[idx], device)
            pred = model(g)
            raw_target = target_value(g, mode)
            train_target = math.log1p(raw_target) if use_log_target else raw_target
            loss = F.smooth_l1_loss((pred - y_mean) / y_std, torch.tensor((train_target - y_mean) / y_std, device=device))
            (loss / args.accumulate).backward(); train_loss_sum += float(loss.detach()) * args.accumulate
            if (pos + 1) % args.accumulate == 0 or pos + 1 == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
        model.eval(); errors = []
        with torch.no_grad():
            for g in val_graphs:
                value = float(model(to_device(g, device))) * y_std + y_mean
                if use_log_target:
                    value = math.expm1(min(max(value, -20.0), 20.0))
                errors.append(abs(prediction_value(value, g, mode) - g.target))
        mae = float(np.mean(errors)); train_loss = train_loss_sum / max(len(order), 1)
        print(f"epoch {epoch} train_loss {train_loss:.6f} val_mae_ms {mae:.4f} best {best:.4f}", flush=True)
        if mae < best - 1e-6:
            best = mae; best_epoch = epoch; stale = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    model.eval(); predictions = {}
    with torch.no_grad():
        for g in val_graphs:
            value = float(model(to_device(g, device))) * y_std + y_mean
            if use_log_target:
                value = math.expm1(min(max(value, -20.0), 20.0))
            predictions[g.name] = prediction_value(value, g, mode)
    model_path = output_dir / "gnn_models" / f"{mode}_b{budget}_fold{fold}_seed{seed}.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "args": vars(args), "y_mean": y_mean, "y_std": y_std,
                "budget": budget, "fold": fold, "seed": seed, "mode": mode,
                "target_transform": "log1p" if use_log_target else "identity"}, model_path)
    return predictions, best, best_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=B / "gnn_train.jsonl.gz")
    parser.add_argument("--plan", type=Path, default=PKG / "train_plan.csv")
    parser.add_argument("--output-dir", type=Path, default=B)
    parser.add_argument("--budgets", type=int, nargs="+", default=[48, 96, 192])
    parser.add_argument("--modes", nargs="+", default=["direct", "residual"], choices=["direct", "residual"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--epochs", type=int, default=150); parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--hidden", type=int, default=64); parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1); parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4); parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--device", default="cuda"); parser.add_argument("--output-prefix", default="gnn")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.accumulate < 1:
        parser.error("epochs, patience and accumulate must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    graphs = []
    with gzip.open(args.data, "rt") as f:
        for line in f:
            graphs.append(graph_from_raw(json.loads(line)))
    plan = [r for r in csv.DictReader(args.plan.open()) if int(r["order"]) == 0]
    graph_budget = {r["graph_id"]: int(r["min_budget"]) for r in plan}; graph_fold = {r["graph_id"]: int(r["fold"]) for r in plan}
    rows = []; summaries = []
    for budget in args.budgets:
        selected = [g for g in graphs if graph_budget[g.graph_id] <= budget]
        for mode in args.modes:
            for seed in args.seeds:
                fold_predictions = {}
                for fold in (0, 1):
                    train = [g for g in selected if graph_fold[g.graph_id] != fold]
                    val = [g for g in selected if graph_fold[g.graph_id] == fold]
                    preds, mae, epoch = run_fold(train, val, mode, seed, args, budget, fold, args.output_dir)
                    fold_predictions.update(preds)
                    print("budget", budget, mode, "seed", seed, "fold", fold, "MAE", round(mae, 4), "epoch", epoch, flush=True)
                for g in selected:
                    pred = fold_predictions[g.name]
                    rows.append({"budget": budget, "mode": mode, "seed": seed, "scenario": g.name,
                                 "actual_ms": g.target, "prediction_ms": pred, "ae_ms": abs(pred - g.target)})
                mae = float(np.mean([r["ae_ms"] for r in rows if r["budget"] == budget and r["mode"] == mode and r["seed"] == seed]))
                scenario_graph = {g.name: g.graph_id for g in selected}
                graph_mae = float(np.mean([np.mean([r["ae_ms"] for r in rows if r["budget"] == budget and r["mode"] == mode and r["seed"] == seed and scenario_graph[r["scenario"]] == graph_id]) for graph_id in sorted({g.graph_id for g in selected})]))
                summaries.append({"budget": budget, "mode": mode, "seed": seed, "mae_ms": mae, "graph_mean_mae_ms": graph_mae})
    with (args.output_dir / f"{args.output_prefix}_oof.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys())); writer.writeheader(); writer.writerows(rows)
    (args.output_dir / f"{args.output_prefix}_summary.json").write_text(json.dumps({"rows": summaries, "args": json.loads(json.dumps(vars(args), default=str))}, indent=2))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
