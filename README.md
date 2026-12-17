# Benchmark v1 path-aware GNN

Minimal standalone repository for the path-aware GNN baseline.

## Environment

```bash
conda create -n ndn-gnn python=3.10 -y
conda activate ndn-gnn
pip install -r requirements-gnn.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## Smoke test

```bash
python train_path_gnn.py \
  --data data/gnn_train.jsonl.gz \
  --plan train_plan.csv \
  --output-dir outputs_smoke \
  --budgets 192 --modes direct residual --seeds 17 \
  --epochs 5 --patience 5 --device cuda:6 \
  --output-prefix gnn_smoke
```

## Formal training

```bash
python train_path_gnn.py \
  --data data/gnn_train.jsonl.gz \
  --plan train_plan.csv \
  --output-dir outputs \
  --budgets 48 96 192 \
  --modes direct residual \
  --seeds 17 29 43 \
  --device cuda:6
```

## Outputs

- `outputs/gnn_oof.csv`
- `outputs/gnn_summary.json`
- `outputs/gnn_models/`

The repository contains 192 training scenarios and 1,253,376 demand paths. Test labels are not included.
