"""
Boucle d'entraînement many-to-one, avec suivi MLflow et reprise sur checkpoint.

À chaque epoch :
  - entraînement sur des préfixes de parties coupés à une minute aléatoire ;
  - validation à chaque horizon (5, 10, ..., 40 min), critère de sélection = AUC moyenne
    pondérée par le nombre de parties de chaque horizon (train.selection_metric) ;
  - checkpoints/<run_id>/last.pt (pour reprendre) et best.pt (meilleur modèle).
En fin d'entraînement : évaluation de best.pt sur le test à chaque horizon,
métriques dans MLflow et prédictions dans results/preds/<run_id>.parquet.
"""

from __future__ import annotations

import time
from functools import partial
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader

from lol_rnn.data.datasets import GameSequenceDataset, collate_sequences
from lol_rnn.data.prepare import load_sequences, load_tables
from lol_rnn.evaluation import HORIZONS, binary_metrics, games_at_horizon
from lol_rnn.models.recurrent import RecurrentClassifier, count_parameters
from lol_rnn.paths import PROJECT_ROOT, RESULTS_DIR
from lol_rnn.tracking import flatten

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"


# --------------------------------------------------------------------------- données
def build_data(cfg: DictConfig) -> dict:
    games, minutes, events = load_tables(drop_afk=True)
    data = load_sequences(cfg.data, games, minutes, events)
    data["splits"] = {s: games[games["split"] == s].reset_index(drop=True)
                      for s in ("train", "val", "test")}
    return data


def make_loader(data: dict, split: str, cfg: DictConfig, horizon=None, train=False) -> DataLoader:
    games = data["splits"][split]
    if horizon is not None:
        games = games_at_horizon(games, horizon)
    ds = GameSequenceDataset(games, data["seqs"], horizon=horizon, random_horizon=train,
                             min_horizon=cfg.train.min_horizon)
    return DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=train,
                      num_workers=cfg.train.num_workers,
                      collate_fn=partial(collate_sequences, pad_value=data["pad_value"]))


def build_model(cfg: DictConfig, data: dict) -> RecurrentClassifier:
    common = dict(cell=cfg.model.cell, hidden_size=cfg.model.hidden_size,
                  num_layers=cfg.model.num_layers, dropout=cfg.model.dropout,
                  pooling=cfg.model.pooling)
    if cfg.data.name == "minutes":
        return RecurrentClassifier(input_dim=data["input_dim"], **common)
    return RecurrentClassifier(vocab_size=data["vocab_size"], pad_id=data["pad_id"],
                               embedding_dim=cfg.data.embedding_dim, **common)


# --------------------------------------------------------------------------- boucles
def _to(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def train_one_epoch(model, loader, optimizer, device, grad_clip: float) -> float:
    model.train()
    loss_fn = nn.BCEWithLogitsLoss()
    total, n = 0.0, 0
    for batch in loader:
        b = _to(batch, device)
        logits = model(b["x"], b["lengths"], b["mask"])
        loss = loss_fn(logits, b["y"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += loss.item() * len(b["y"])
        n += len(b["y"])
    return total / n


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ps, ys = [], []
    for batch in loader:
        b = _to(batch, device)
        ps.append(torch.sigmoid(model(b["x"], b["lengths"], b["mask"])).cpu().numpy())
        ys.append(b["y"].cpu().numpy())
    return np.concatenate(ps), np.concatenate(ys)


def evaluate_horizons(model, data, split, cfg, device, horizons=HORIZONS, return_preds=False):
    """Métriques à chaque horizon (+ moyenne des AUC) ; optionnellement les prédictions."""
    metrics, preds = {}, []
    for h in horizons:
        loader = make_loader(data, split, cfg, horizon=h)
        p, y = predict(model, loader, device)
        for k, v in binary_metrics(y, p).items():
            metrics[f"{k}_h{h}"] = v
        if return_preds:
            preds.append(pd.DataFrame({"match_id": loader.dataset.match_ids, "horizon": h,
                                       "p_blue": p, "y": y}))
    aucs = np.array([metrics[f"auc_h{h}"] for h in horizons])
    ns = np.array([metrics[f"n_h{h}"] for h in horizons])
    metrics["auc_mean"] = float(aucs.mean())                     # chaque horizon pèse pareil
    metrics["auc_wmean"] = float(np.average(aucs, weights=ns))   # pondéré par le nb de parties (moins bruité)
    return (metrics, pd.concat(preds)) if return_preds else metrics


# --------------------------------------------------------------------------- checkpoints
def save_checkpoint(path: Path, **state) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # écriture atomique


def load_checkpoint(run_id: str, name: str = "last.pt") -> dict:
    path = CHECKPOINT_DIR / run_id / name
    if not path.exists():
        raise FileNotFoundError(f"Pas de checkpoint {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def default_run_name(cfg: DictConfig) -> str:
    rep = "minutes" if cfg.data.name == "minutes" else \
        f"tokens-{cfg.data.level}{'-min' if cfg.data.minute_tokens else ''}"
    return f"{rep}-{cfg.model.cell}-h{cfg.model.hidden_size}-l{cfg.model.num_layers}-{cfg.model.pooling}"


# --------------------------------------------------------------------------- entraînement complet
def run_training(cfg: DictConfig) -> str:
    """Entraîne (ou reprend) un run ; renvoie l'id du run MLflow."""
    resume = cfg.get("resume_run_id")
    state = None
    if resume:
        state = load_checkpoint(resume)
        cfg = OmegaConf.create(state["cfg"])  # on reprend exactement la même config
        if state.get("finished"):
            print(f"Le run {resume} est déjà terminé.")
            return resume

    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")
    data = build_data(cfg)
    model = build_model(cfg, data).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                                  weight_decay=cfg.train.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5,
                                                           patience=cfg.train.lr_patience)
    start_epoch, best_score, best_epoch, bad_epochs = 1, -np.inf, 0, 0
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"] + 1
        best_score, best_epoch, bad_epochs = state["best_score"], state["best_epoch"], state["bad_epochs"]
        torch.set_rng_state(state["torch_rng"])

    run_kwargs = {"run_id": resume} if resume else {"run_name": cfg.get("run_name") or default_run_name(cfg)}
    with mlflow.start_run(**run_kwargs) as run:
        run_id = run.info.run_id
        ckpt_dir = CHECKPOINT_DIR / run_id
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        if not resume:
            mlflow.log_params(flatten(cfg_dict))
            mlflow.log_params({"n_params": count_parameters(model), "device": str(device),
                               "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "-"})
        print(f"Run {run_id} ({default_run_name(cfg)}) — {count_parameters(model):,} paramètres — {device}")

        train_loader = make_loader(data, "train", cfg, train=True)
        for epoch in range(start_epoch, cfg.train.epochs + 1):
            t0 = time.time()
            train_loss = train_one_epoch(model, train_loader, optimizer, device, cfg.train.grad_clip)
            val = evaluate_horizons(model, data, "val", cfg, device)
            score = val[cfg.train.selection_metric]
            scheduler.step(score)
            improved = score > best_score
            if improved:
                best_score, best_epoch, bad_epochs = score, epoch, 0
                save_checkpoint(ckpt_dir / "best.pt", model=model.state_dict(), cfg=cfg_dict, epoch=epoch)
            else:
                bad_epochs += 1
            mlflow.log_metrics({"train_loss": train_loss, "lr": optimizer.param_groups[0]["lr"],
                                "epoch_seconds": time.time() - t0,
                                **{f"val_{k}": v for k, v in val.items() if not k.startswith("n_")}},
                               step=epoch)
            save_checkpoint(ckpt_dir / "last.pt", model=model.state_dict(), optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), epoch=epoch, best_score=best_score,
                            best_epoch=best_epoch, bad_epochs=bad_epochs, cfg=cfg_dict,
                            torch_rng=torch.get_rng_state(), finished=False)
            print(f"  epoch {epoch:>3}  loss {train_loss:.4f}  val {cfg.train.selection_metric} {score:.4f}"
                  f"{'  *' if improved else ''}  ({time.time() - t0:.0f} s)")
            if bad_epochs >= cfg.train.patience:
                print(f"  early stopping (meilleure epoch : {best_epoch})")
                break

        # Évaluation finale du meilleur modèle
        model.load_state_dict(load_checkpoint(run_id, "best.pt")["model"])
        val = evaluate_horizons(model, data, "val", cfg, device)
        test, preds = evaluate_horizons(model, data, "test", cfg, device, return_preds=True)
        mlflow.log_metrics({"best_epoch": best_epoch,
                            **{f"best_val_{k}": v for k, v in val.items() if not k.startswith("n_")},
                            **{f"test_{k}": v for k, v in test.items() if not k.startswith("n_")}})
        preds_dir = RESULTS_DIR / "preds"
        preds_dir.mkdir(parents=True, exist_ok=True)
        preds.assign(run_id=run_id).to_parquet(preds_dir / f"{run_id}.parquet", index=False)
        mlflow.log_artifact(str(preds_dir / f"{run_id}.parquet"), artifact_path="predictions")
        mlflow.log_artifact(str(ckpt_dir / "best.pt"), artifact_path="model")
        last = load_checkpoint(run_id)
        last["finished"] = True
        save_checkpoint(ckpt_dir / "last.pt", **last)
        print(f"  test AUC moy. pondérée {test['auc_wmean']:.4f}  |  " +
              "  ".join(f"h{h}:{test[f'auc_h{h}']:.3f}" for h in HORIZONS))
    return run_id
