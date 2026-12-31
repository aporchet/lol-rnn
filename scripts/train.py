#!/usr/bin/env python3
"""
Entraînement d'un modèle récurrent (config Hydra : configs/train.yaml).

Exemples :
    uv run scripts/train.py                                   # LSTM, minutes, config par défaut
    uv run scripts/train.py data=tokens model.cell=gru model.hidden_size=128
    uv run scripts/train.py -m data=minutes,tokens model.cell=rnn,gru,lstm \
        model.hidden_size=32,64,128 model.num_layers=1,2      # sweep (36 runs à la suite)
    uv run scripts/train.py resume_run_id=<id MLflow>         # reprise d'un run interrompu
"""

import hydra
from omegaconf import DictConfig

from lol_rnn.tracking import setup_mlflow
from lol_rnn.training.trainer import run_training


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    setup_mlflow(cfg.mlflow.experiment)
    run_training(cfg)


if __name__ == "__main__":
    main()
