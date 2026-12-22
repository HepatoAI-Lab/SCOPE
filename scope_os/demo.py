"""Run the CPU workflow on fixed-seed random tensors for software testing."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .data.datasets import SEQUENCES
from .evaluation.survival import evaluate
from .predict import predict
from .preprocessing.manifest import build_patient_manifest
from .training.engine import train


def prepare_demo_inputs(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    cfg = {
        "sequences": list(SEQUENCES),
        "model": {
            "backbone": "tiny_demo",
            "feature_dim": 4,
            "embedding_dim": 12,
            "slide_dim": 8,
            "attention_dim": 6,
        },
        "training": {
            "seed": 17,
            "batch_size": 5,
            "pathology_epochs": 2,
            "pathology_lr": 0.002,
            "mri_epochs": 2,
            "fine_tune": True,
            "head_lr": 0.002,
            "backbone_lr": 0.001,
            "weight_decay": 0.0001,
            "alignment_weight": 0.1,
            "gamma": 3.0,
            "clinical_penalty": 0.01,
        },
    }
    (folder / "demo.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    rng = np.random.default_rng(502)
    cohort, images, slides = [], [], []
    for i in range(64):
        pid = f"example_{i:03d}"
        split = "train" if i < 32 else "test"
        cohort.append(
            {
                "patient_id": pid,
                "center": "DEMO",
                "split": split,
                "os_months": int(rng.integers(3, 91)),
                "death": int(i % 3 != 0),
                "diameter_cm": float(rng.uniform(1, 9)),
                "tumour_count": 1 + i % 2,
                "afp_ng_ml": float(rng.lognormal(3.0, 1.0)),
                "albi_score": -2.8 + 0.03 * (i % 17),
            }
        )
        paths = {"patient_id": pid}
        for seq in SEQUENCES:
            paths[seq] = f"{pid}_{seq}.npy"
            np.save(folder / paths[seq], rng.normal(size=(6, 8, 8)).astype("float32"))
        images.append(paths)
        if split == "train":
            for s in range(1 + i % 3):
                name = f"{pid}_he{s}.npy"
                np.save(folder / name, rng.normal(size=8).astype("float32"))
                slides.append({"patient_id": pid, "stain": "he", "embedding_path": name})
    for name, records in [("cohort", cohort), ("images", images), ("slides", slides)]:
        pd.DataFrame(records).to_csv(folder / f"{name}.csv", index=False)
    manifest = folder / "manifest.csv"
    build_patient_manifest(
        folder / "images.csv", folder / "cohort.csv", folder / "slides.csv", manifest
    )
    records = pd.read_csv(manifest)
    test = records.loc[records.split == "test"]
    test.drop(columns=["split", "center", "he_slide_embeddings", "os_months", "death"]).to_csv(
        folder / "preoperative.csv", index=False
    )
    test[["patient_id", "center", "os_months", "death"]].to_csv(folder / "followup.csv", index=False)
    return manifest


def run_demo(folder):
    folder = Path(folder)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        manifest = prepare_demo_inputs(folder)
        ckpt = train(manifest, folder / "demo.yaml", folder / "model")
        pred = folder / "predictions.csv"
        predict(folder / "preoperative.csv", ckpt, pred)
        evaluate(pred, folder / "followup.csv", folder / "evaluation")
    finally:
        torch.set_num_threads(previous)
    print(f"Software check only. Random tensors and labels. Output: {folder.resolve()}")
