"""Integration checks using temporary test fixtures."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from scope_os.data.datasets import SEQUENCES, MRIData, clinical, outcomes, read_rows, slide_bags
from scope_os.demo import run_demo
from scope_os.evaluation.survival import evaluate
from scope_os.models.clinical import fit_clinical
from scope_os.models.pathology_gigapath import PathologyReferenceModel
from scope_os.models.scope import ScopeMRI
from scope_os.predict import predict
from scope_os.preprocessing.manifest import build_patient_manifest
from scope_os.training.engine import train


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    torch.set_num_threads(1)
    folder = tmp_path_factory.mktemp("workflow") / "demo"
    run_demo(folder)
    return folder


def test_heldout_inference_without_slides_or_outcomes(demo, tmp_path):
    ckpt = demo / "model/scope.pt"
    state = torch.load(ckpt, weights_only=True, map_location="cpu")
    assert not any("alignment" in k or "teacher" in k for k in state["mri"])
    assert "teacher" not in state
    assert (demo / "model/teacher.training-only.pt").is_file()
    assert state["clinical"]["features"] == [
        "mri_score",
        "diameter_cm",
        "tumour_count>=2",
        "ln(afp_ng_ml)",
        "albi_score",
    ]
    assert len(state["clinical"]["coefficients"]) == 5
    audit = json.loads((demo / "model/training.local.json").read_text())
    assert audit["n_train"] == 32 and audit["alignment"] == "paired"
    pre = read_rows(demo / "preoperative.csv")
    assert not {"os_months", "death", "he_slide_embeddings"}.intersection(pre.columns)
    pred = predict(demo / "preoperative.csv", ckpt, tmp_path / "new.csv", batch_size=4)
    for key, cut in (
        ("SCOPE-MRI", state["mri_cutoff"]),
        ("SCOPE-Clinical", state["clinical"]["cutoff"]),
    ):
        np.testing.assert_array_equal(pred[key + "_group"] == "high", pred[key] > cut)
    pre[["patient_id", *SEQUENCES]].to_csv(tmp_path / "mri.csv", index=False)
    mri = predict(tmp_path / "mri.csv", ckpt, tmp_path / "scores.csv", mri_only=True)
    assert "SCOPE-Clinical" not in mri
    np.testing.assert_allclose(mri["SCOPE-MRI"], pred["SCOPE-MRI"], atol=1e-6)
    metrics = pd.read_csv(demo / "evaluation/performance.csv")
    assert set(metrics.model) == {"SCOPE-MRI", "SCOPE-Clinical"} and metrics.n.eq(32).all()
    assert metrics.auc_60m.notna().all()
    assert (demo / "evaluation/km.csv").is_file()


def test_no_train_id_leakage_and_strict_join(demo, tmp_path):
    rows = read_rows(demo / "preoperative.csv")
    rows.loc[0, "patient_id"] = "EXAMPLE_000"
    rows.to_csv(tmp_path / "dup.csv", index=False)
    with pytest.raises(ValueError, match="training IDs"):
        predict(tmp_path / "dup.csv", demo / "model/scope.pt", tmp_path / "scores.csv")
    with pytest.raises(ValueError, match="match exactly"):
        evaluate(tmp_path / "dup.csv", demo / "followup.csv", tmp_path / "eval")
    with pytest.raises(ValueError, match="restricted"):
        fit_clinical(read_rows(demo / "manifest.csv"), np.zeros(64))
    slides = pd.read_csv(demo / "slides.csv")
    slides.loc[0, "patient_id"] = "example_032"
    slides.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="exactly the training patients"):
        build_patient_manifest(
            demo / "images.csv", demo / "cohort.csv", tmp_path / "bad.csv", tmp_path / "merged.csv"
        )


@pytest.mark.parametrize("mode", ["none", "shuffled"])
def test_alignment_ablations(demo, tmp_path, mode):
    rows = read_rows(demo / "manifest.csv")
    if mode == "none":
        rows = rows.drop(columns="he_slide_embeddings")
    rows.to_csv(tmp_path / "fit.csv", index=False)
    train(
        tmp_path / "fit.csv",
        demo / "demo.yaml",
        tmp_path / "model",
        alignment=mode,
        with_clinical=False,
    )
    assert (tmp_path / "model/teacher.training-only.pt").exists() == (mode == "shuffled")
    info = json.loads((tmp_path / "model/training.local.json").read_text())
    assert info["alignment"] == mode
    assert (info["mri_loss"][0]["alignment"] > 0) == (mode == "shuffled")


def test_patient_ids_and_covariates(tmp_path):
    p = tmp_path / "ids.csv"
    p.write_text("patient_id,split\n001,train\n002,test\n")
    assert list(read_rows(p).patient_id) == ["001", "002"]
    p.write_text("patient_id,split\n001,train\n001,test\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_rows(p)
    rows = pd.DataFrame(
        {
            "diameter_cm": [4.0, 2.0],
            "tumour_count": [1, 3],
            "afp_ng_ml": [1.0, np.e],
            "albi_score": [-2.5, -1.8],
        }
    )
    np.testing.assert_allclose(clinical(rows), [[4.0, 0.0, 0.0, -2.5], [2.0, 1.0, 1.0, -1.8]])
    rows.loc[0, "afp_ng_ml"] = 0
    with pytest.raises(ValueError):
        clinical(rows)
    with pytest.raises(ValueError):
        outcomes(pd.DataFrame({"os_months": [0.1], "death": [2]}))
    with pytest.raises(ValueError, match="DWI"):
        MRIData(pd.DataFrame({"T1WI": ["a"], "T2WI": ["b"]}), tmp_path)


def test_mixed_slide_counts_and_patient_mismatch(tmp_path):
    for i in range(3):
        torch.save(
            {"patient_id": "p1" if i == 0 else "p2", "embedding": torch.randn(5)}, tmp_path / f"{i}.pt"
        )
    rows = pd.DataFrame({"patient_id": ["p1", "p2"], "he_slide_embeddings": ["0.pt", "1.pt;2.pt"]})
    x, mask = slide_bags(rows, tmp_path, 5)
    net = PathologyReferenceModel(5, 8, 4)
    pred = net(x, mask)
    assert pred["slide_attention"][0, 1].item() == 0
    torch.testing.assert_close(pred["slide_attention"].sum(-1), torch.ones(2))
    with pytest.raises(ValueError, match="at least one"):
        net(x, mask & False)
    rows.loc[0, "patient_id"] = "p9"
    with pytest.raises(ValueError, match="Mismatched patient"):
        slide_bags(rows, tmp_path, 5)


def test_external_adapter_with_stub(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "fixture_mars.py").write_text(
        "from torch import nn\ndef build(): return nn.Conv3d(1,4,1)\n"
    )
    ckpt = tmp_path / "weights.pt"
    backbone = torch.nn.Conv3d(1, 4, 1)
    torch.save({"state_dict": {"module." + k: v for k, v in backbone.state_dict().items()}}, ckpt)
    cfg = {
        "backbone": "mars",
        "mars_repo": str(tmp_path),
        "mars_factory": "fixture_mars:build",
        "mars_checkpoint": str(ckpt),
        "feature_dim": 4,
        "embedding_dim": 9,
    }
    model = ScopeMRI(cfg)
    assert tuple(model.encoders) == SEQUENCES
    assert len({m.weight.data_ptr() for m in model.encoders.values()}) == 6
    for m in model.encoders.values():
        torch.testing.assert_close(m.weight, backbone.weight)
    assert model(torch.rand(2, 6, 1, 5, 6, 7))["embedding"].shape == (2, 9)
    with pytest.raises(ValueError, match="MRI shape"):
        model(torch.rand(2, 5, 1, 5, 6, 7))
    torch.save({"wrong": torch.ones(1)}, ckpt)
    with pytest.raises(RuntimeError):
        ScopeMRI(cfg)


def test_catch_reused_image_on_other_split(demo, tmp_path):
    images = pd.read_csv(demo / "images.csv")
    images.loc[32, "T1WI"] = images.loc[0, "T1WI"]
    images.to_csv(tmp_path / "reused.csv", index=False)
    with pytest.raises(ValueError, match="Repeated MRI tensor"):
        build_patient_manifest(
            tmp_path / "reused.csv", demo / "cohort.csv", None, tmp_path / "output.csv"
        )
