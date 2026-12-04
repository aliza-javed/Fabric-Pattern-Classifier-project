"""End-to-end check: make tiny demo data, train for 1 epoch, then predict."""
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model import build_model, load_checkpoint  # noqa: E402
from predict import predict  # noqa: E402


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True, capture_output=True)


def test_model_output_shape():
    model = build_model(num_classes=5, pretrained=False).eval()
    out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 5)


def test_frozen_backbone_only_trains_last_layer():
    model = build_model(num_classes=5, pretrained=False, freeze_backbone=True)
    assert not any(p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier[-1].parameters())


def test_train_then_predict(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    run("make_demo_data.py", "--out", str(data), "--per-class", "6")
    run("train.py", "--data", str(data), "--out", str(out),
        "--epochs", "1", "--no-pretrained", "--batch-size", "8")

    for name in ("model.pt", "metrics.json", "confusion_matrix.png", "training_curve.png"):
        assert (out / name).exists()

    model, classes = load_checkpoint(out / "model.pt")
    assert classes == ["checked", "embroidered", "floral", "plain", "striped"]

    results = predict(data / "plain" / "plain_000.jpg", model, classes)
    assert len(results) == 3
    assert abs(sum(p for _, p in results)) <= 1.0001
