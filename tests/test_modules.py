import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

from pipeline.modules import (
    P2Downsample,
    P2P3CapMatched,
    P2P3Gated,
    P2P3Transfer,
    register_custom_modules,
)

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_YAMLS = {
    "B2-Transfer": ROOT / "configs/models/yolov8n-b2-transfer.yaml",
    "B3-Gated": ROOT / "configs/models/yolov8n-b3-gated.yaml",
    "B3-CapMatched": ROOT / "configs/models/yolov8n-b3-capmatched.yaml",
}


@pytest.fixture(autouse=True)
def _register():
    register_custom_modules()


@pytest.mark.parametrize("name,yaml_path", list(EXPERIMENT_YAMLS.items()))
def test_direction_b_keeps_three_heads_and_expected_shapes(name, yaml_path):
    model = YOLO(str(yaml_path))
    model.model.eval()
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        _, feats = model.model(x)
    assert len(feats) == 3, f"{name} must keep 3 detection heads [P3, P4, P5]"
    assert [tuple(f.shape) for f in feats] == [
        (1, 144, 80, 80),
        (1, 144, 40, 40),
        (1, 144, 20, 20),
    ]


def test_b3_gated_and_capmatched_have_identical_params_and_flops():
    m_gated = YOLO(str(EXPERIMENT_YAMLS["B3-Gated"])).model
    m_cap = YOLO(str(EXPERIMENT_YAMLS["B3-CapMatched"])).model
    params_gated = sum(p.numel() for p in m_gated.parameters())
    params_cap = sum(p.numel() for p in m_cap.parameters())
    assert params_gated == params_cap
    flops_gated = get_flops(m_gated, imgsz=640)
    flops_cap = get_flops(m_cap, imgsz=640)
    assert flops_gated == pytest.approx(flops_cap, rel=1e-6)


@pytest.mark.parametrize("cls", [P2P3Transfer, P2P3Gated, P2P3CapMatched])
def test_fusion_modules_start_near_identity_and_have_finite_gradients(cls):
    x_p3 = torch.randn(2, 64, 80, 80)
    x_p2 = torch.randn(2, 32, 160, 160)
    downsample = P2Downsample(32, 64)
    fusion = cls(128, 64, init_scale=1e-3)

    p2_proj = downsample(x_p2)
    assert p2_proj.shape == (2, 64, 80, 80)

    out = fusion(torch.cat([x_p3, p2_proj], dim=1))
    assert out.shape == x_p3.shape
    assert torch.isfinite(out).all()
    assert (out - x_p3).abs().mean().item() < 0.05

    loss = out.pow(2).mean()
    loss.backward()
    for name, param in list(downsample.named_parameters()) + list(fusion.named_parameters()):
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"


@pytest.mark.parametrize("name,yaml_path", list(EXPERIMENT_YAMLS.items()))
def test_full_model_forward_backward_and_clean_checkpoint_reload(name, yaml_path, tmp_path):
    model = YOLO(str(yaml_path))
    model.model.train()
    x = torch.randn(2, 3, 640, 640)
    feats = model.model(x)
    loss = sum(f.pow(2).mean() for f in feats)
    loss.backward()

    fusion_layer = model.model.model[18]
    for pname, param in fusion_layer.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"{name}: missing grad on {pname}"
            assert torch.isfinite(param.grad).all(), f"{name}: non-finite grad on {pname}"

    model.model.eval()
    ckpt_path = tmp_path / f"{name}.pt"
    torch.save({"model": model.model, "epoch": -1}, ckpt_path)
    reloaded = YOLO(str(ckpt_path))
    reloaded.model.eval()
    with torch.no_grad():
        _, orig_feats = model.model(x)
        _, reload_feats = reloaded.model(x)
    for f1, f2 in zip(orig_feats, reload_feats):
        assert torch.allclose(f1, f2, atol=1e-6)


@pytest.mark.parametrize("experiment", ["B2-Transfer", "B3-Gated", "B3-CapMatched"])
def test_train_cli_supports_direction_b_dry_run(experiment):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "train.py"), "--experiment", experiment, "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["baseline"] == experiment
    assert "yolov8n-" in payload["model"]


def test_train_cli_rejects_both_baseline_and_experiment():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "train.py"), "--baseline", "B0-Raw", "--experiment", "B2-Transfer", "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
