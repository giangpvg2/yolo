"""Custom P2 -> P3 detail transfer and context-gated modules for Direction B."""

import torch
import torch.nn as nn
from ultralytics.nn.modules import Conv


class P2Downsample(nn.Module):
    """Phase-preserving P2 -> P3 compression via PixelUnshuffle(2) and 1x1 projection."""

    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.unshuffle = nn.PixelUnshuffle(2)
        self.proj = Conv(c1 * 4, c2, k=1, s=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.unshuffle(x))


class _BaseP2P3Fusion(nn.Module):
    """Shared P2 -> P3 detail extraction and near-identity residual fusion."""

    def __init__(self, c1: int, c2: int, init_scale: float = 1e-3):
        super().__init__()
        if c1 != c2 * 2:
            raise ValueError(f"Expected concatenated [P3, P2_proj] with {c2 * 2} channels, got {c1}")
        self.c2 = c2
        self.detail_dw = Conv(c2, c2, k=3, s=1, g=c2)
        self.detail_pw = Conv(c2, c2, k=1, s=1)
        self.res_scale = nn.Parameter(torch.full((1, c2, 1, 1), float(init_scale)))

    def _extract_detail(self, x_p2: torch.Tensor) -> torch.Tensor:
        return self.detail_pw(self.detail_dw(x_p2))

    def _gate_signal(self, x_p3: torch.Tensor, detail: torch.Tensor) -> torch.Tensor | None:
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_p3, x_p2 = x[:, : self.c2], x[:, self.c2 :]
        detail = self._extract_detail(x_p2)
        gate = self._gate_signal(x_p3, detail)
        if gate is not None:
            detail = detail * gate
        return x_p3 + self.res_scale * detail


class P2P3Transfer(_BaseP2P3Fusion):
    """B2-Transfer: ungated P2 -> P3 residual detail transfer."""


class _SpatialGateNet(nn.Module):
    """Lightweight spatial gate producing a (B, 1, H, W) modulation map."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.reduce = Conv(channels, hidden, k=3, s=1)
        self.logits = nn.Conv2d(hidden, 1, kernel_size=1, bias=True)
        self.act = nn.Sigmoid()

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        return self.act(self.logits(self.reduce(context)))


class P2P3Gated(_BaseP2P3Fusion):
    """B3-Gated: P2 -> P3 detail transfer gated by P3_fpn context."""

    def __init__(self, c1: int, c2: int, reduction: int = 4, init_scale: float = 1e-3):
        super().__init__(c1, c2, init_scale=init_scale)
        self.gate_net = _SpatialGateNet(c2, reduction=reduction)

    def _gate_signal(self, x_p3: torch.Tensor, detail: torch.Tensor) -> torch.Tensor:
        return self.gate_net(x_p3)


class P2P3CapMatched(_BaseP2P3Fusion):
    """Capacity-matched control: identical gate architecture driven by P2 detail only."""

    def __init__(self, c1: int, c2: int, reduction: int = 4, init_scale: float = 1e-3):
        super().__init__(c1, c2, init_scale=init_scale)
        self.gate_net = _SpatialGateNet(c2, reduction=reduction)

    def _gate_signal(self, x_p3: torch.Tensor, detail: torch.Tensor) -> torch.Tensor:
        return self.gate_net(detail)


CUSTOM_MODULES = (P2Downsample, P2P3Transfer, P2P3Gated, P2P3CapMatched)
_CUSTOM_BY_NAME = {cls.__name__: cls for cls in CUSTOM_MODULES}
_ORIG_PARSE_MODEL = None


def _parse_model_with_direction_b(d: dict, ch: list, verbose: bool = True):
    """Delegate standard YAMLs untouched; substitute Direction B modules cleanly."""
    all_layers = list(d.get("backbone", [])) + list(d.get("head", []))
    custom_positions = {}
    for idx, layer in enumerate(all_layers):
        module_name = layer[2]
        if isinstance(module_name, str) and module_name in _CUSTOM_BY_NAME:
            custom_positions[idx] = (_CUSTOM_BY_NAME[module_name], list(layer[3]))
    if not custom_positions:
        return _ORIG_PARSE_MODEL(d, ch, verbose=verbose)

    import copy

    proxy = copy.deepcopy(d)
    n_backbone = len(proxy.get("backbone", []))
    for idx, (_, orig_args) in custom_positions.items():
        target = proxy["backbone"][idx] if idx < n_backbone else proxy["head"][idx - n_backbone]
        target[2] = "Conv"
        target[3] = [orig_args[0]]

    model_seq, save = _ORIG_PARSE_MODEL(proxy, ch, verbose=verbose)
    for idx, (cls, orig_args) in custom_positions.items():
        proxy_conv = model_seq[idx]
        c1 = proxy_conv.conv.in_channels
        c2 = proxy_conv.conv.out_channels
        extra_args = orig_args[1:]
        custom_layer = cls(c1, c2, *extra_args)
        custom_layer.i = proxy_conv.i
        custom_layer.f = proxy_conv.f
        custom_layer.type = f"pipeline.modules.{cls.__name__}"
        custom_layer.np = sum(p.numel() for p in custom_layer.parameters())
        model_seq[idx] = custom_layer
    return model_seq, save


def register_custom_modules() -> None:
    """Register Direction B modules in Ultralytics model parser namespace."""
    global _ORIG_PARSE_MODEL
    from ultralytics.nn import tasks

    for cls in CUSTOM_MODULES:
        setattr(tasks, cls.__name__, cls)
    if _ORIG_PARSE_MODEL is None:
        _ORIG_PARSE_MODEL = tasks.parse_model
        tasks.parse_model = _parse_model_with_direction_b
