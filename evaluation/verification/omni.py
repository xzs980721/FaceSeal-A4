"""Offline adapter for the published active OmniGuard image-reference path.

No app/demo side effects, SD editor, dormant bit module, training or downloads.
Weights and shapes are strict. The public decoder accepts only the attacked
container; its global template/model assets are not per-image references.
"""

from __future__ import annotations
import ast
from pathlib import Path

import numpy as np


def wavelet_functions(source, *, cpu_iwt):
    import torch

    tree = ast.parse((Path(source) / "modules/Unet_common.py").read_text())
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in ("dwt_init", "iwt_init")
    ]
    if {n.name for n in nodes} != {"dwt_init", "iwt_init"}:
        raise ValueError("official wavelet definitions missing")
    changes = 0
    if cpu_iwt:

        class DeviceOnly(ast.NodeTransformer):
            def visit_Call(self, node):
                nonlocal changes
                node = self.generic_visit(node)
                if isinstance(node.func, ast.Attribute) and node.func.attr == "cuda":
                    if node.args or node.keywords:
                        raise ValueError("unexpected native CUDA call")
                    node.func.attr = "to"
                    node.args = [
                        ast.Attribute(
                            value=ast.Name(id="x", ctx=ast.Load()),
                            attr="device",
                            ctx=ast.Load(),
                        )
                    ]
                    changes += 1
                return node

        nodes = [DeviceOnly().visit(n) for n in nodes]
        if changes != 1:
            raise ValueError("only the official IWT allocation device may change")
    namespace = dict(torch=torch)
    code = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(code, "official_OmniGuard_wavelets", "exec"), namespace)
    return namespace["dwt_init"], namespace["iwt_init"], changes


def build_active(source, iwt):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from hinet import Hinet, InvertibleTransform

    tree = ast.parse((Path(source) / "model_invert.py").read_text())
    names = {"ResidualBlockNoBN", "PromptGenBlock", "PredictiveModuleMIMO_prompt"}
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
    if {n.name for n in nodes} != names:
        raise ValueError("active definitions missing")
    original = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Model"
    )
    forward = next(
        n
        for n in original.body
        if isinstance(n, ast.FunctionDef) and n.name == "forward"
    )
    constructor = ast.parse(
        """def __init__(self):
    super().__init__()
    self.model = Hinet()
    self.invert = InvertibleTransform()
    self.decodenet = PredictiveModuleMIMO_prompt(12, 36)
"""
    ).body[0]
    new = ast.ClassDef(
        name="Model",
        bases=original.bases,
        keywords=[],
        body=[constructor, forward],
        decorator_list=[],
    )
    nodes.append(new)
    namespace = dict(
        torch=torch,
        nn=nn,
        F=F,
        Hinet=Hinet,
        InvertibleTransform=InvertibleTransform,
        iwt=iwt,
    )
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
            "official_OmniGuard_active_graph",
            "exec",
        ),
        namespace,
    )
    return namespace["Model"]()


def load_models(source, image_weights, mask_weights, device):
    import torch
    from iml_vit_model import iml_vit_model

    dwt, iwt, adaptations = wavelet_functions(source, cpu_iwt=str(device) == "cpu")
    image_model = build_active(source, iwt)
    original = torch.load(image_weights, map_location="cpu", weights_only=True)
    if set(original) != {"opt", "net"}:
        raise ValueError("unexpected image checkpoint envelope")
    state, skipped = {}, []
    for name, value in original["net"].items():
        key = name.removeprefix("module.")
        if key.startswith("bm.") or "tmp_var" in key:
            skipped.append(name)
            continue
        if not torch.is_tensor(value) or key in state:
            raise ValueError("invalid active image key")
        state[key] = value
    if (len(state), len(skipped)) != (526, 358):
        raise ValueError("published active/dormant key counts changed")
    image_keys = image_model.load_state_dict(state, strict=True)
    mask_model = iml_vit_model(vit_pretrain_path=None)
    mask_checkpoint = torch.load(mask_weights, map_location="cpu", weights_only=True)
    # The safe conversion deliberately preserves the official `model` envelope.
    if not isinstance(mask_checkpoint, dict) or set(mask_checkpoint) != {"model"}:
        raise ValueError("official tensor-only model envelope required")
    mask_state = mask_checkpoint["model"]
    if len(mask_state) != 217 or not all(
        torch.is_tensor(v) for v in mask_state.values()
    ):
        raise ValueError("217 pure mask tensors required")
    mask_keys = mask_model.load_state_dict(mask_state, strict=True)
    for model in (image_model, mask_model):
        model.eval().requires_grad_(False)
        if not all(torch.isfinite(p).all().item() for p in model.parameters()):
            raise FloatingPointError("nonfinite official parameter")
        model.to(device)
    report = dict(
        image_active_keys=len(state),
        image_dormant_keys=len(skipped),
        mask_keys=len(mask_state),
        image_missing=list(image_keys.missing_keys),
        image_unexpected=list(image_keys.unexpected_keys),
        mask_missing=list(mask_keys.missing_keys),
        mask_unexpected=list(mask_keys.unexpected_keys),
        mask_envelope_key="model",
        image_parameters=sum(p.numel() for p in image_model.parameters()),
        mask_parameters=sum(p.numel() for p in mask_model.parameters()),
        all_frozen=all(
            not p.requires_grad
            for model in (image_model, mask_model)
            for p in model.parameters()
        ),
        all_eval=all(not model.training for model in (image_model, mask_model)),
        IWT_allocation_device_adaptations=adaptations,
        active_model_forward_unchanged=True,
        input_size=dict(image=512, localization=1024),
        dtype="float32",
    )
    return image_model, mask_model, dwt, iwt, report


def mask_preprocess(array01):
    """Native Pad(top-left,0) -> ImageNet Normalize -> Crop1024 -> CHW.

    Array is a float32 HWC recovered artifact/container, not necessarily clipped.
    Equivalent to the published explicit albu recipe, not training augmentations.
    """
    array01 = np.asarray(array01)
    if (
        array01.dtype != np.float32
        or array01.ndim != 3
        or array01.shape[2] != 3
        or not np.isfinite(array01).all()
    ):
        raise ValueError("finite float32 HWC required")
    h, w = array01.shape[:2]
    if h > 1024 or w > 1024:
        raise ValueError("native downsample must happen before normalization")
    padded = np.zeros((1024, 1024, 3), np.float32)
    padded[:h, :w] = array01 * 255
    mean = np.array([0.485, 0.456, 0.406], np.float32) * 255
    std = np.array([0.229, 0.224, 0.225], np.float32) * 255
    normalized = (padded - mean) * np.reciprocal(std)
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])
