"""Exercise the patch code without importing WebUI or installing live hooks."""
import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def lbw(monkeypatch):
    path = Path(__file__).parents[1] / "scripts/lora_block_weight.py"
    tree = ast.parse(path.read_text())
    names = {"patch_owner", "patch_kind", "name_of", "patch_owners", "patch_index", "lbwn",
             "lbwrf", "ratiodealer", "step_weights", "repatch", "tag_new_patches"}
    tree.body = [
        node for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"BLOCKS", "BLOCKID26", "LORAS"})
    ]
    objects = SimpleNamespace(unet=SimpleNamespace(patches={}),
                              clip=SimpleNamespace(patcher=SimpleNamespace(patches={})))
    shared = SimpleNamespace(sd_model=SimpleNamespace(
        forge_objects_after_applying_lora=objects, forge_objects=objects))
    registry = SimpleNamespace(available_network_aliases={}, available_networks={},
                               forbidden_network_aliases={})
    monkeypatch.setitem(sys.modules, "networks", registry)
    scope = dict(os=os, reforge=True, shared=shared, devices=SimpleNamespace(device="cpu"))
    exec(compile(tree, str(path), "exec"), scope)
    return SimpleNamespace(**scope), objects, registry


@pytest.mark.parametrize("name", ["portrait", "alias", "portrait.v2"])
def test_missing_first_text_encoder(lbw, name):
    api, objects, registry = lbw
    filename = "/models/portrait.v2.safetensors" if "." in name else "/models/portrait.safetensors"
    registry.available_network_aliases[name] = SimpleNamespace(filename=filename)
    te = objects.clip.patcher
    key = "text_model.encoder.layers.0.weight"
    te.patches[key] = [(1, ("lora",), 1, None, None)]
    api.tag_new_patches(te, {}, filename)
    api.lbwrf(["style", name], [1, 1], [1, 1], [[0.2]*26, [0.8]*26], ["", ""], [0, 0])
    assert te.patches[key][0][0] == 0.8


def test_step_weights_same_basename_and_forbidden_alias(lbw):
    api, objects, registry = lbw
    filename = "/other/style.safetensors"
    registry.available_network_aliases["style"] = SimpleNamespace(filename=filename)
    registry.forbidden_network_aliases["style"] = True
    registry.available_networks["style"] = SimpleNamespace(filename="/models/style.safetensors")
    registry.available_network_aliases["second"] = SimpleNamespace(filename=filename)
    unet = objects.unet
    unet.unpatch_model = lambda device_to: None
    unet.patch_model = lambda: None
    key = "diffusion_model.input_blocks.0.weight"
    unet.patches[key] = [(1, ("lora",), 1, None, None, filename)]
    script = SimpleNamespace(namesf=["style", "second"], uf=[1, 1], stopsf=[None, 3])
    api.step_weights(script, 3, stop=True)
    assert unet.patches[key][0][0] == 0


def test_foreign_patch_keeps_strength(lbw):
    api, objects, registry = lbw
    registry.available_network_aliases["style"] = SimpleNamespace(filename="/models/style.safetensors")
    te = objects.clip.patcher
    key = "text_model.encoder.layers.0.weight"
    te.patches[key] = [(1, ("lora",), 1, None, None, "/other/style.safetensors")]
    api.lbwrf(["style"], [1], [1], [[0.2] * 26], [""], [0])
    assert te.patches[key][0][0] == 1


@pytest.mark.parametrize(("te", "unet"), [([0, 1], [1, 0]), ([1, 0], [0, 1]), ([1, 1], [1, 1])])
def test_repeated_file_with_alias(lbw, te, unet):
    api, objects, registry = lbw
    filename = "/models/portrait.safetensors"
    names = ["portrait", "alias"]
    registry.available_network_aliases = dict.fromkeys(names, SimpleNamespace(filename=filename))
    ratios = [0.2, 0.8]
    for patcher, strengths in [(objects.unet, unet), (objects.clip.patcher, te)]:
        for key in ["encoder.layer.0", "encoder.layer.1"]:
            patcher.patches[key] = [(s, ("lora",), 1, None, None, filename) for s in strengths if s]
    api.lbwrf(names, te, unet, [[r] * 26 for r in ratios], ["", ""], [0, 0])
    for patcher, strengths in [(objects.unet, unet), (objects.clip.patcher, te)]:
        assert len(patcher.patches) == 2
        for patches in patcher.patches.values():
            assert [p[0] for p in patches] == [r for r, s in zip(ratios, strengths) if s]


def test_stop_after_zero_block_removed(lbw):
    api, objects, registry = lbw
    filename = "/models/portrait.safetensors"
    names = ["portrait", "alias"]
    registry.available_network_aliases = dict.fromkeys(names, SimpleNamespace(filename=filename))
    unet = objects.unet
    key = "diffusion_model.input_blocks.0.weight"
    unet.is_dynamic = lambda: True
    unet.load_device = object()
    loads = []
    unet.partially_load = lambda device: loads.append((device, unet.patches_uuid, unet.patches[key][0][0]))
    unet.patches[key] = [(1, ("lora",), 1, None, None, filename)] * 2
    script = SimpleNamespace(namesf=names, uf=[1, 1], stopsf=[None, 3], lbw_indices={})
    api.lbwrf(names, [0, 0], script.uf, [[0] * 26, [0.8] * 26], ["", ""], [0, 0],
              retained=script.lbw_indices)
    assert [p[0] for p in unet.patches[key]] == [0.8]
    api.step_weights(script, 3, stop=True)
    assert [p[0] for p in unet.patches[key]] == [0]
    assert loads == [(unet.load_device, unet.patches_uuid, 0)]


@pytest.mark.parametrize("dynamic", [False, True], ids=["classic", "dynamic"])
@pytest.mark.parametrize("stop", [True, False], ids=["stop", "start"])
def test_step_weights_real_patcher(lbw, monkeypatch, dynamic, stop):
    """Set PYTHONPATH to the reForge checkout to exercise its actual patch/load methods."""
    pytest.importorskip("modules_forge", reason="requires the reForge checkout")
    import comfy.cli_args
    monkeypatch.setattr(comfy.cli_args.args, "cpu", True)
    import torch
    import comfy.model_management
    import comfy_aimdo.host_buffer
    from modules_forge.unet_patcher import DynamicUnetPatcher, UnetPatcher
    from comfy.weight_adapter.lora import LoRAAdapter

    api, objects, registry = lbw
    model = torch.nn.Module()
    # Above Comfy's 16 KiB preload cutoff so we exercise LowVramPatch.
    layer = torch.nn.Linear(80, 80, bias=False)
    torch.nn.init.zeros_(layer.weight)
    layer.comfy_cast_weights = False
    model.diffusion_model = torch.nn.Module()
    model.diffusion_model.input_blocks = torch.nn.ModuleList([layer])
    cpu = torch.device("cpu")
    unloads = []
    if dynamic:
        # Constructing with a CPU load device would silently return a classic
        # patcher. A meta target keeps the tensors on CPU without a live VBAR.
        monkeypatch.setattr(comfy_aimdo.host_buffer, "HostBuffer", lambda *args: object())
        monkeypatch.setattr(comfy.model_management, "pinned_hostbuf_size", lambda size: 0)
        unet = DynamicUnetPatcher(model, torch.device("meta"), cpu)
        unet._vbar_get = lambda create=False: None
        unet.partially_unload = lambda *args: unloads.append("weights")
        unet.partially_unload_ram = lambda *args: unloads.append("RAM")
    else:
        unet = UnetPatcher(model, cpu, cpu)
    objects.unet = unet
    assert unet.is_dynamic() == dynamic

    names = ["blender.v2.0", "3d-style-blender", "other"]
    filename = "/models/blender.v2.0.safetensors"
    registry.available_network_aliases = dict.fromkeys(names[:2], SimpleNamespace(filename=filename))
    registry.available_network_aliases["other"] = SimpleNamespace(filename="/models/other.safetensors")
    key = "diffusion_model.input_blocks.0.weight"
    # The first occurrence is TE-only. The other LoRA stays active throughout.
    adapter = LoRAAdapter(set(), (torch.ones(80, 1), torch.ones(1, 80), 1., None, None, None))
    for name in names[1:]:
        unet.add_patches({key: adapter}, filename=registry.available_network_aliases[name].filename)
    script = SimpleNamespace(namesf=names, uf=[0, 0.9, 1], lf=[[1] * 26, [0.5] * 26, [0.25] * 26],
                             ef=[""] * 3, is_flux=False, lbw_indices={},
                             startsf=[None, None if stop else 2, None], stopsf=[None, 4, None])
    api.lbwrf(names, [1, 0, 1], script.uf, script.lf, script.ef, script.startsf,
              retained=script.lbw_indices)

    def check_weight(expected):
        weight = layer.weight.detach().clone()
        if dynamic:
            weight = layer.weight_lowvram_function(weight)
        torch.testing.assert_close(weight, torch.full_like(weight, expected))
        assert model.current_weight_patches_uuid == unet.patches_uuid

    if dynamic:
        unet.partially_load(unet.load_device)
        layer._v_signature = object()  # stale resident weights must be invalidated
    else:
        unet.patch_model(device_to=cpu)
    check_weight(0.70 if stop else 0.25)
    before = unet.patches_uuid
    api.step_weights(script, 4 if stop else 2, stop=stop)
    check_weight(0.25 if stop else 0.70)
    assert unet.patches_uuid != before
    assert not unloads
    if dynamic:
        assert layer._v_signature is None
        assert model.device == unet.load_device
        # Repeated CFG evaluations must leave the refreshed cache intact.
        refreshed = unet.patches_uuid
        signature = layer._v_signature = object()
        api.step_weights(script, 4 if stop else 2, stop=stop)
        assert unet.patches_uuid == refreshed
        assert layer._v_signature is signature
        assert not unloads
        check_weight(0.25 if stop else 0.70)
