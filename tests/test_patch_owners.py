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
    unet.unpatch_model = lambda device_to: None
    unet.patch_model = lambda: None
    key = "diffusion_model.input_blocks.0.weight"
    unet.patches[key] = [(1, ("lora",), 1, None, None, filename)] * 2
    script = SimpleNamespace(namesf=names, uf=[1, 1], stopsf=[None, 3], lbw_indices={})
    api.lbwrf(names, [0, 0], script.uf, [[0] * 26, [0.8] * 26], ["", ""], [0, 0],
              retained=script.lbw_indices)
    assert [p[0] for p in unet.patches[key]] == [0.8]
    api.step_weights(script, 3, stop=True)
    assert [p[0] for p in unet.patches[key]] == [0]
