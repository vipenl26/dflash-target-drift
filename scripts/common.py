import json
import os
from pathlib import Path
from workspace_paths import load_workspace

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = load_workspace(ROOT)
MODELS = WORKSPACE.models
DATA = WORKSPACE.data
BASE = MODELS / 'Qwen3-4B'
DRAFT = MODELS / 'Qwen3-4B-DFlash-b16'
# Set these before importing datasets/transformers.
os.environ.setdefault('HF_HOME', str(DATA / 'hf'))
os.environ.setdefault('HF_DATASETS_CACHE', str(DATA / 'hf' / 'datasets'))
os.environ.setdefault('HF_MODULES_CACHE', str(ROOT / 'artifacts' / 'hf_modules'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')


def model_source(name):
    """Immutable model identity, resolved to this machine's storage root."""
    record = json.loads((ROOT/'configs/model-sources.json').read_text())[name]
    return dict(record, local_dir=str(MODELS/name))


def checkpoint_link(name, target=None, replace=False):
    """Create a relocatable convenience link; never replace a real directory."""
    if not name or Path(name).name != name or name in {'.', '..'}:
        raise ValueError('Checkpoint name must be one path component')
    target = Path(target or MODELS/'target-drift'/name).resolve()
    if not target.is_dir():
        raise FileNotFoundError(target)
    link = ROOT/'checkpoints'/name
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        if not replace or not link.is_symlink():
            raise FileExistsError(link)
        link.unlink()
    link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=True)
    return link


def vendor_revision():
    """Verify the vendored decoder without requiring a Git checkout."""
    import hashlib
    source = json.loads((ROOT/'configs/dflash-source.json').read_text())
    for relative, expected in source['sha256'].items():
        actual = hashlib.sha256((ROOT/'third_party/dflash'/relative).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f'Vendored DFlash source changed: {relative}')
    return source['revision']


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def load_target(adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa', device_map={'': 'cuda:0'},
    )
    if adapter and (Path(adapter) / FULL_LAYERS_FILE).exists():
        load_full_layers(model, adapter)
    elif adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    return model, tokenizer


FULL_LAYERS_FILE = 'full_layers.safetensors'
FULL_LAYERS_META = 'full_layers.json'


def full_layer_switch(model, layer_ids):
    """Give a plain causal LM the two PEFT methods the pipeline calls.

    Every weight of the listed decoder layers is trainable; the original copies stay on the device.
    `model.disable_adapter()` swaps the originals in for the duration of the block, so the reference
    forward is the original target. `model.merge_and_unload()` returns the model: there is nothing to merge.
    Call this before the trained weights are loaded or changed.
    """
    import contextlib
    import torch
    layer_ids = [int(i) for i in layer_ids]
    layers = model.model.layers
    pairs = [(p, p.detach().clone()) for i in layer_ids for p in layers[i].parameters()]

    @contextlib.contextmanager
    def disable_adapter():
        with torch.no_grad():
            current = [p.detach().clone() for p, _ in pairs]
            for p, original in pairs:
                p.copy_(original)
        try:
            yield
        finally:
            with torch.no_grad():
                for (p, _), c in zip(pairs, current):
                    p.copy_(c)

    model.disable_adapter = disable_adapter
    model.merge_and_unload = lambda **kwargs: model
    model.full_layers = layer_ids
    return pairs


def full_layer_tensors(model, layer_ids):
    return {f'model.layers.{i}.{n}': p for i in layer_ids for n, p in model.model.layers[i].named_parameters()}


def save_full_layers(model, directory, extra=None):
    """Write the trained layers beside a training record; the directory stands in for a PEFT adapter."""
    from safetensors.torch import save_file
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().cpu().contiguous() for k, v in full_layer_tensors(model, model.full_layers).items()}
    save_file(tensors, str(directory / FULL_LAYERS_FILE))
    write_json(directory / FULL_LAYERS_META, dict(layers=list(model.full_layers), base=BASE.name,
                                                  parameters=sum(v.numel() for v in tensors.values())))
    if extra is not None:
        write_json(directory / 'training-record.json', extra)


def load_full_layers(model, directory):
    """Load trained layers into a fresh base model and attach the reference switch."""
    from safetensors.torch import load_file
    directory = Path(directory)
    meta = json.loads((directory / FULL_LAYERS_META).read_text())
    if meta['base'] != BASE.name:
        raise ValueError(f"{directory} was trained on {meta['base']}, not {BASE.name}")
    full_layer_switch(model, meta['layers'])
    tensors = load_file(str(directory / FULL_LAYERS_FILE))
    expected = full_layer_tensors(model, meta['layers'])
    if set(tensors) != set(expected):
        raise ValueError(f'{directory} does not hold exactly layers {meta["layers"]}')
    import torch
    with torch.no_grad():
        for k, v in tensors.items():
            expected[k].copy_(v.to(expected[k].device, expected[k].dtype))
    return model
