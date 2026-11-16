"""Download immutable snapshots to the shared model directory from AGENTS.md."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download
import common

ROOT = Path(__file__).resolve().parents[1]
for name in ('Qwen3-4B', 'Qwen3-4B-DFlash-b16'):
    manifest = common.model_source(name)
    # The recorded revision stays fixed when the workspace moves to a new host.
    manifest['local_dir'] = str(common.MODELS / name)
    print(f"Downloading {manifest['repo_id']} @ {manifest['revision']}", flush=True)
    snapshot_download(**manifest, allow_patterns=['*.json', '*.safetensors', '*.py', '*.txt', '*.jinja', 'README.md'], max_workers=3)
    print(f"Complete: {manifest['local_dir']}", flush=True)
