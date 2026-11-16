# Storage and server transfer

For the CTCE experiment, use the [complete experiment file](ctce-v1-experiment.md).
It includes this guide and the full coding and experiment instructions.

Measured on 18 October 2026. These changes prepare the existing code for transfer.
The CTCE H100 trainer is still an implementation specification. No H100 training
or GPU compatibility test was run for this change.

## Disk space

The files needed for this project use **9.16 GiB**. The current `viplol` Conda
environment uses approximately **6.9 GiB** more. Allow at least **20 GiB** to
copy the present state and install a similar environment, without a new run.

| Present files | Size |
|---|---:|
| Qwen3-4B snapshot | 7.507 GiB |
| DFlash snapshot | 1.001 GiB |
| Saved adapters and training states | 0.225 GiB |
| Project datasets and caches | 0.392 GiB |
| Reports, artifacts, local checkpoints, and source | About 0.030 GiB |
| Total, excluding the environment | 9.155 GiB |

These are logical file sizes. Links are not counted twice. Filesystem allocation
can differ. The shared data directory also has ImageNet data for other work.
Do not copy that directory in full for this experiment.

For one planned CTCE run on **4–8 H100 80 GB GPUs**, reserve **150 GiB of free
disk space** before transfer and installation. This is a storage allowance,
not a measured CTCE result. GPU memory and disk space are separate quantities.

| Planned allocation | Allowance |
|---|---:|
| Target, drafter, and existing adapters | 10 GiB |
| Environment, package downloads, and install cache | 20 GiB |
| Training datasets and dataset cache | 20 GiB |
| Rollouts, checked continuations, token records, and replay | 30 GiB |
| Development/final benchmark outputs and logs | 10 GiB |
| LoRA checkpoints, optimizer state, and resume metadata | 1 GiB |
| At most two optional merged model exports | 16 GiB |
| Temporary files and reserve | 43 GiB |
| Total | 150 GiB |

Share the immutable model files and dataset cache across workers on one node.
Do not create a complete copy for each GPU. Separate worker output shards.
For separate servers with local disks, each server needs its own model and
environment storage. Rollout and cache sizes depend on record formats, context
lengths, candidate yield, and retention. Measure these during the initial profile.

Store token IDs and compact scores. Do not save full-vocabulary logits by
default. For example, 10 million rows × 151,936 vocabulary entries × 2 bytes
requires about **2.76 TiB**, before metadata. FP32 needs twice that space.
Compute reference logits in chunks during training. Delete disposable scratch
files only after their required records are saved. Keep selected adapters,
resume states, split manifests, checks, and benchmark evidence.

Inspect current usage with:

```bash
conda run -n viplol python scripts/manage_workspace.py storage
```

This command excludes the environment and unrelated projects. It does not follow
symbolic links. Keep configured storage roots separate to avoid double counting.

## Module boundaries

| Module or directory | Responsibility |
|---|---|
| `scripts/workspace_paths.py` | Resolve machine paths; standard library only; no downloads or directory creation. |
| `workspace.local.json` | Optional machine settings; excluded from source bundles and Git. |
| `configs/model-sources.json` | Pinned model identities, independent of installation paths. |
| `configs/dflash-source.json` | Vendored DFlash revision and file hashes; no Git executable needed at runtime. |
| `scripts/common.py` | Shared paths, model loading, JSON output, and relative checkpoint links. |
| `scripts/manage_workspace.py` | Path display, disk report, file checks, source packaging, link repair, and script launch. |
| `scripts/*loss.py`, `scripts/speculation.py` | Loss and decoding code. |
| `scripts/*training.py`, evaluation scripts | Existing experiment implementations. |
| `configs/` | Experiment settings, separate from machine storage settings. |
| `models/` and `data/` outside the repository | Large runtime inputs and model outputs. |
| Repository `results/`, `artifacts/`, `checkpoints/` | Reports, job records, and convenience links or local checkpoints. |

Keep new CTCE data, loss, training, orchestration, and reporting modules separate,
as specified in the [CTCE instructions](checked-token-ce-h100-coding-instructions.md).
Import the shared path resolver. Do not add usernames, host paths, fixed GPU
counts, or local Conda executable paths to experiment code.

## Path configuration

The default layout works without a configuration file:

```text
work/
  target-drift/                 # This source tree
  models/
    Qwen3-4B/
    Qwen3-4B-DFlash-b16/
    target-drift/               # Adapter runs
  data/
    target-drift/               # Datasets, caches, and run data
```

On the present machine, these defaults match `AGENTS.md`:
`/home/vipen/Documents/viplol/models` and
`/home/vipen/Documents/viplol/data/target-drift`.

On another server, copy `workspace.example.json` to `workspace.local.json`.
Set a common storage parent, for example:

```json
{"storage": "/scratch/target-drift-work"}
```

This selects `/scratch/target-drift-work/models` and
`/scratch/target-drift-work/data/target-drift`. Independent overrides also work:

```json
{"models": "/mnt/weights", "data": "/mnt/datasets/target-drift"}
```

Resolution order for each field is: environment variable, local JSON field,
default. Variables are `TD_STORAGE`, `TD_MODELS`, and `TD_DATA`. **`TD_DATA`
names the project data directory itself**, including `target-drift` if used.
`TD_WORKSPACE_CONFIG` selects another JSON configuration file. JSON relative
paths use that file's directory. Environment relative paths use the code root.
Neither depends on the shell's current directory.

Existing `HF_HOME`, `HF_DATASETS_CACHE`, and `HF_MODULES_CACHE` environment
overrides remain effective. Remove stale overrides when moving machines.
Reports and job artifacts remain under the code root; their paths are not
independently configurable in the existing scripts.

## Create and transfer the source bundle

From the current repository:

```bash
conda run -n viplol python scripts/manage_workspace.py bundle --output dist/target-drift-source.tar.gz
```

The command refuses to replace an existing archive. Use a new filename for a
later bundle. It includes source, configuration, tests, documentation, and the
vendored DFlash code. It excludes model weights, datasets, run outputs, Git
metadata, Python caches, and machine configuration. A SHA-256 manifest detects
changed or missing source files after extraction.

Transfer that archive with the following directories when their contents are
needed. Preserve the directory structure and symbolic links.

- Required model snapshots: `models/Qwen3-4B` and `models/Qwen3-4B-DFlash-b16`.
- Saved adapters: `models/target-drift`.
- Project data: `data/target-drift`, including its manifests and cache.
- Historical results: repository `results`, `artifacts`, and `checkpoints`.

An archive containing source alone is sufficient for a fresh setup that will
download its inputs. It is not a backup of completed experiments. Do not copy
the Conda environment as the installation method; recreate it on the new host.

## Set up the destination

Use a Linux server with a suitable NVIDIA driver. Extract the source archive
into the chosen work directory, then run these commands from `target-drift`:

```bash
conda env create -f environment.yml
conda activate viplol
python scripts/manage_workspace.py verify-bundle
python scripts/manage_workspace.py show
python scripts/manage_workspace.py relink-checkpoints
python scripts/manage_workspace.py relink-checkpoints --apply
python scripts/manage_workspace.py check
python -m unittest discover -s tests -p 'test_*.py'
```

Use the existing `viplol` environment if it already has the required packages.
`environment.yml` pins Python and the main packages; it is not a complete
transitive lock. Check the installed CUDA build and driver on the destination.
Save a resolved environment lock for the actual H100 run after its smoke tests.
The code-test sandbox also needs the Linux `bwrap` executable and usable user
namespaces. The file check does not test CUDA, the sandbox, full weight hashes,
or GPU performance.

The link command repairs only links whose model directories exist. It refuses
to replace real checkpoint directories. Relative links survive a move of the
whole default layout. Run link repair again if code and models move separately.
Old absolute paths in historical reports are provenance, not current settings.
Keep those reports unchanged.

If models or datasets were not transferred, use the existing setup scripts:

```bash
python scripts/manage_workspace.py run download_models.py
python scripts/manage_workspace.py run prepare_data.py
```

Check the displayed roots before downloading. New downloads use pinned model
identities from `configs/model-sources.json`. Historical artifact manifests
are no longer used to choose installation paths.

## Launch and resume limits

The launcher uses the active Python interpreter and sets the working directory
to the code root. It forwards script arguments unchanged. Thus a command can
run from any shell directory, for example on a destination where the code is
installed at `/srv/work/target-drift`:

```bash
conda run -n viplol python /srv/work/target-drift/scripts/manage_workspace.py run evaluate_quality.py --limit 4 --output results/base-smoke.json
```

Run GPU smoke tests before a full experiment. The existing loaders use one
visible GPU; select it with `CUDA_VISIBLE_DEVICES`. CTCE DDP and resource
orchestration still need implementation. This path refactor does not add them.

For a new run, use a new run name and review the configuration. Historical MDPD
configurations can contain expired Unix deadlines and bootstrap run names.
Do not launch a copied historical config without checking those fields.

Copying saved states does not create training resume support. Existing prefix
and MDPD runs do not provide complete optimizer-step resume across arbitrary
phases. Use their documented continuation behavior. CTCE must save portable
relative artifact references and model/data hashes, then prove exact resume
with a test before a long run. This remains a CTCE implementation requirement.
