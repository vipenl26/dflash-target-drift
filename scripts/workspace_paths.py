"""Machine-local storage configuration. No model imports or filesystem writes."""
import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Workspace:
    code: Path
    storage: Path
    models: Path
    data: Path

    def as_dict(self):
        return {name: str(getattr(self, name)) for name in self.__dataclass_fields__}


def load_workspace(code=None, environ=None):
    env = os.environ if environ is None else environ
    code = Path(code or Path(__file__).resolve().parents[1]).resolve()
    config_path = Path(env.get('TD_WORKSPACE_CONFIG', code/'workspace.local.json')).expanduser()
    if not config_path.is_absolute():
        config_path = code/config_path
    if 'TD_WORKSPACE_CONFIG' in env and not config_path.is_file():
        raise FileNotFoundError(f'Workspace configuration does not exist: {config_path}')
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    if not isinstance(config, dict) or set(config) - {'storage', 'models', 'data'}:
        raise ValueError('Workspace configuration accepts only storage, models, and data')

    def resolve(value, base):
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError('Workspace paths must be nonempty strings')
        path = Path(value).expanduser()
        return (path if path.is_absolute() else base/path).resolve()

    # Environment-relative paths use the code directory, never the shell CWD.
    # JSON-relative paths use the configuration directory.
    def choose(key, variable, fallback):
        if variable in env:
            return resolve(env[variable], code)
        if key in config:
            return resolve(config[key], config_path.parent)
        return fallback

    storage = choose('storage', 'TD_STORAGE', code.parent)
    return Workspace(code, storage, choose('models', 'TD_MODELS', storage/'models'),
                     choose('data', 'TD_DATA', storage/'data/target-drift'))
