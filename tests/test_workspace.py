"""Portability contracts: test a real source bundle from a different directory."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import common
from workspace_paths import load_workspace
from manage_workspace import bundle, directory_bytes, verify_bundle


class WorkspaceTests(unittest.TestCase):
    def test_default_and_override_paths_are_independent_of_cwd(self):
        with tempfile.TemporaryDirectory() as folder:
            code = Path(folder)/'code'; code.mkdir()
            ws = load_workspace(code, {})
            self.assertEqual(ws.models, Path(folder)/'models')
            self.assertEqual(ws.data, Path(folder)/'data/target-drift')
            (code/'workspace.local.json').write_text(json.dumps({'storage': '../scratch'}))
            ws = load_workspace(code, {'TD_MODELS': '../weights'})
            self.assertEqual(ws.models, Path(folder)/'weights')
            self.assertEqual(ws.data, Path(folder)/'scratch/data/target-drift')

    def test_external_config_relative_paths_and_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder)/'machine.json'
            config.write_text(json.dumps({'data': 'dataset'}))
            ws = load_workspace(environ={'TD_WORKSPACE_CONFIG': str(config)})
            self.assertEqual(ws.data, Path(folder)/'dataset')
            with self.assertRaises(FileNotFoundError):
                load_workspace(environ={'TD_WORKSPACE_CONFIG': str(config)+'-missing'})
            config.write_text('{"modles": "typo"}')
            with self.assertRaises(ValueError):
                load_workspace(environ={'TD_WORKSPACE_CONFIG': str(config)})

    def test_checkpoint_links_survive_whole_tree_move_and_keep_real_directories(self):
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder)/'before'
            root, models = parent/'code', parent/'models'
            target = models/'target-drift/run'; target.mkdir(parents=True)
            with patch.object(common, 'ROOT', root), patch.object(common, 'MODELS', models):
                link = common.checkpoint_link('run')
                self.assertFalse(os.path.isabs(os.readlink(link)))
                self.assertEqual(link.resolve(), target)
                common.checkpoint_link('run', replace=True)
                real = root/'checkpoints/real'; real.mkdir()
                with self.assertRaises(FileExistsError):
                    common.checkpoint_link('real', target, replace=True)
                with self.assertRaises(ValueError):
                    common.checkpoint_link('../escape', target)
            moved = Path(folder)/'after'; parent.rename(moved)
            self.assertTrue((moved/'code/checkpoints/run').is_dir())

    def test_storage_does_not_count_symlinked_models_twice(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'weights').write_bytes(b'12345')
            (root/'alias').symlink_to(root/'weights')
            self.assertEqual(directory_bytes(root), 5)

    def test_bundle_runs_without_git_runtime_artifacts_or_local_config(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'source.tar.gz'
            bundle(common.ROOT, output)
            with self.assertRaises(FileExistsError):
                bundle(common.ROOT, output)
            with tarfile.open(output) as archive:
                names = archive.getnames()
                self.assertFalse(any('/.git/' in n or '/artifacts/' in n or '/results/' in n
                                     or n.endswith('workspace.local.json') for n in names))
                archive.extractall(Path(folder)/'moved', filter='data')
            root = Path(folder)/'moved/target-drift'
            self.assertTrue(verify_bundle(root)['ok'])
            env = {k: v for k, v in os.environ.items() if not k.startswith('TD_')}
            command = [sys.executable, str(root/'scripts/manage_workspace.py')]
            result = subprocess.run(command+['show'], cwd='/tmp', env=env,
                                    check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(result.stdout)['models'], str(root.parent/'models'))
            result = subprocess.run(command+['run', 'manage_workspace.py', 'show'],
                                    cwd='/tmp', env=env, check=True,
                                    capture_output=True, text=True)
            self.assertEqual(json.loads(result.stdout)['data'], str(root.parent/'data/target-drift'))
            self.assertTrue((root/'results').is_dir())
            probe = 'import common; print(common.vendor_revision()); print(common.model_source("Qwen3-4B")["local_dir"])'
            result = subprocess.run([sys.executable, '-c', probe], cwd='/tmp',
                                    env=dict(env, PYTHONPATH=str(root/'scripts')),
                                    check=True, capture_output=True, text=True)
            self.assertIn('94e4abc5', result.stdout)
            self.assertIn(str(root.parent/'models'), result.stdout)
            (root/'README.md').write_text('modified')
            self.assertFalse(verify_bundle(root)['ok'])


if __name__ == '__main__':
    unittest.main()
