"""Run a command for the adapter chosen by scripts/select_final.py.

Usage: with_selected.py --selection FILE -- CMD ARGS...   ({adapter} and {name} are substituted)
"""
import argparse
import json
import os
import sys

import common


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--selection', default='results/levers-v1/final-selection.json')
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    sel = json.loads((common.ROOT / a.selection).read_text())['selected']
    if not sel:
        raise SystemExit('No selected adapter')
    cmd = [x for x in a.command if x != '--']
    cmd = [x.replace('{adapter}', sel['adapter']).replace('{name}', sel['name']) for x in cmd]
    print('running:', ' '.join(cmd), flush=True)
    os.execv(sys.executable, [sys.executable, *cmd])


if __name__ == '__main__':
    main()
