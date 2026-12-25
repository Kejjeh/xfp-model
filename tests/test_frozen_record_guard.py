"""Scripts that rewrite the committed V11 record must refuse to run unless told to.

Before this guard, xfp_v7_pipeline.py deleted feature_search_log.csv and then crashed on a missing
input, and the V8, V8.5 and rolling-IP scripts replaced committed bundles or projections.
"""
from __future__ import annotations
import ast
import importlib
import sys
import pytest

from conftest import SCRIPTS
import xfp_checks as xc

ENTRY = {'xfp_v7_pipeline': 'main', 'xfp_v8_pipeline': 'main', 'xfp_v8_5_pipeline': 'main',
         'xfp_v8_midseason': 'main', 'xfp_v11_lock': 'main', 'xfp_rolling_ip': 'main',
         'build_sp_multiyr': 'build', 'pull_fg_undetected': 'main'}
# Rewrite their own output with the same content by design.
GENERATORS = {'xfp_audit', 'xfp_provenance', 'write_formula_sensitivity'}
WRITE_CALLS = {'to_csv', 'to_parquet', 'dump', 'write_text', 'unlink'}


def _is_guard(node) -> bool:
    return (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
            and getattr(node.value.func, 'id', None) == 'require_overwrite_flag')


@pytest.mark.parametrize('script', sorted(ENTRY))
def test_entry_point_refuses_without_the_flag(script, monkeypatch):
    # Check the guard is the first statement before calling, so a missing guard fails here
    # instead of overwriting the record.
    tree = ast.parse((SCRIPTS / f'{script}.py').read_text(encoding='utf-8'))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == ENTRY[script])
    first = next(n for n in fn.body if not isinstance(n, ast.ImportFrom))
    assert _is_guard(first), f'{script}.{fn.name}() must call require_overwrite_flag first'
    monkeypatch.setattr(sys, 'argv', [f'{script}.py'])
    with pytest.raises(SystemExit, match='Nothing was changed'):
        getattr(importlib.import_module(script), ENTRY[script])()


def test_flag_lets_the_script_continue(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['x.py', xc.OVERWRITE_FLAG])
    assert xc.require_overwrite_flag('x.py') is None


def test_every_script_that_writes_files_is_guarded_or_a_known_generator():
    writers = set()
    for p in SCRIPTS.glob('*.py'):
        calls = (n.func for n in ast.walk(ast.parse(p.read_text(encoding='utf-8'))) if isinstance(n, ast.Call))
        if any(isinstance(f, ast.Attribute) and f.attr in WRITE_CALLS for f in calls):
            writers.add(p.stem)
    assert writers == set(ENTRY) | GENERATORS
