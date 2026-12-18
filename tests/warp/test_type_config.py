"""Import-time configuration is isolated from already compiled kernel types."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any

import pytest
import warp as wp

SOURCE=Path(__file__).resolve().parents[2]/'src/warpSPHCore/wp_type_config.py'


@pytest.mark.parametrize('index,offset,precision',[
    ('int32','int32','float64'),('int32','int64','float32'),
    ('int64','int32','float32'),('int64','int64','float64')])
def test_import_time_integer_widths_are_independent(monkeypatch,index,offset,precision):
    monkeypatch.setenv('warpSPHCore_INDEX_DTYPE',index)
    monkeypatch.setenv('warpSPHCore_OFFSET_DTYPE',offset)
    monkeypatch.setenv('warpSPHCore_PRECISION',precision)
    monkeypatch.setenv('warpSPHCore_DIM', '2')
    monkeypatch.setitem(sys.modules,'warpSPHCore_config',types.ModuleType('warpSPHCore_config'))
    name='_index_config_probe_'+index+'_'+offset+'_'+precision
    spec=importlib.util.spec_from_file_location(name,SOURCE)
    module=importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules,name,module)
    spec.loader.exec_module(module)
    assert module.index_t==getattr(wp,index)
    assert module.offset_t==getattr(wp,offset)
    assert module.scalar_t==getattr(wp,precision)
    assert module.neighbor_count_t==wp.int32
    assert module.dim_t is Any


def test_python_preconfiguration_takes_precedence(monkeypatch):
    for setting in ('INDEX_DTYPE', 'OFFSET_DTYPE', 'PRECISION', 'DIM'):
        monkeypatch.setenv('warpSPHCore_' + setting, 'invalid')
    config=types.ModuleType('warpSPHCore_config')
    config.index_dtype = 'int64'
    config.offset_dtype = 'int64'
    config.precision = 'double'
    config.dim=3
    monkeypatch.setitem(sys.modules,'warpSPHCore_config',config)
    name='_python_index_config_probe'
    spec=importlib.util.spec_from_file_location(name,SOURCE)
    module=importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules,name,module)
    spec.loader.exec_module(module)
    assert module.index_t == wp.int64
    assert module.offset_t == wp.int64
    assert module.scalar_t == wp.float64
    assert module.get_dim() is Any
    assert module.get_type_config()['dim_t'] is Any


@pytest.mark.parametrize('setting',['INDEX_DTYPE','OFFSET_DTYPE'])
@pytest.mark.parametrize('invalid',['float32','uint32','int16','banana'])
def test_invalid_integer_width_is_rejected_at_import(monkeypatch,setting,invalid):
    monkeypatch.setenv('warpSPHCore_'+setting,invalid)
    spec=importlib.util.spec_from_file_location('_invalid_index_config_probe',SOURCE)
    module=importlib.util.module_from_spec(spec)
    with pytest.raises(ValueError,match=setting):spec.loader.exec_module(module)


@pytest.mark.cpu
def test_legacy_dimension_inputs_do_not_pin_warp_import():
    import warpSPHCore as core

    source = Path(core.__file__).resolve()
    script = """
import sys
sys.path[:0] = sys.argv[2:]
from pathlib import Path
from typing import Any
from warpSPHCore_config import configure
configure(dim=2)
import warpSPHCore as core
from warpSPHCore.type_config import get_dim
assert Path(core.__file__).resolve() == Path(sys.argv[1])
assert get_dim() is Any
"""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", script, str(source), str(source.parents[1]), *sys.path],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", warpSPHCore_DIM="3",
                 WARPSPHCORE_BACKEND="warp", WARPSPHCORE_OPERATORS="warp"),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
