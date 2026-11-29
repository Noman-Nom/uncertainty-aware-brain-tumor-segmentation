"""Spec 0002, AC-8: the code reads BRATS_DATA_DIR and never writes there.

Two layers: (1) a read-only toy data folder (chmod a-w, on tmp_path, not NTFS) goes through every
reader with no error and no change; (2) assert_writable_output refuses any path inside it.
"""
import importlib.util
import os
import stat
import sys

import pytest
from common import cache
from common.data import Preprocess, assert_writable_output, case_paths, check_inputs, load_case
from conftest import REPO, write_case


def snapshot(root):
    return sorted((str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns)
                  for p in root.rglob("*"))


def set_read_only(root, read_only):
    for p in [root, *root.rglob("*")]:
        mode = p.stat().st_mode
        if read_only:
            p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        else:
            p.chmod(mode | stat.S_IWUSR)


@pytest.fixture
def read_only_data(tmp_path):
    data = tmp_path / "raw"
    case = "BraTS-GLI-00001-000"
    write_case(data, case)
    set_read_only(data, True)
    yield data, case
    set_read_only(data, False)


def test_readers_work_on_a_read_only_folder_and_change_nothing(read_only_data):
    data, case = read_only_data
    if os.access(data, os.W_OK):
        pytest.skip("running as a user who can write anyway (root); chmod proves nothing")
    before = snapshot(data)
    paths = case_paths(data, case)
    assert check_inputs(data, [case]) == []
    load_case(paths)
    Preprocess()({"case_id": case, "paths": paths})
    cache.preprocess_case(paths, case_id=case)
    sys.path.insert(0, str(REPO / "experiments" / "0000-data-audit"))
    spec = importlib.util.spec_from_file_location(
        "audit", REPO / "experiments" / "0000-data-audit" / "audit.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    assert audit.audit_case(("train", str(data / case)))["problems"] == ""
    assert snapshot(data) == before


def test_guard_refuses_paths_inside_the_data_folder(tmp_path):
    data = tmp_path / "raw"
    data.mkdir()
    for bad in (data, data / "x.csv", data / "sub" / "deeper" / "x.npz", data / ".." / "raw"):
        with pytest.raises(ValueError, match="read-only data folder"):
            assert_writable_output(bad, data)
    assert_writable_output(tmp_path / "results" / "x.csv", data)
    assert_writable_output(tmp_path / "raw2" / "x.csv", data)  # a sibling name is fine


def test_guard_reads_brats_data_dir_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("BRATS_DATA_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        assert_writable_output(tmp_path / "x")


def test_cache_writer_refuses_the_data_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("BRATS_DATA_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="read-only data folder"):
        cache.write_case(tmp_path, "BraTS-GLI-00001-000", None, None, None, None)
    with pytest.raises(ValueError, match="read-only data folder"):
        cache.write_manifest(tmp_path, {}, {})
    assert list(tmp_path.iterdir()) == []
