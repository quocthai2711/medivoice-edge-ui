import os

import pytest

from src.pipeline import native_path as np_mod
from src.pipeline.native_path import native_path


def test_ascii_path_is_unchanged(tmp_path):
    p = tmp_path / "model.onnx"
    p.write_bytes(b"x")
    if str(p).isascii():
        assert native_path(p) == str(p)


@pytest.mark.skipif(os.name != "nt", reason="ANSI path handling is Windows-only")
def test_non_ascii_install_folder_maps_to_ascii_relative_path(tmp_path, monkeypatch):
    root = tmp_path / "Bản Demo MediVoice"
    target = root / "models" / "asr" / "bpe.vocab"
    target.parent.mkdir(parents=True)
    target.write_text("a\t0\n", encoding="utf-8")
    monkeypatch.chdir(root)
    np_mod._cache.clear()
    out = native_path(target)
    assert out.isascii()
    assert os.path.samefile(out, target)
