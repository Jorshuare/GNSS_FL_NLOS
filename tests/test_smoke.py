"""Smoke + contract tests — no GPU, no real datasets. Must always pass in CI."""

import hashlib

import gnss_fl
from gnss_fl.data import schema
from gnss_fl.utils.io import sha256_of_file


def test_package_imports_and_version():
    assert gnss_fl.__version__ == "0.1.0"


def test_feature_contract():
    # The nine-feature contract is fixed, ordered, and unique.
    assert schema.NUM_FEATURES == 9
    assert len(schema.FEATURES) == 9
    assert len(set(schema.FEATURES)) == 9


def test_label_polarity_pinned():
    # Polarity must not silently flip: LOS=0, NLOS=1, two classes.
    assert schema.LABEL_LOS == 0
    assert schema.LABEL_NLOS == 1
    assert schema.NUM_CLASSES == 2


def test_sha256_helper(tmp_path):
    f = tmp_path / "x.txt"
    f.write_bytes(b"gnss")
    assert sha256_of_file(f) == hashlib.sha256(b"gnss").hexdigest()
