"""Shared fixtures. Tests never need the downloaded UCI file or the network."""

import hashlib
import io
import zipfile

import numpy as np
import pandas as pd
import pytest


def make_raw_frame(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Small stand-in for the UCI CSV, with the same columns and a learnable target."""
    rng = np.random.default_rng(seed)
    kind = rng.choice(["L", "M", "H"], size=n, p=[0.5, 0.3, 0.2])
    air = 300 + rng.normal(0, 2, n)
    process = air + 10 + rng.normal(0, 1, n)
    torque = rng.normal(40, 10, n).clip(4, 75)
    speed = (1540 - 14 * (torque - 40) + rng.normal(0, 90, n)).clip(1170, 2800)
    wear = rng.integers(0, 250, n)
    # Round first, so the rules see exactly the values that are written out.
    air, process, torque = air.round(1), process.round(1), torque.round(1)
    speed = speed.round().astype(int)
    power = torque * speed * 2 * np.pi / 60
    limit = np.select([kind == "L", kind == "M"], [11000, 12000], 13000)
    hdf = ((process - air < 8.6) & (speed < 1380)).astype(int)
    pwf = ((power < 3500) | (power > 9000)).astype(int)
    osf = (wear * torque > limit).astype(int)
    zero = np.zeros(n, dtype=int)
    return pd.DataFrame(
        {
            "UDI": np.arange(1, n + 1),
            "Product ID": [f"{k}{10000 + i}" for i, k in enumerate(kind)],
            "Type": kind,
            "Air temperature [K]": air,
            "Process temperature [K]": process,
            "Rotational speed [rpm]": speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": wear,
            "Machine failure": (hdf | pwf | osf).astype(int),
            "TWF": zero,
            "HDF": hdf,
            "PWF": pwf,
            "OSF": osf,
            "RNF": zero,
        }
    )


def zip_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("ai4i2020.csv", frame.to_csv(index=False))
    return buffer.getvalue()


@pytest.fixture
def raw_frame() -> pd.DataFrame:
    return make_raw_frame()


@pytest.fixture
def source(tmp_path, raw_frame):
    """A local file:// stand-in for the UCI download, with its real fingerprint."""
    payload = zip_bytes(raw_frame)
    path = tmp_path / "upstream.zip"
    path.write_bytes(payload)
    return {"url": path.as_uri(), "sha256": hashlib.sha256(payload).hexdigest(), "path": path}
