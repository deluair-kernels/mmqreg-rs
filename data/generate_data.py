"""Deterministic MMQREG01 binary dataset generator and SHA-256 manifest builder."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import sys

import numpy as np

DATA_DIR = pathlib.Path(__file__).resolve().parent
MANIFEST_PATH = DATA_DIR / "manifest.json"
MAGIC = b"MMQREG01"


def make_fixture(
    filename: str,
    n: int,
    k: int,
    taus: list[float],
    g1: int,
    g2: int,
    gcl: int,
    seed: int,
    inject_singletons: bool = False,
) -> pathlib.Path:
    rng = np.random.default_rng(seed)
    q = len(taus)

    fe1 = rng.integers(0, g1, size=n, dtype=np.uint32)
    fe2 = rng.integers(0, g2, size=n, dtype=np.uint32)
    cl = (fe1 % gcl).astype(np.uint32)

    if inject_singletons and n >= 20:
        fe1[0] = g1 - 1
        fe2[1] = g2 - 1
        mask0 = fe1 == (g1 - 1)
        mask0[0] = False
        fe1[mask0] = 0
        mask1 = fe2 == (g2 - 1)
        mask1[1] = False
        fe2[mask1] = 0

    x = np.empty((k, n), dtype=np.float64)
    fe1_eff = rng.normal(0.0, 0.35, size=g1)
    fe2_eff = rng.normal(0.0, 0.25, size=g2)
    for j in range(k):
        x[j, :] = (
            0.25 * fe1_eff[fe1]
            + 0.20 * fe2_eff[fe2]
            + rng.normal(0.0, 0.85, size=n)
        )

    # Machado & Santos Silva (2019) location-scale DGP with strictly positive scale
    beta_loc = np.linspace(0.7, -0.5, k)
    beta_scale = np.linspace(0.08, -0.05, k)
    xb = beta_loc @ x
    scale_base = 0.75 + 0.08 * np.tanh(fe1_eff[fe1]) + 0.05 * np.tanh(fe2_eff[fe2])
    xs = scale_base + 0.12 * np.tanh(beta_scale @ x)
    eps = rng.normal(0.0, 1.0, size=n)
    y = 3.0 + xb + fe1_eff[fe1] + fe2_eff[fe2] + xs * eps

    hdr = struct.pack("<8s7Q", MAGIC, n, k, q, g1, g2, gcl, 500)
    payload = (
        np.asarray(taus, dtype="<f8").tobytes()
        + np.asarray(y, dtype="<f8").tobytes()
        + np.asarray(x, dtype="<f8").tobytes()
        + fe1.astype("<u4").tobytes()
        + fe2.astype("<u4").tobytes()
        + cl.astype("<u4").tobytes()
    )
    out_path = DATA_DIR / filename
    out_path.write_bytes(hdr + payload)
    return out_path


def build_manifest(paths: list[pathlib.Path]) -> dict:
    entries = []
    for p in paths:
        raw = p.read_bytes()
        entries.append(
            {
                "file": f"data/{p.name}",
                "size_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    return {"format": "MMQREG01", "files": entries}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify MMQREG01 binary fixtures")
    parser.add_argument("--check", action="store_true", help="Verify manifest SHA-256 receipts only")
    args = parser.parse_args()

    if args.check:
        if not MANIFEST_PATH.is_file():
            print(f"ERROR: missing {MANIFEST_PATH}", file=sys.stderr)
            sys.exit(1)
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        root = DATA_DIR.parent
        for entry in manifest["files"]:
            target = root / entry["file"]
            if not target.is_file():
                print(f"ERROR: missing {target}", file=sys.stderr)
                sys.exit(1)
            raw = target.read_bytes()
            if len(raw) != entry["size_bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                print(f"ERROR: SHA-256/size mismatch on {target}", file=sys.stderr)
                sys.exit(1)
        print(f"Verified {len(manifest['files'])} MMQREG01 fixtures.")
        return

    paths = [
        make_fixture("mmqreg_odd_1k.bin", 1001, 4, [0.1, 0.5, 0.9], 40, 25, 20, 101, inject_singletons=True),
        make_fixture("mmqreg_parity_2k.bin", 2000, 5, [0.25, 0.5, 0.75], 80, 40, 30, 202, inject_singletons=True),
        make_fixture("mmqreg_scale_50k.bin", 50000, 6, [0.1, 0.5, 0.9], 500, 200, 100, 303, inject_singletons=False),
    ]
    manifest = build_manifest(paths)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(paths)} fixtures and wrote {MANIFEST_PATH}.")


if __name__ == "__main__":
    main()
