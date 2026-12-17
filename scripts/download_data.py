#!/usr/bin/env python3
"""Download the precomputed sweep results from Zenodo.

The manuscript figures are generated from precomputed ``.pkl`` files rather
than re-running the (very expensive) simulations. The files are archived in a
versioned Zenodo record under the concept DOI below. At download time the
script resolves the latest published version through the Zenodo API, so it
also works before a new version-specific DOI is inserted in the README.

Concept DOI: 10.5281/zenodo.23193500

Filename mapping
----------------
The nine canonical files share the local basenames
``results_{global,local,community}_enhanced_sweep_n100.pkl``. They are uploaded
with a network prefix so that all files live in one record::

    Zenodo filename                              Local path
    ER_results_global_enhanced_sweep_n100.pkl    -> data/Sweep_ER_Undirected_Magnetization/results_global_enhanced_sweep_n100.pkl
    ER_results_local_enhanced_sweep_n100.pkl     -> data/Sweep_ER_Undirected_Magnetization/results_local_enhanced_sweep_n100.pkl
    ER_results_community_enhanced_sweep_n100.pkl -> data/Sweep_ER_Undirected_Magnetization/results_community_enhanced_sweep_n100.pkl
    (and likewise for WS and BA)

Usage
-----
    # Show the DOI, naming map and exit (no network access)
    python scripts/download_data.py --info

    # Download all nine files from the latest published version
    python scripts/download_data.py --out data

    # Download one topology only
    python scripts/download_data.py --out data --network ER
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

ZENODO_CONCEPT_DOI = "10.5281/zenodo.23193500"
ZENODO_CONCEPT_RECORD = "23193500"

NETWORKS = ("ER", "WS", "BA")
STRATEGIES = ("global", "local", "community")


def local_name(strategy: str) -> str:
    """Canonical on-disk filename (network folder holds the topology)."""
    return f"results_{strategy}_enhanced_sweep_n100.pkl"


def remote_name(network: str, strategy: str) -> str:
    """Network-prefixed filename as uploaded to Zenodo."""
    return f"{network}_{local_name(strategy)}"


def local_dir(out_root: str, network: str) -> str:
    return os.path.join(out_root, f"Sweep_{network}_Undirected_Magnetization")


def latest_record() -> dict:
    """Resolve the latest published version under the concept record."""
    url = f"https://zenodo.org/api/records/{ZENODO_CONCEPT_RECORD}/versions/latest"
    with urllib.request.urlopen(url) as response:
        return json.load(response)


def _print_info() -> None:
    print(f"Zenodo concept DOI: {ZENODO_CONCEPT_DOI} (latest published version is resolved at download time)")
    print("\nNaming map (Zenodo filename -> local path):")
    for net in NETWORKS:
        for strat in STRATEGIES:
            print(f"  {remote_name(net, strat)}")
            print(f"    -> {os.path.join(local_dir('data', net), local_name(strat))}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data")
    ap.add_argument("--network", choices=list(NETWORKS), default=None)
    ap.add_argument("--info", action="store_true")
    args = ap.parse_args()

    if args.info:
        _print_info()
        return 0

    record = latest_record()
    record_id = record["id"]
    files = {f["key"]: f["links"]["self"] for f in record["files"]}
    print(f"Using Zenodo record {record_id} (DOI {record.get('doi', 'unknown')})")

    networks = [args.network] if args.network else list(NETWORKS)
    missing = []
    for net in networks:
        dest = local_dir(args.out, net)
        os.makedirs(dest, exist_ok=True)
        for strat in STRATEGIES:
            key = remote_name(net, strat)
            if key not in files:
                missing.append(key)
                continue
            out = os.path.join(dest, local_name(strat))
            print(f"Downloading {key}\n  -> {out}")
            urllib.request.urlretrieve(files[key], out)
    if missing:
        print("ERROR: latest Zenodo record is missing expected files: " + ", ".join(missing), file=sys.stderr)
        return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
