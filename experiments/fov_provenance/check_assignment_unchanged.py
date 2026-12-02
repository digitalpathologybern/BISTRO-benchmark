#!/usr/bin/env python
"""
Checks that the FOV partition of the seven slides is the same for two commits of
the tool repository, so that runs made from either commit assign the same cells
to the same FOVs.

  1  code     the two scripts that assign FOVs in the tool repository
              (bin/preprocessing/assign_fov.py, bin/preprocessing/make_fov_map.py)
              are the same file at two commits (git object ids; nothing is checked out)
  2  configs  the parameters that drive the assignment (zarrFile, fovMap,
              fovTileUm) of the seven sample configs are the same at the two commits
  3  MERSCOPE the vendor FOV of every analysed cell in <root>/<run>/norm/*_metadata.csv
              equals the fov column of the store its config names (tables/table/obs)

The Xenium half is in agreement.py: the tile of every cell against the tile map
(map_tile_differs), and the integer index of the tiles, which does change
(map_fov_integer_differs).

Outputs, under --out
  assignment_code.csv, assignment_configs.csv, merscope_store_fov.csv, manifest_check.json

No random draw. Usage:
  python check_assignment_unchanged.py --out <folder> --tool-repo <BISTRO repository>
         --ref-b <commit> [--ref-a main] --root <cohort root>
--root defaults to BISTRO_OUTPUT_ROOT.
"""
import argparse
import os
import re
import subprocess
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DEFAULT_ROOT, RUNS, code_version, file_record, metadata_file,  # noqa: E402
                    need_root, write_manifest)

CODE_FILES = ["bin/preprocessing/assign_fov.py", "bin/preprocessing/make_fov_map.py"]
CONFIG_DIR = "sample_configs"
PARAMETER = re.compile(r"^\s*(?:params\.)?(zarrFile|fovMap|fovTileUm|output_folder_path)"
                       r"\s*=\s*['\"]([^'\"]*)['\"]", re.M)


def git(repo, *args):
    done = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


def config_parameters(repo, ref):
    """run folder -> (config file, its assignment parameters) at a commit."""
    found = {}
    for path in git(repo, "ls-tree", "--name-only", ref, CONFIG_DIR + "/").split():
        if not path.endswith(".config"):
            continue
        values = dict(PARAMETER.findall(git(repo, "show", f"{ref}:{path}")))
        run = os.path.basename(values.pop("output_folder_path", "").rstrip("/"))
        if run:
            found[run] = (path, values)
    return found


def store_fov(store):
    """cell_id and vendor fov of every cell of a SpatialData store."""
    import zarr
    from anndata.experimental import read_elem
    obs = zarr.open(store, mode="r")["tables/table/obs"]
    return pd.DataFrame({"cell_id": pd.Series(read_elem(obs["cell_id"])).astype(str),
                         "fov_store": pd.Series(read_elem(obs["fov"]))})


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tool-repo", required=True, help="working copy of the BISTRO repository")
    p.add_argument("--ref-a", default="main", help="first commit or branch of the tool repository (default main)")
    p.add_argument("--ref-b", required=True,
                   help="second commit or branch: the one the runs under --root were made from")
    p.add_argument("--root", default=DEFAULT_ROOT,
                   help="cohort output root whose metadata is compared with the stores")
    p.add_argument("--out", required=True, help="output folder")
    args = p.parse_args()
    args.root = need_root(args.root)

    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    code = code_version()
    os.makedirs(args.out, exist_ok=True)
    repo = args.tool_repo
    commit = {ref: git(repo, "rev-parse", ref).strip() for ref in (args.ref_a, args.ref_b)}

    # 1. the assignment code
    rows = []
    for path in CODE_FILES:
        blob = {ref: git(repo, "rev-parse", f"{ref}:{path}").strip() for ref in commit}
        rows.append({"file": path, "ref_a": args.ref_a, "commit_a": commit[args.ref_a],
                     "blob_a": blob[args.ref_a], "ref_b": args.ref_b,
                     "commit_b": commit[args.ref_b], "blob_b": blob[args.ref_b],
                     "identical": blob[args.ref_a] == blob[args.ref_b]})
    code_table = pd.DataFrame(rows)
    code_csv = os.path.join(args.out, "assignment_code.csv")
    code_table.to_csv(code_csv, index=False)
    print(code_table[["file", "identical"]].to_string(index=False), flush=True)

    # 2. the assignment parameters of the seven configs
    conf = {ref: config_parameters(repo, ref) for ref in commit}
    rows = []
    for run, platform, slide in RUNS:
        file_a, a = conf[args.ref_a].get(run, (None, {}))
        file_b, b = conf[args.ref_b].get(run, (None, {}))
        for name in ("zarrFile", "fovMap", "fovTileUm"):
            rows.append({"run": run, "platform": platform, "config_a": file_a,
                         "config_b": file_b, "parameter": name,
                         "value_a": a.get(name, ""), "value_b": b.get(name, ""),
                         "identical": bool(file_a and file_b and a.get(name) == b.get(name))})
    config_table = pd.DataFrame(rows)
    config_csv = os.path.join(args.out, "assignment_configs.csv")
    config_table.to_csv(config_csv, index=False)
    print(f"configs: {int(config_table['identical'].sum())} of {len(config_table)} "
          "parameters identical", flush=True)

    # 3. the vendor FOV of the MERSCOPE stores against the metadata of the root
    rows, inputs = [], []
    store_csv = os.path.join(args.out, "merscope_store_fov.csv")
    for run, platform, slide in RUNS:
        if platform != "MERSCOPE":
            continue
        store = conf[args.ref_b][run][1]["zarrFile"]
        meta_path = metadata_file(os.path.join(args.root, run))
        inputs.append(file_record(meta_path))
        meta = pd.read_csv(meta_path, usecols=["cell_id", "fov"], dtype={"cell_id": str})
        vendor = store_fov(store)
        m = meta.merge(vendor, on="cell_id", how="left")
        found = m["fov_store"].notna()
        rows.append({"run": run, "store": store, "cells_in_store": len(vendor),
                     "fovs_in_store": int(vendor["fov_store"].nunique()),
                     "cells_in_metadata": len(meta),
                     "fovs_in_metadata": int(meta["fov"].nunique()),
                     "cells_found_in_store": int(found.sum()),
                     "fov_differs": int((m.loc[found, "fov"].astype("int64")
                                         != m.loc[found, "fov_store"].astype("int64")).sum())})
        print(f"{run}: {rows[-1]['cells_found_in_store']} of {len(meta)} cells found in the "
              f"store, {rows[-1]['fov_differs']} with another FOV", flush=True)
        # Written after every slide, so that an interrupted job leaves its finished slides.
        pd.DataFrame(rows).to_csv(store_csv, index=False)
    store_table = pd.DataFrame(rows)

    n_merscope = sum(platform == "MERSCOPE" for _, platform, _ in RUNS)
    unchanged = bool(code_table["identical"].all() and config_table["identical"].all()
                     and len(store_table) == n_merscope
                     and (store_table["fov_differs"] == 0).all()
                     and (store_table["cells_found_in_store"]
                          == store_table["cells_in_metadata"]).all())
    write_manifest(args.out, __file__, args, inputs, [code_csv, config_csv, store_csv],
                   started, name="manifest_check.json", code=code,
                   extra={"commits": commit, "partition_inputs_unchanged": unchanged})
    print(f"Partition inputs unchanged between {args.ref_a} and {args.ref_b}: {unchanged}")
    if not unchanged:
        sys.exit(1)


if __name__ == "__main__":
    main()
