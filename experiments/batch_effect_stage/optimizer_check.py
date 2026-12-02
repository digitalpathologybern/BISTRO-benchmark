#!/usr/bin/env python
"""
How far statsmodels' Powell optimizer stops from the optimum at its default
tolerances, on real layers.

Powell's default tolerances are xtol = ftol = 1e-4 (relative, on the
log-likelihood per observation); the batch-effect stage of BISTRO fits its mixed
models with xtol 1e-10 and ftol 1e-14 (MELM_FIT_KWARGS of utils/helpers.py, the
fit settings of the mixed-effects linear model, MELM), the tolerances of the
tight fit below. This script takes one run and a few layers, lets the stage
build the modelling frame of each layer exactly as it does (the frame is
captured from the stage's own call), and refits the same model on the same
frame with

    stage     Powell, maxiter 200, default tolerances
    tight     Powell, maxiter 5000, xtol 1e-10, ftol 1e-14

by ML (maximum likelihood) and by REML (restricted maximum likelihood), on the
response as the stage builds it and on the same response multiplied by a
constant (the number of genes for a Pearson-residual layer, which gives back the
row sum of the layer; 100 for a library-size layer). The scale-free quantities
(tau2 / sigma2, the FOV (field of view) variance share, the likelihood-ratio statistic against the model without the FOV term)
must not depend on the constant; what differs between the rows of one layer is
the optimizer's stopping error. The tight fit is the reference: it agrees on the
two scales.

    python optimizer_check.py --run <RUN> --bistro <checkout> --out <folder> \
        --root <cohort output root> [--config <dataset config>] \
        [--layers none,scTransform]

Reads the run folder and its inputs read-only (run_stage.py resolves them) and
writes <out>/<run>/optimizer_check.csv, one row per layer, estimator, optimizer
and scale. Nothing is drawn at random.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_stage  # noqa: E402

FITS = {
    "stage": dict(method=["powell"], maxiter=200),
    "tight": dict(method=["powell"], maxiter=5000, xtol=1e-10, ftol=1e-14),
}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--root", required=True, help="cohort output root, one folder per run")
    p.add_argument("--out", required=True)
    p.add_argument("--bistro", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--datasets", default=os.path.join(run_stage.REPO, "datasets.csv"))
    p.add_argument("--layers", default="none,scTransform")
    args = p.parse_args()
    args.n_boot_ci, args.save_models, args.diagnostic_fov_ols, args.cpus = 0, "light", False, 1

    # The inputs of the stage's command, resolved and checked by the runner.
    cmd, env, _, config_path, cfg, _ = run_stage.build_command(args)
    opt = {cmd[i]: cmd[i + 1] for i in range(2, len(cmd) - 1) if cmd[i].startswith("--")}
    out_dir = os.path.join(os.path.abspath(args.out), args.run)
    os.makedirs(out_dir, exist_ok=True)

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    sys.path.insert(0, os.path.join(args.bistro, "utils"))
    sys.path.insert(0, os.path.join(args.bistro, "bin", "evaluation"))
    import batch_effect as be
    from data_loader import (load_spatialdata, load_tissue_annotations,
                             discover_norm_layers, load_layer_into_spatialdata,
                             unload_layer)

    # ---- the stage's loading, as run_batch_effect_pipeline does it ----
    sd_obj = load_spatialdata(opt["--zarr"])
    adata = sd_obj.tables["filtered"]
    meta = pd.read_csv(opt["--metadata"], index_col=0)
    meta.index = meta.index.astype(str)
    adata.obs.index = adata.obs.index.astype(str)
    for col in [c for c in meta.columns if c.startswith("fov")]:
        adata.obs[col] = meta.loc[adata.obs.index, col].values
    load_tissue_annotations(sd_obj, opt["--tissue_annotation"],
                            he_alignment_path=opt.get("--he_alignment"),
                            pixel_size_um=float(opt["--pixel_size"]),
                            polygon_out_path=os.path.join(out_dir, "tissue_polygons.geojson"))
    tissue_column = opt.get("--fixed_effect_column") or "tissue_annotations"
    vc_column = opt.get("--vc_column")
    norm_map = discover_norm_layers(opt["--nextflow_output"])

    rows = []
    for layer in [x for x in args.layers.split(",") if x]:
        if layer not in norm_map:
            print(f"layer {layer}: not in the run, skipped")
            continue
        load_layer_into_spatialdata(sd_obj, layer, norm_map)

        # Capture the frame and the model specification of the stage's own fit.
        captured = []
        original = be.smf.mixedlm

        def capture(**kwargs):
            captured.append(kwargs)
            return original(**kwargs)

        be.smf.mixedlm = capture
        try:
            result = be.evaluate_batch_effect_single_layer(
                sd_obj, layer, cfg["datasetName"], cfg["technology"],
                n_boot_ci=0, vc_column=vc_column, n_jobs=1,
                tissue_column=tissue_column, save_models="light")
        finally:
            be.smf.mixedlm = original
        n_genes = int(result["n_genes"])
        unload_layer(sd_obj, layer)
        if not captured:
            print(f"layer {layer}: class {result['response_class']}, no model fitted")
            continue

        spec = captured[0]
        df = spec["data"]
        formula = spec["formula"]
        y_col = formula.split("~")[0].strip()
        nested = spec.get("vc_formula") is not None
        constant = float(n_genes) if result["response_class"] == "pearson_residual" else 100.0
        n = len(df)

        for scale_name, c in (("as_modelled", 1.0), ("times_constant", constant)):
            d = df.copy()
            d[y_col] = d[y_col].to_numpy(dtype=float) * c
            groups = d[spec["groups"].name]
            ols = be.smf.ols(formula=formula, data=d).fit()
            k_fe = int(ols.df_model) + 1
            for reml in (False, True):
                null_llf = np.nan
                if not reml:
                    if nested:
                        null_llf = original(formula=formula, groups=groups, data=d,
                                            re_formula="~1").fit(
                            reml=False, **FITS["tight"]).llf
                    else:
                        null_llf = ols.llf
                for fit_name, kw in FITS.items():
                    t0 = time.time()
                    try:
                        m = original(formula=formula, groups=groups, data=d,
                                     re_formula="~1",
                                     vc_formula=spec.get("vc_formula")).fit(reml=reml, **kw)
                        tau2 = float(m.vcomp[0]) if nested else float(m.cov_re.iloc[0, 0])
                        group_var = float(m.cov_re.iloc[0, 0]) if nested else np.nan
                        sigma2 = float(m.scale)
                        total = tau2 + sigma2 + (group_var if nested else 0.0)
                        # log-likelihood brought back to the scale as modelled
                        dof = (n - k_fe) if reml else n
                        llf = float(m.llf) + dof * np.log(c)
                        rows.append({
                            "run": args.run, "layer": layer,
                            "response_class": result["response_class"],
                            "n_cells": n, "n_fov": int(result["n_fov"]),
                            "n_genes": n_genes, "nested": nested,
                            "estimator": "REML" if reml else "ML",
                            "optimizer": fit_name, "scale": scale_name,
                            "constant": c,
                            "tau2_on_scale_as_modelled": tau2 / c ** 2,
                            "sigma2_on_scale_as_modelled": sigma2 / c ** 2,
                            "tau2_over_sigma2": tau2 / sigma2,
                            "fov_variance_share": tau2 / total,
                            "llf_on_scale_as_modelled": llf,
                            "lrt_statistic": (2 * (float(m.llf) - null_llf)
                                              if not reml else np.nan),
                            "converged": bool(m.converged),
                            "seconds": round(time.time() - t0, 2),
                            "stage_tau2_reml": result["var_random_intercept_reml"],
                            "stage_sigma2_reml": result["sigma2_reml"],
                            "stage_icc_reml": result["icc_reml"],
                            "stage_lrt_statistic": result["lrt_statistic"],
                            "code_version": result["code_version"],
                        })
                    except Exception as e:  # a failed variant is a row, not a crash
                        rows.append({"run": args.run, "layer": layer,
                                     "estimator": "REML" if reml else "ML",
                                     "optimizer": fit_name, "scale": scale_name,
                                     "error": f"{type(e).__name__}: {e}"})
                    print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "optimizer_check.csv"), index=False)

    table = pd.DataFrame(rows)
    path = os.path.join(out_dir, "optimizer_check.csv")
    table.to_csv(path, index=False)
    print(f"written: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
