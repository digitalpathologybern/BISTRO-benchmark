#!/usr/bin/env Rscript
# Hierarchical sensitivity analysis of the cell-type composition of the in-house CRC TMA
# (colorectal cancer tissue microarray): does retaining the individual cores, nested within
# patients, change what the patient-level summaries show?
#
# For each cell type and HVG (highly variable gene) threshold, the count of the type in a core
# against the remaining cells of the core is modelled with a beta-binomial mixed model:
#
#     cbind(y, n - y) ~ site * side + (1 | patient),  family = betabinomial(link = "logit")
#
# site: liver metastasis against primary tumour; side: right-sided against left-sided or rectal
# primary tumour (a liver metastasis takes the side of its patient's primary tumour). Contrasts,
# as odds ratios:
#     laterality within primary tumours      beta_side
#     laterality within liver metastases     beta_side + beta_int
#     site (liver metastasis vs primary)     beta_site + w * beta_int, w = share of right-sided
#                                            patients among the patients with both sites
# Each contrast carries four 95 percent intervals: the Wald interval from the fixed-effect
# covariance matrix, the profile-likelihood interval, the percentile interval of a parametric
# bootstrap (counts simulated from the fitted model, model refitted), and an interval from the
# REML fit with a t quantile whose degrees of freedom are those of the patient-level comparison
# (patients of the two groups minus 2 for laterality, patients with both sites minus 1 for site).
# No model p value is reported. The directions are compared with the patient-level summaries (pooled proportion per
# patient and site; difference of group medians for laterality, median within-patient difference
# over the matched patients for site), at every threshold.
#
# Checks written beside the estimates: convergence and Hessian of every fit, singular fits
# (patient variance at zero), a second optimizer (BFGS), restarts from jittered starting values,
# a REML refit, the model without the patient effect, and leave-one-patient-out refits.
#
# Usage (see README.md of this folder):
#     Rscript --vanilla application/tma_glmm.R --root "<cohort output root>" \
#         --tma-run "<TMA run folder>" --out "<output folder>" --cores 8
# --root defaults to the environment variable BISTRO_OUTPUT_ROOT and --tma-run to
# BISTRO_TMA_RUN. The run folder of the TMA is
# never recorded in this repository, and no patient, donor-block, core or slide identifier is
# written to the outputs.

suppressPackageStartupMessages({
  library(data.table)
  library(glmmTMB)
})
options(width = 220)

MASK <- "<in-house-TMA>"
ORGAN_CONTENT_TYPES <- c("Hepatocytes", "Cholangiocytes")
SINGULAR_SD <- 1e-3      # patient standard deviation (logit scale) below which a fit is called singular
LOGLIK_TOL <- 1e-3       # fits within this log-likelihood of the best one count as the same optimum
PROFILE_STEP <- 3        # first distance searched for a profile limit, in Wald standard errors
FLAGS <- "overwrite"     # arguments without a value

USAGE <- paste(
  "Rscript --vanilla tma_glmm.R --out <folder> [--root <cohort output root>] [--tma-run <run folder>]",
  "    [--layer spanorm.pearson] [--thresholds 0.75,0.5] [--min-presence 0.5]",
  "    [--n-restarts 10] [--n-boot 2000] [--cores 1] [--seed 20261110]",
  "    [--patient-level <output folder of tma_composition.py>]",
  "    [--expect-groups <group_sizes.csv of another run>] [--overwrite]",
  "--root defaults to BISTRO_OUTPUT_ROOT and --tma-run to BISTRO_TMA_RUN.",
  "--overwrite allows writing into a folder that already holds the tables.",
  "", sep = "\n")

# ---------------------------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------------------------

parse_args <- function(argv) {
  args <- list(root = Sys.getenv("BISTRO_OUTPUT_ROOT", ""), tma_run = Sys.getenv("BISTRO_TMA_RUN", ""),
               out = "", layer = "spanorm.pearson", thresholds = "0.75,0.5", min_presence = "0.5",
               n_restarts = "10", n_boot = "2000", cores = "1", seed = "20261110", patient_level = "",
               expect_groups = "", overwrite = FALSE)
  i <- 1
  while (i <= length(argv)) {
    a <- argv[i]
    if (a %in% c("-h", "--help")) { cat(USAGE); quit(status = 0) }
    if (!startsWith(a, "--")) stop("unexpected argument: ", a)
    if (sub("^--", "", a) %in% FLAGS) { args[[sub("^--", "", a)]] <- TRUE; i <- i + 1; next }
    if (grepl("=", a, fixed = TRUE)) {
      key <- sub("^--([^=]+)=.*$", "\\1", a); val <- sub("^--[^=]+=", "", a)
    } else {
      key <- sub("^--", "", a); i <- i + 1
      if (i > length(argv)) stop("missing value for --", key)
      val <- argv[i]
    }
    key <- gsub("-", "_", key, fixed = TRUE)
    if (key == "run") key <- "tma_run"
    if (!key %in% names(args)) stop("unknown argument --", key)
    args[[key]] <- val
    i <- i + 1
  }
  if (!nzchar(args$out)) stop("--out is required\n", USAGE)
  if (!nzchar(args$root)) stop("--root (or BISTRO_OUTPUT_ROOT) is required")
  if (!nzchar(args$tma_run)) stop("--tma-run (or BISTRO_TMA_RUN) is required")
  args$tma_run <- basename(normalizePath(args$tma_run, mustWork = FALSE))
  args$thresholds <- trimws(strsplit(args$thresholds, ",", fixed = TRUE)[[1]])
  args$min_presence <- as.numeric(args$min_presence)
  args$n_restarts <- as.integer(args$n_restarts)
  args$n_boot <- as.integer(args$n_boot)
  args$cores <- max(1L, as.integer(args$cores))
  args$seed <- as.integer(args$seed)
  args
}

mask_run <- function(x, run) gsub(run, MASK, x, fixed = TRUE)

# ---------------------------------------------------------------------------------------------
# Inputs and cohort
# ---------------------------------------------------------------------------------------------

one_file <- function(dir, pattern) {
  f <- list.files(dir, pattern = pattern, full.names = TRUE)
  if (length(f) != 1) stop("expected one file matching ", pattern, " in the run folder, found ", length(f))
  f
}

input_files <- function(root, run, layer, thresholds) {
  run_dir <- file.path(root, run)
  if (!dir.exists(run_dir)) stop("run folder not found under --root")
  files <- list(metadata = one_file(file.path(run_dir, "norm"), "_filtered_filtered_metadata\\.csv$"))
  # the FOV summary is written by the batch-effect stage; a run without that stage has none, and the
  # FOVs of the metadata (already after QC) are then used as they are
  fs <- list.files(file.path(run_dir, "evaluation", "batch_effect"), pattern = "_fov_summary\\.csv$", full.names = TRUE)
  if (length(fs) > 1) stop("more than one FOV summary in the run folder")
  if (length(fs) == 1) files$fov_summary <- fs
  for (th in thresholds) {
    f <- file.path(run_dir, "annotation", sprintf("%s_HVG_%s_annotation.csv", th, layer))
    if (!file.exists(f)) stop("annotation file not found for threshold ", th, " and layer ", layer)
    files[[paste0("annotation_", th)]] <- f
  }
  files
}

clean <- function(x) { x <- trimws(as.character(x)); x[is.na(x)] <- ""; x }

# One row per core (one FOV is one core) of the eligible cohort, with the bookkeeping of what
# was dropped and why. Eligible: cores after QC that are primary tumours or liver metastases of
# a patient without pre-operative chemotherapy.
build_cohort <- function(files) {
  cols <- c("cell_id", "fov", "patient", "location", "origin", "preOP_Therapy")
  meta <- fread(files$metadata, select = cols, colClasses = list(character = cols))
  meta[, fov := as.integer(fov)]
  for (v in c("patient", "location", "origin", "preOP_Therapy")) set(meta, j = v, value = clean(meta[[v]]))
  if (anyDuplicated(meta$cell_id)) stop("duplicated cell_id in the metadata")
  if (!is.null(files$fov_summary)) {
    fovs <- fread(files$fov_summary)
    if (!setequal(fovs$fov, meta$fov) || sum(fovs$n_cells) != nrow(meta))
      stop("the FOV summary and the metadata disagree on the FOVs or on the number of cells")
  }

  core <- meta[, .(n_total = .N, n_patient = uniqueN(patient), n_location = uniqueN(location),
                   n_origin = uniqueN(origin), patient = patient[1], location = tolower(location[1]),
                   origin = tolower(origin[1]), treated = any(toupper(preOP_Therapy) == "C")), by = fov]
  if (any(core$n_patient > 1 | core$n_location > 1 | core$n_origin > 1))
    stop("a core carries more than one patient, location or origin")

  known_location <- c("", "primary tumor", "primary tumour", "metastasis", "normal")
  if (!all(core$location %in% known_location)) stop("unknown value in the location column")
  core[, is_primary := location %in% c("primary tumor", "primary tumour")]
  core[, is_met := location == "metastasis"]

  # the side of each patient, from the origin of its primary-tumour cores
  side_of <- function(o) fifelse(grepl("right", o), "right",
                         fifelse(grepl("left|rect|sigmoid", o), "left_rectal", NA_character_))
  prim <- core[is_primary == TRUE & patient != "", .(side = unique(side_of(origin))), by = patient]
  if (anyNA(prim$side)) stop("a primary-tumour core has an origin that is neither right, left, rectum nor sigmoid")
  if (anyDuplicated(prim$patient)) stop("a patient has primary-tumour cores on both sides")
  core[prim, side := i.side, on = "patient"]
  treated_patients <- unique(core[treated == TRUE & patient != "", patient])

  core[, reason := fifelse(patient == "" | origin == "", "no patient or origin",
                   fifelse(location == "normal", "normal tissue",
                   fifelse(is_met & origin != "liver", "metastasis outside the liver",
                   fifelse(!is_primary & !is_met, "neither primary tumour nor metastasis",
                   fifelse(patient %in% treated_patients, "patient with pre-operative chemotherapy",
                   fifelse(is.na(side), "liver metastasis of a patient without a primary-tumour core after QC",
                           "eligible"))))))]
  flow <- core[, .(cores = .N, patients = uniqueN(patient[patient != ""]), cells = sum(n_total)), by = reason]
  flow <- rbind(data.table(reason = "all cores after QC", cores = nrow(core),
                           patients = uniqueN(core$patient[core$patient != ""]), cells = sum(core$n_total)),
                flow[order(reason != "eligible", reason)])

  elig <- core[reason == "eligible"]
  elig[, site := factor(fifelse(is_primary, "primary", "liver_metastasis"),
                        levels = c("primary", "liver_metastasis"))]
  elig[, side := factor(side, levels = c("left_rectal", "right"))]
  # anonymous patient codes: used inside this session only, never written
  elig[, patient := factor(sprintf("p%02d", as.integer(factor(patient))))]
  list(core = elig[, .(fov, patient, site, side, n_total)],
       cells = meta[fov %in% elig$fov, .(cell_id, fov)], flow = flow)
}

group_sizes <- function(core) {
  cell_of <- function(d, label) data.table(group = label, patients = uniqueN(d$patient), cores = nrow(d),
                                           cells = sum(d$n_total))
  matched <- core[, .(both = uniqueN(site) == 2, side = side[1]), by = patient][both == TRUE]
  rbind(
    cell_of(core[site == "primary" & side == "right"], "primary tumour, right-sided"),
    cell_of(core[site == "primary" & side == "left_rectal"], "primary tumour, left-sided or rectal"),
    cell_of(core[site == "liver_metastasis" & side == "right"], "liver metastasis, right-sided origin"),
    cell_of(core[site == "liver_metastasis" & side == "left_rectal"], "liver metastasis, left-sided or rectal origin"),
    cell_of(core[site == "primary"], "primary tumour, all"),
    cell_of(core[site == "liver_metastasis"], "liver metastasis, all"),
    cell_of(core[patient %in% matched$patient], "matched patients (both sites), all"),
    cell_of(core[patient %in% matched[side == "right", patient]], "matched patients, right-sided"),
    cell_of(core[patient %in% matched[side == "left_rectal", patient]], "matched patients, left-sided or rectal"),
    cell_of(core, "cohort"))
}

# Counts per core and cell type for one annotation file (rows: cores of the cohort).
type_counts <- function(annotation_file, cohort) {
  ann <- fread(annotation_file, header = TRUE, colClasses = "character")
  if (ncol(ann) != 2 || names(ann)[2] != "sup.clust") stop("unexpected columns in the annotation file")
  setnames(ann, 1:2, c("cell_id", "label"))
  if (anyDuplicated(ann$cell_id)) stop("duplicated cell index in the annotation file")
  ann[, label := sub("^Reference_", "", label)]
  types <- sort(unique(ann$label))
  cells <- merge(cohort$cells, ann, by = "cell_id", all.x = TRUE)
  if (anyNA(cells$label)) stop("cells of the cohort without an annotation")
  tab <- cells[, .N, by = .(fov, label)]
  wide <- dcast(tab, fov ~ label, value.var = "N", fill = 0L)
  for (t in setdiff(types, names(wide))) set(wide, j = t, value = 0L)
  out <- merge(cohort$core, wide, by = "fov")
  if (nrow(out) != nrow(cohort$core)) stop("cores lost in the join of the annotation")
  if (!all(rowSums(as.matrix(out[, ..types])) == out$n_total)) stop("type counts do not add up to the core totals")
  list(counts = out, types = types, n_annotated = nrow(ann))
}

# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------

MODEL_FORMULA <- cbind(y, n_total - y) ~ site * side + (1 | patient)
NO_PATIENT_FORMULA <- cbind(y, n_total - y) ~ site * side
COEF_NAMES <- c("(Intercept)", "siteliver_metastasis", "sideright", "siteliver_metastasis:sideright")

contrast_vectors <- function(w_right) {
  L <- rbind(
    laterality_primary = c(0, 0, 1, 0),
    laterality_liver   = c(0, 0, 1, 1),
    site               = c(0, 1, 0, w_right),
    site_within_left_rectal = c(0, 1, 0, 0),
    site_within_right       = c(0, 1, 0, 1))
  colnames(L) <- COEF_NAMES
  L
}

control_for <- function(optimizer) {
  switch(optimizer,
    nlminb = glmmTMBControl(optCtrl = list(iter.max = 2000, eval.max = 2000)),
    BFGS = glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"), optCtrl = list(maxit = 2000)),
    stop("unknown optimizer"))
}

empty_fit <- function(optimizer, error = "") {
  list(optimizer = optimizer, error = error, warnings = character(), loglik = NA_real_, code = NA_integer_,
       pd_hessian = FALSE, beta = NULL, vcov = NULL, sd_patient = NA_real_, dispersion = NA_real_,
       max_gradient = NA_real_, fit = NULL)
}

# One fit; never stops: errors and warnings are returned.
fit_once <- function(dat, optimizer = "nlminb", start = NULL, formula = MODEL_FORMULA, reml = FALSE) {
  warn <- character()
  fit <- withCallingHandlers(
    tryCatch(glmmTMB(formula, family = betabinomial(link = "logit"), data = dat, REML = reml,
                     control = control_for(optimizer), start = start),
             error = function(e) e),
    warning = function(w) { warn <<- c(warn, conditionMessage(w)); invokeRestart("muffleWarning") })
  res <- empty_fit(optimizer)
  res$warnings <- unique(warn)
  if (inherits(fit, "error")) { res$error <- conditionMessage(fit); return(res) }
  res$fit <- fit
  res$loglik <- as.numeric(logLik(fit))
  res$code <- as.integer(fit$fit$convergence)
  res$pd_hessian <- isTRUE(fit$sdr$pdHess)
  res$beta <- fixef(fit)$cond
  V <- tryCatch(as.matrix(vcov(fit)$cond), error = function(e) NULL)
  if (!is.null(V) && all(is.finite(V))) res$vcov <- V
  vc <- VarCorr(fit)$cond
  if (length(vc)) res$sd_patient <- as.numeric(attr(vc$patient, "stddev"))
  res$dispersion <- as.numeric(sigma(fit))
  res$max_gradient <- tryCatch(max(abs(fit$sdr$gradient.fixed)), error = function(e) NA_real_)
  res
}

# A fit counts when the optimizer reports convergence and the log-likelihood is finite and not
# positive (the response is a count, so a positive value is a numerical overflow, not an optimum).
valid_fit <- function(f, reml = FALSE) {
  is.finite(f$loglik) && isTRUE(f$code == 0) && !is.null(f$beta) && all(is.finite(f$beta)) && (reml || f$loglik <= 0)
}
usable_fit <- function(f, reml = FALSE) valid_fit(f, reml) && isTRUE(f$pd_hessian) && !is.null(f$vcov)

# Starting values of a restart: fixed effects and log-dispersion around the estimates of a fitted
# model (sd 1), log patient standard deviation around the package default of 0 (sd 1).
jittered_start <- function(fit) {
  pl <- fit$obj$env$parList(fit$fit$par)
  disp <- intersect(c("betadisp", "betad"), names(pl))[1]
  st <- list(beta = pl$beta + rnorm(length(pl$beta)), theta = rnorm(length(pl$theta)))
  st[[disp]] <- pl[[disp]] + rnorm(length(pl[[disp]]))
  st
}

contrast_table <- function(beta, V, L) {
  est <- as.numeric(L %*% beta[colnames(L)])
  se <- if (is.null(V)) rep(NA_real_, nrow(L)) else sqrt(pmax(diag(L %*% V[colnames(L), colnames(L)] %*% t(L)), 0))
  z <- qnorm(0.975)
  data.table(contrast = rownames(L), log_or = est, se_log_or = se, odds_ratio = exp(est),
             ci95_low = exp(est - z * se), ci95_high = exp(est + z * se))
}

# The fit of one cell type with its checks.
fit_type <- function(dat, L, n_restarts) {
  fits <- list(default = fit_once(dat, "nlminb"), bfgs = fit_once(dat, "BFGS"))
  base <- if (!is.null(fits$default$fit)) fits$default$fit else fits$bfgs$fit
  if (!is.null(base) && n_restarts > 0) {
    for (k in seq_len(n_restarts)) {
      st <- tryCatch(jittered_start(base), error = function(e) NULL)
      fits[[sprintf("restart%02d", k)]] <- if (is.null(st)) empty_fit("nlminb", "no starting values") else
        fit_once(dat, "nlminb", start = st)
    }
  }
  ll <- vapply(fits, function(f) f$loglik, numeric(1))
  ok <- vapply(fits, valid_fit, logical(1))
  best_ll <- if (any(ok)) max(ll[ok]) else NA_real_
  at_best <- ok & (best_ll - ll) <= LOGLIK_TOL
  out <- list(n_fits = length(fits), n_ok = sum(ok))
  out$fit_table <- data.table(
    fit = names(fits), optimizer = vapply(fits, function(f) f$optimizer, character(1)),
    valid = ok, at_best_loglik = at_best, loglik = ll, loglik_below_best = best_ll - ll,
    convergence_code = vapply(fits, function(f) f$code, integer(1)),
    pd_hessian = vapply(fits, function(f) isTRUE(f$pd_hessian), logical(1)),
    sd_patient = vapply(fits, function(f) f$sd_patient, numeric(1)),
    dispersion_phi = vapply(fits, function(f) f$dispersion, numeric(1)),
    error = vapply(fits, function(f) f$error, character(1)))
  if (!any(ok)) { out$status <- "not converged"; return(out) }
  # the reported fit: the default one when it is at the best likelihood with a usable covariance,
  # otherwise the first fit at the best likelihood that has one
  usable <- at_best & vapply(fits, usable_fit, logical(1))
  pick <- if (isTRUE(usable[["default"]])) "default" else if (any(usable)) names(which(usable))[1] else
    names(which(at_best))[1]
  rep_fit <- fits[[pick]]
  est <- vapply(fits[at_best], function(f) as.numeric(L %*% f$beta[colnames(L)]), numeric(nrow(L)))
  est <- matrix(est, nrow = nrow(L), dimnames = list(rownames(L), NULL))
  out$reported <- pick
  out$fit <- rep_fit
  out$best_loglik <- best_ll
  out$default_at_best <- isTRUE(at_best[["default"]])
  out$bfgs_valid <- isTRUE(ok[["bfgs"]])
  out$bfgs_at_best <- isTRUE(at_best[["bfgs"]])
  out$n_restarts_at_best <- sum(at_best[grepl("^restart", names(at_best))])
  out$n_restarts_valid <- sum(ok[grepl("^restart", names(ok))])
  out$loglik_range_valid <- best_ll - min(ll[ok])
  out$max_abs_diff_log_or <- apply(est, 1, function(v) max(v) - min(v))
  out$sd_patient_range <- range(vapply(fits[at_best], function(f) f$sd_patient, numeric(1)))
  out$singular <- isTRUE(rep_fit$sd_patient < SINGULAR_SD)
  out$status <- if (!usable_fit(rep_fit)) "no interval: Hessian not positive definite" else
    if (out$singular) "converged, singular (patient variance at zero)" else "converged"
  out
}

# Leave-one-patient-out refits (default optimizer): how far each contrast moves when one patient
# is removed. The contrast vectors are those of the full cohort.
leave_one_patient_out <- function(dat, L) {
  pats <- levels(droplevels(dat$patient))
  est <- vapply(pats, function(p) {
    f <- fit_once(droplevels(dat[patient != p]), "nlminb")
    if (valid_fit(f)) as.numeric(L %*% f$beta[colnames(L)]) else rep(NA_real_, nrow(L))
  }, numeric(nrow(L)))
  matrix(est, nrow = nrow(L), dimnames = list(rownames(L), NULL))
}

# Profile-likelihood interval of each contrast of one model: the two values of the contrast at
# which twice the drop of the profile log-likelihood equals the 0.95 quantile of the chi-square
# distribution with one degree of freedom. The profile is computed by refitting: the design
# matrix is re-expressed so that the contrast is one coefficient, which is held at a value
# through an offset while every other parameter, the patient variance included, is estimated
# again. Each refit starts from the default values and from the estimates of the full model, and
# the higher log-likelihood is kept. A limit not reached within the search range is left missing.
PROFILE_FORMULA <- cbind(y, n_total - y) ~ 0 + x1 + x2 + x3 + offset(held) + (1 | patient)

profile_intervals <- function(job, L, level = 0.95) {
  cut <- qchisq(level, df = 1)
  X <- model.matrix(~ site * side, data = job$dat)
  out <- matrix(NA_real_, nrow(L), 2, dimnames = list(rownames(L), c("low", "high")))
  for (j in seq_len(nrow(L))) {
    i <- which(L[j, ] != 0)[1]
    A <- diag(ncol(L)); A[i, ] <- L[j, ]
    Z <- X %*% solve(A)
    d <- data.table(job$dat, x1 = Z[, -i][, 1], x2 = Z[, -i][, 2], x3 = Z[, -i][, 3], held = 0)
    from_full <- list(beta = as.numeric(A %*% job$start$beta)[-i], theta = job$start$theta)
    from_full[[job$start$dispersion_name]] <- job$start$dispersion
    est <- sum(L[j, ] * job$beta[colnames(L)])
    drop_at <- function(value) {
      set(d, j = "held", value = value * Z[, i])
      fits <- list(fit_once(d, "nlminb", formula = PROFILE_FORMULA),
                   fit_once(d, "nlminb", start = from_full, formula = PROFILE_FORMULA))
      ll <- vapply(fits, function(f) if (valid_fit(f)) f$loglik else NA_real_, numeric(1))
      if (all(is.na(ll))) stop("no constrained fit converged")
      2 * (job$best_loglik - max(ll, na.rm = TRUE)) - cut
    }
    step <- PROFILE_STEP * (if (is.finite(job$se[j]) && job$se[j] > 0) job$se[j] else 1)
    for (side in 1:2) {
      for (mult in c(1, 2, 4, 8)) {
        end <- est + c(-1, 1)[side] * mult * step
        far <- tryCatch(drop_at(end), error = function(e) NA_real_)
        if (is.na(far) || far <= 0) next
        root <- tryCatch(
          if (side == 1) uniroot(drop_at, lower = end, upper = est, f.lower = far, f.upper = -cut, tol = 1e-4)$root
          else uniroot(drop_at, lower = est, upper = end, f.lower = -cut, f.upper = far, tol = 1e-4)$root,
          error = function(e) NA_real_)
        out[j, side] <- root
        break
      }
    }
  }
  exp(out)
}

# Parametric bootstrap of the contrasts of one model: patient effects and beta-binomial counts
# are drawn from the fitted model with the core totals fixed, the model is refitted with the
# default optimizer, and the contrasts of every refit are returned (one column per draw; a refit
# that does not converge is left missing).
bootstrap_contrasts <- function(job, L, n_boot) {
  set.seed(job$seed)
  dat <- copy(job$dat)
  X <- model.matrix(~ site * side, data = dat)
  eta <- as.numeric(X %*% job$beta[colnames(X)])
  patient <- as.integer(droplevels(dat$patient))
  est <- matrix(NA_real_, nrow(L), n_boot, dimnames = list(rownames(L), NULL))
  for (b in seq_len(n_boot)) {
    mu <- plogis(eta + rnorm(max(patient), 0, job$sd_patient)[patient])
    p <- rbeta(nrow(dat), mu * job$phi, (1 - mu) * job$phi)
    set(dat, j = "y", value = rbinom(nrow(dat), dat$n_total, p))
    f <- fit_once(dat, "nlminb")
    if (valid_fit(f)) est[, b] <- as.numeric(L %*% f$beta[colnames(L)])
  }
  est
}

# The profile and bootstrap intervals of every fitted model of one threshold, one model per
# core; each model has its own seed, so the result does not depend on the number of cores.
# Returns both intervals of each contrast and the number of bootstrap refits behind the second.
model_intervals <- function(jobs, L, n_boot, cores) {
  if (!length(jobs))
    return(data.table(cell_type = character(), contrast = character(), profile_ci95_low = numeric(),
                      profile_ci95_high = numeric(), boot_ci95_low = numeric(), boot_ci95_high = numeric(),
                      boot_n_refits = integer()))
  one <- function(job) {
    pf <- profile_intervals(job, L)
    out <- data.table(contrast = rownames(L), profile_ci95_low = pf[, 1], profile_ci95_high = pf[, 2],
                      boot_ci95_low = NA_real_, boot_ci95_high = NA_real_, boot_n_refits = NA_integer_)
    if (n_boot > 0) {
      e <- bootstrap_contrasts(job, L, n_boot)
      q <- apply(e, 1, quantile, probs = c(0.025, 0.975), na.rm = TRUE)
      out[, `:=`(boot_ci95_low = exp(q[1, ]), boot_ci95_high = exp(q[2, ]), boot_n_refits = as.integer(rowSums(!is.na(e))))]
    }
    out
  }
  res <- parallel::mclapply(jobs, one, mc.cores = min(cores, length(jobs)), mc.preschedule = FALSE)
  failed <- !vapply(res, is.data.table, logical(1))
  if (any(failed)) stop("the intervals failed for ", sum(failed), " model(s): ", as.character(res[failed][[1]]))
  rbindlist(lapply(names(res), function(type) cbind(cell_type = type, res[[type]])))
}

excludes_one <- function(low, high) (!is.na(low) & low > 1) | (!is.na(high) & high < 1)

# ---------------------------------------------------------------------------------------------
# Patient-level summaries (the design of the patient-level analysis: pooled proportion per patient
# and site, exact rank tests by enumeration; nothing per patient is written)
# ---------------------------------------------------------------------------------------------

# Two-sided exact Mann-Whitney U test: permutation distribution of U over every allocation of the
# pooled mid-ranks (exact with ties).
exact_rank_sum <- function(x, y) {
  n1 <- length(x); n2 <- length(y)
  r <- rank(c(x, y))
  offset <- n1 * (n1 + 1) / 2
  u_obs <- sum(r[seq_len(n1)]) - offset
  us <- colSums(matrix(r[combn(n1 + n2, n1)], nrow = n1)) - offset
  tol <- 1e-9
  min(1, 2 * min(mean(us <= u_obs + tol), mean(us >= u_obs - tol)))
}

# Two-sided exact Wilcoxon signed-rank test: every sign pattern of the mid-ranks of the non-zero
# absolute differences (zero differences discarded).
exact_signed_rank <- function(d) {
  nz <- d[d != 0]
  n <- length(nz)
  if (n == 0) return(NA_real_)
  r <- rank(abs(nz))
  w_obs <- sum(r[nz > 0])
  ws <- as.matrix(expand.grid(rep(list(c(0, 1)), n))) %*% r
  tol <- 1e-9
  min(1, 2 * min(mean(ws <= w_obs + tol), mean(ws >= w_obs - tol)))
}

patient_level <- function(dat) {
  pp <- dat[, .(pooled = sum(y) / sum(n_total), mean_core = mean(y / n_total)), by = .(patient, site, side)]
  laterality <- function(site_level, label, test) {
    a <- pp[site == site_level & side == "right"]; b <- pp[site == site_level & side == "left_rectal"]
    data.table(contrast = label, pl_n_a = nrow(a), pl_n_b = nrow(b),
               pl_median_a = median(a$pooled), pl_median_b = median(b$pooled),
               pl_difference = median(a$pooled) - median(b$pooled),
               pl_difference_mean_core = median(a$mean_core) - median(b$mean_core),
               pl_n_positive = NA_integer_, pl_n_negative = NA_integer_,
               pl_test = if (test) "exact Mann-Whitney U" else "none",
               pl_p = if (test) exact_rank_sum(a$pooled, b$pooled) else NA_real_,
               pl_floor = 2 / choose(nrow(a) + nrow(b), nrow(a)))
  }
  paired <- function(value) {
    w <- dcast(pp, patient ~ site, value.var = value)
    w[!is.na(primary) & !is.na(liver_metastasis)]
  }
  w <- paired("pooled"); d <- w$liver_metastasis - w$primary
  w2 <- paired("mean_core")
  site <- data.table(contrast = "site", pl_n_a = nrow(w), pl_n_b = nrow(w),
                     pl_median_a = median(w$liver_metastasis), pl_median_b = median(w$primary),
                     pl_difference = median(d),
                     pl_difference_mean_core = median(w2$liver_metastasis - w2$primary),
                     pl_n_positive = sum(d > 0), pl_n_negative = sum(d < 0),
                     pl_test = "exact Wilcoxon signed-rank", pl_p = exact_signed_rank(d),
                     pl_floor = 2 / 2^nrow(w))
  rbind(laterality("primary", "laterality_primary", TRUE),
        laterality("liver_metastasis", "laterality_liver", FALSE), site)
}

# The same summaries as application/tma_composition.py writes them (pooled proportions), for the
# cross-check of --patient-level: one row per cell type and contrast.
read_tma_composition <- function(dir, th) {
  lf <- file.path(dir, sprintf("hvg_%s", th), "laterality_tests.csv")
  sf <- file.path(dir, sprintf("hvg_%s", th), "site_tests.csv")
  if (!file.exists(lf) || !file.exists(sf)) stop("--patient-level: laterality_tests.csv or site_tests.csv not found for threshold ", th)
  l <- fread(lf)[summary == "proportion_pooled"]
  s <- fread(sf)[summary == "proportion_pooled"]
  lat <- function(pattern, label) l[grepl(pattern, comparison), .(
    cell_type, contrast = label, ext_n_a = as.integer(n_a), ext_n_b = as.integer(n_b),
    ext_difference = difference_of_medians, ext_p = as.numeric(p_exact), ext_p_bh = as.numeric(p_adjusted_bh),
    ext_p_bh_all_labels = as.numeric(p_adjusted_bh_all_labels))]
  rbind(lat("^Primary tumours", "laterality_primary"), lat("^Liver metastases", "laterality_liver"),
        s[, .(cell_type, contrast = "site", ext_n_a = as.integer(n_pairs), ext_n_b = as.integer(n_pairs),
              ext_difference = median_paired_difference, ext_p = as.numeric(p_exact), ext_p_bh = as.numeric(p_adjusted_bh),
              ext_p_bh_all_labels = as.numeric(p_adjusted_bh_all_labels))])
}

same_number <- function(a, b, tol = 1e-9) (is.na(a) & is.na(b)) | (!is.na(a) & !is.na(b) & abs(a - b) <= tol)

direction <- function(x) fifelse(is.na(x), NA_character_, fifelse(x > 0, "higher", fifelse(x < 0, "lower", "none")))

# ---------------------------------------------------------------------------------------------
# One threshold
# ---------------------------------------------------------------------------------------------

CONTRAST_INFO <- data.table(
  contrast = c("laterality_primary", "laterality_liver", "site", "site_within_left_rectal", "site_within_right"),
  contrast_label = c("Right-sided vs left-sided or rectal, primary tumours",
                     "Right-sided vs left-sided or rectal origin, liver metastases",
                     "Liver metastasis vs primary tumour, averaged over the sides of the matched patients",
                     "Liver metastasis vs primary tumour, left-sided or rectal patients",
                     "Liver metastasis vs primary tumour, right-sided patients"),
  first_group = c("right-sided", "right-sided origin", "liver metastasis", "liver metastasis", "liver metastasis"),
  second_group = c("left-sided or rectal", "left-sided or rectal origin", "primary tumour", "primary tumour", "primary tumour"),
  in_table = c(TRUE, TRUE, TRUE, FALSE, FALSE))

analyse_threshold <- function(th, files, cohort, L, args) {
  tc <- type_counts(files[[paste0("annotation_", th)]], cohort)
  counts <- tc$counts
  cell_group <- list(
    PR = counts$site == "primary" & counts$side == "right",
    PL = counts$site == "primary" & counts$side == "left_rectal",
    MR = counts$site == "liver_metastasis" & counts$side == "right",
    ML = counts$site == "liver_metastasis" & counts$side == "left_rectal",
    P = counts$site == "primary", M = counts$site == "liver_metastasis")
  groups_of <- list(laterality_primary = c("PR", "PL"), laterality_liver = c("MR", "ML"), site = c("M", "P"),
                    site_within_left_rectal = c("ML", "PL"), site_within_right = c("MR", "PR"))
  na_ct <- data.table(contrast = rownames(L), log_or = NA_real_, se_log_or = NA_real_, odds_ratio = NA_real_,
                      ci95_low = NA_real_, ci95_high = NA_real_)
  # degrees of freedom of the t quantile of the REML interval: those of the patient-level
  # comparison of the same groups (two groups of patients for laterality, the patients with both
  # sites for site)
  n_pat <- vapply(cell_group, function(g) uniqueN(counts$patient[g]), integer(1))
  both <- counts[, .(both = uniqueN(site) == 2, side = side[1]), by = patient][both == TRUE]
  t_df <- c(laterality_primary = n_pat[["PR"]] + n_pat[["PL"]] - 2, laterality_liver = n_pat[["MR"]] + n_pat[["ML"]] - 2,
            site = nrow(both) - 1, site_within_left_rectal = sum(both$side == "left_rectal") - 1,
            site_within_right = sum(both$side == "right") - 1)
  rows <- list(); models <- list(); checks <- list(); fit_tables <- list(); jobs <- list()
  for (k in seq_along(tc$types)) {
    type <- tc$types[k]
    # one seed per threshold and cell type, so that a restart does not depend on the other fits
    set.seed(args$seed + 1000L * match(th, args$thresholds) + k)
    dat <- copy(counts)[, y := counts[[type]]][, .(patient, site, side, n_total, y)]
    presence <- vapply(cell_group, function(g) mean(dat$y[g] > 0), numeric(1))
    eligible <- vapply(groups_of, function(g) all(presence[g] >= args$min_presence), logical(1))
    pl <- patient_level(dat)
    # the multiple-testing family of a comparison: the cell types that meet the inclusion rule,
    # without the organ-content types in the site comparison
    pl[, pl_in_family := unname(eligible[contrast]) & !(type %in% ORGAN_CONTENT_TYPES & contrast == "site")]
    checks[[type]] <- cbind(cell_type = type, hvg_threshold = th, pl)

    res <- NULL; reml <- NULL; nopat <- NULL; lopo <- NULL; used_reduced <- FALSE
    if (any(eligible[c("laterality_primary", "laterality_liver", "site")])) {
      res <- fit_type(dat, L, args$n_restarts)
      fit_tables[[type]] <- cbind(cell_type = type, hvg_threshold = th, res$fit_table)
      nopat <- fit_once(dat, "nlminb", formula = NO_PATIENT_FORMULA)
      reml <- fit_once(dat, "nlminb", reml = TRUE)
      if (!is.null(res$fit)) {
        # patient variance at zero and no usable Hessian: the model without the patient effect has
        # the same likelihood and a usable covariance matrix
        if (res$singular && !usable_fit(res$fit) && usable_fit(nopat) &&
            abs(nopat$loglik - res$best_loglik) <= LOGLIK_TOL) {
          res$fit$beta <- nopat$beta; res$fit$vcov <- nopat$vcov; res$fit$dispersion <- nopat$dispersion
          res$status <- "converged, singular (patient variance at zero; interval from the model without the patient effect)"
          used_reduced <- TRUE
        }
        lopo <- leave_one_patient_out(dat, L)
      }
    }
    fitted <- !is.null(res) && !is.null(res$fit)
    ct <- if (fitted) contrast_table(res$fit$beta, res$fit$vcov, L) else copy(na_ct)
    ct[, eligible := eligible[contrast]]
    if (fitted) {
      par_list <- res$fit$fit$obj$env$parList(res$fit$fit$fit$par)
      disp <- intersect(c("betadisp", "betad"), names(par_list))[1]
      jobs[[type]] <- list(dat = dat, beta = res$fit$beta, se = ct$se_log_or, best_loglik = res$best_loglik,
                           sd_patient = res$fit$sd_patient, phi = res$fit$dispersion,
                           start = list(beta = par_list$beta, theta = par_list$theta, dispersion_name = disp,
                                        dispersion = par_list[[disp]]),
                           seed = args$seed + 500000L + 1000L * match(th, args$thresholds) + k)
    }
    reml_ok <- fitted && usable_fit(reml, reml = TRUE)
    rt <- if (reml_ok) contrast_table(reml$beta, reml$vcov, L) else copy(na_ct)
    ct[, `:=`(reml_odds_ratio = rt$odds_ratio, reml_ci95_low = rt$ci95_low, reml_ci95_high = rt$ci95_high)]
    t_q <- suppressWarnings(qt(0.975, pmax(t_df[ct$contrast], 0)))
    ct[, `:=`(reml_t_df = as.integer(t_df[contrast]), reml_t_ci95_low = exp(rt$log_or - t_q * rt$se_log_or),
              reml_t_ci95_high = exp(rt$log_or + t_q * rt$se_log_or))]
    if (fitted && !is.null(lopo)) {
      same <- sign(lopo) == sign(ct$log_or)
      ct[, `:=`(lopo_n_fits = as.integer(rowSums(!is.na(lopo))),
                lopo_n_same_direction = as.integer(rowSums(same, na.rm = TRUE)),
                lopo_or_min = exp(apply(lopo, 1, min, na.rm = TRUE)), lopo_or_max = exp(apply(lopo, 1, max, na.rm = TRUE)))]
    } else {
      ct[, `:=`(lopo_n_fits = NA_integer_, lopo_n_same_direction = NA_integer_, lopo_or_min = NA_real_, lopo_or_max = NA_real_)]
    }
    ct[, max_abs_diff_log_or_across_fits := if (fitted) res$max_abs_diff_log_or[contrast] else NA_real_]
    num <- c("log_or", "se_log_or", "odds_ratio", "ci95_low", "ci95_high", "reml_odds_ratio", "reml_ci95_low",
             "reml_ci95_high", "reml_t_ci95_low", "reml_t_ci95_high", "lopo_or_min", "lopo_or_max", "max_abs_diff_log_or_across_fits")
    for (v in num) ct[eligible == FALSE, (v) := NA_real_]
    for (v in c("lopo_n_fits", "lopo_n_same_direction")) ct[eligible == FALSE, (v) := NA_integer_]
    ct[, `:=`(
      n_patients_a = vapply(contrast, function(j) uniqueN(dat$patient[cell_group[[groups_of[[j]][1]]]]), integer(1)),
      n_cores_a = vapply(contrast, function(j) sum(cell_group[[groups_of[[j]][1]]]), integer(1)),
      presence_a = vapply(contrast, function(j) presence[[groups_of[[j]][1]]], numeric(1)),
      n_patients_b = vapply(contrast, function(j) uniqueN(dat$patient[cell_group[[groups_of[[j]][2]]]]), integer(1)),
      n_cores_b = vapply(contrast, function(j) sum(cell_group[[groups_of[[j]][2]]]), integer(1)),
      presence_b = vapply(contrast, function(j) presence[[groups_of[[j]][2]]], numeric(1)))]
    model_status <- if (is.null(res)) "not fitted: no contrast meets the inclusion rule" else res$status
    ct[, status := fifelse(eligible, model_status, "not estimated: absent from more than half of the cores of a group")]
    ct <- merge(ct, pl, by = "contrast", all.x = TRUE, sort = FALSE)
    ct[, model_direction := direction(log_or)]
    ct[, patient_level_direction := direction(pl_difference)]
    ct[, direction_agreement := fifelse(is.na(model_direction) | is.na(patient_level_direction), NA_character_,
                                fifelse(patient_level_direction == "none", "patient-level difference is zero",
                                fifelse(model_direction == patient_level_direction, "same", "opposite")))]
    ct[, organ_content := type %in% ORGAN_CONTENT_TYPES & grepl("^site", contrast)]
    rows[[type]] <- cbind(cell_type = type, hvg_threshold = th, ct)
    models[[type]] <- data.table(
      cell_type = type, hvg_threshold = th, cells_of_type = sum(dat$y), fitted = fitted,
      status = model_status,
      reported_fit = if (fitted) res$reported else NA_character_,
      convergence_code = if (fitted) res$fit$code else NA_integer_,
      pd_hessian = if (fitted) res$fit$pd_hessian else NA,
      max_gradient = if (fitted) res$fit$max_gradient else NA_real_,
      loglik = if (fitted) res$best_loglik else NA_real_,
      sd_patient = if (fitted) res$fit$sd_patient else NA_real_,
      singular = if (fitted) res$singular else NA,
      interval_from_model_without_patient_effect = used_reduced,
      dispersion_phi = if (fitted) res$fit$dispersion else NA_real_,
      overdispersion_rho = if (fitted) 1 / (1 + res$fit$dispersion) else NA_real_,
      loglik_without_patient_effect = if (fitted && valid_fit(nopat)) nopat$loglik else NA_real_,
      lr_statistic_patient_effect = if (fitted && valid_fit(nopat)) max(0, 2 * (res$best_loglik - nopat$loglik)) else NA_real_,
      reml_converged = if (fitted) reml_ok else NA,
      reml_sd_patient = if (reml_ok) reml$sd_patient else NA_real_,
      reml_dispersion_phi = if (reml_ok) reml$dispersion else NA_real_,
      n_fits = if (is.null(res)) 0L else res$n_fits,
      n_fits_valid = if (is.null(res)) 0L else res$n_ok,
      default_at_best_loglik = if (fitted) res$default_at_best else NA,
      bfgs_valid = if (fitted) res$bfgs_valid else NA,
      bfgs_at_best_loglik = if (fitted) res$bfgs_at_best else NA,
      n_restarts = if (fitted) args$n_restarts else NA_integer_,
      n_restarts_valid = if (fitted) res$n_restarts_valid else NA_integer_,
      n_restarts_at_best_loglik = if (fitted) res$n_restarts_at_best else NA_integer_,
      loglik_range_valid_fits = if (fitted) res$loglik_range_valid else NA_real_,
      sd_patient_min_at_best = if (fitted) res$sd_patient_range[1] else NA_real_,
      sd_patient_max_at_best = if (fitted) res$sd_patient_range[2] else NA_real_,
      warnings_reported_fit = if (fitted) paste(res$fit$warnings, collapse = " | ") else "")
  }
  check <- rbindlist(checks)
  # Benjamini-Hochberg within each comparison, over the cell types of its family (as the
  # patient-level analysis) and, beside it, over every cell type
  check[, pl_p_bh := NA_real_]
  check[pl_in_family == TRUE, pl_p_bh := p.adjust(pl_p, method = "BH"), by = contrast]
  check[, pl_p_bh_all_labels := p.adjust(pl_p, method = "BH"), by = contrast]
  models <- rbindlist(models)
  long <- rbindlist(rows)
  long <- merge(long, model_intervals(jobs, L, args$n_boot, args$cores), by = c("cell_type", "contrast"),
                all.x = TRUE, sort = FALSE)
  long[eligible == FALSE, `:=`(profile_ci95_low = NA_real_, profile_ci95_high = NA_real_, boot_ci95_low = NA_real_,
                               boot_ci95_high = NA_real_, boot_n_refits = NA_integer_)]
  long[, wald_excludes_1 := fifelse(is.na(se_log_or), NA, excludes_one(ci95_low, ci95_high))]
  long[, profile_excludes_1 := fifelse(is.na(log_or), NA, excludes_one(profile_ci95_low, profile_ci95_high))]
  long[, boot_excludes_1 := fifelse(is.na(log_or) | is.na(boot_n_refits), NA, excludes_one(boot_ci95_low, boot_ci95_high))]
  long[, reml_t_excludes_1 := fifelse(is.na(reml_t_ci95_low) | is.na(reml_t_ci95_high), NA,
                                      excludes_one(reml_t_ci95_low, reml_t_ci95_high))]
  long <- merge(long, check[, .(cell_type, contrast, pl_p_bh, pl_p_bh_all_labels)], by = c("cell_type", "contrast"),
                all.x = TRUE, sort = FALSE)
  long <- merge(long, models[, .(cell_type, convergence_code, pd_hessian, sd_patient, singular, dispersion_phi,
                                 overdispersion_rho, reml_sd_patient, default_at_best_loglik, bfgs_valid,
                                 bfgs_at_best_loglik, n_restarts, n_restarts_at_best_loglik)],
                by = "cell_type", all.x = TRUE, sort = FALSE)
  list(long = long, models = models, check = check, fit_table = rbindlist(fit_tables),
       n_annotated = tc$n_annotated, types = tc$types)
}

# ---------------------------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------------------------

# Counts behind the text: per threshold, the fitted and singular models, the estimable contrasts
# of the supplementary table, their direction against the patient-level summary, and the
# intervals that exclude 1 under each method; under "all", the contrasts estimable at every
# threshold and those whose model direction is the same at every threshold.
# number of TRUE values; missing when the flag was computed for no contrast
n_true <- function(x) if (length(x) && all(is.na(x))) NA_integer_ else sum(x, na.rm = TRUE)

summary_counts <- function(long, models, thresholds) {
  est <- long[in_table == TRUE & eligible == TRUE & !is.na(log_or)]
  one <- function(th) {
    d <- est[hvg_threshold == th]; m <- models[hvg_threshold == th]
    opp <- d[direction_agreement == "opposite"]
    every <- d$wald_excludes_1 & d$profile_excludes_1 & d$boot_excludes_1 & d$reml_t_excludes_1
    q <- c(models_fitted = sum(m$fitted), models_singular = sum(m$singular %in% TRUE),
           contrasts_estimable = nrow(d),
           same_direction = sum(d$direction_agreement == "same"),
           opposite_direction = nrow(opp),
           patient_level_difference_zero = sum(d$direction_agreement == "patient-level difference is zero"),
           opposite_direction_wald_spans_1 = n_true(!opp$wald_excludes_1),
           opposite_direction_profile_spans_1 = n_true(!opp$profile_excludes_1),
           opposite_direction_bootstrap_spans_1 = n_true(!opp$boot_excludes_1),
           opposite_direction_reml_t_spans_1 = n_true(!opp$reml_t_excludes_1),
           wald_excludes_1 = n_true(d$wald_excludes_1),
           profile_excludes_1 = n_true(d$profile_excludes_1),
           bootstrap_excludes_1 = n_true(d$boot_excludes_1),
           reml_t_excludes_1 = n_true(d$reml_t_excludes_1),
           every_interval_excludes_1 = n_true(every),
           wald_excludes_1_singular_fit = n_true(d$wald_excludes_1 & d$singular),
           every_interval_excludes_1_singular_fit = n_true(every & d$singular))
    data.table(hvg_threshold = as.character(th), quantity = names(q), value = as.integer(q))
  }
  per <- est[, .(n = .N, one_direction = uniqueN(sign(log_or)) == 1), by = .(cell_type, contrast)][n == length(thresholds)]
  rbind(rbindlist(lapply(thresholds, one)),
        data.table(hvg_threshold = "all",
                   quantity = c("contrasts_estimable_at_every_threshold", "same_model_direction_at_every_threshold"),
                   value = c(nrow(per), sum(per$one_direction))))
}

# The methods whose interval excludes 1, as text for the supplementary table.
methods_excluding_one <- function(wald, profile, boot, reml_t) {
  vapply(seq_along(wald), function(i) {
    m <- c("Wald", "profile", "bootstrap", "REML-t")[c(isTRUE(wald[i]), isTRUE(profile[i]), isTRUE(boot[i]), isTRUE(reml_t[i]))]
    if (length(m)) paste(m, collapse = ", ") else "none"
  }, character(1))
}

# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------

main <- function() {
  args <- parse_args(commandArgs(trailingOnly = TRUE))
  if (file.exists(file.path(args$out, "supp_table_tma_hierarchical.csv")) && !args$overwrite)
    stop("the output folder already holds supp_table_tma_hierarchical.csv; give another folder or --overwrite")
  dir.create(args$out, recursive = TRUE, showWarnings = FALSE)
  setDTthreads(1)
  files <- input_files(args$root, args$tma_run, args$layer, args$thresholds)
  cohort <- build_cohort(files)
  sizes <- group_sizes(cohort$core)
  matched <- cohort$core[, .(both = uniqueN(site) == 2, side = side[1]), by = patient][both == TRUE]
  if (nrow(matched) == 0) stop("no patient with both a primary-tumour and a liver-metastasis core")
  w_right <- mean(matched$side == "right")
  L <- contrast_vectors(w_right)
  if (is.null(files$fov_summary)) cat("FOV summary not found: the FOVs of the metadata are used as they are\n")
  cat(sprintf("cohort: %d patients, %d cores, %d cells; matched patients %d (right-sided %d); w_right = %.6f\n",
              uniqueN(cohort$core$patient), nrow(cohort$core), sum(cohort$core$n_total), nrow(matched),
              sum(matched$side == "right"), w_right))
  print(cohort$flow); print(sizes)

  res <- lapply(args$thresholds, analyse_threshold, files = files, cohort = cohort, L = L, args = args)
  long <- rbindlist(lapply(res, `[[`, "long"))
  models <- rbindlist(lapply(res, `[[`, "models"))
  check <- rbindlist(lapply(res, `[[`, "check"))
  fit_table <- rbindlist(lapply(res, `[[`, "fit_table"))
  long <- merge(long, CONTRAST_INFO, by = "contrast", sort = FALSE)
  long[, hvg_threshold := factor(hvg_threshold, levels = args$thresholds)]
  long[, contrast := factor(contrast, levels = CONTRAST_INFO$contrast)]
  setorder(long, hvg_threshold, cell_type, contrast)
  long[, w_right := w_right]
  first <- c("cell_type", "hvg_threshold", "contrast", "contrast_label", "first_group", "second_group", "in_table",
             "eligible", "status", "odds_ratio", "ci95_low", "ci95_high", "profile_ci95_low", "profile_ci95_high",
             "boot_ci95_low", "boot_ci95_high", "boot_n_refits", "reml_t_ci95_low", "reml_t_ci95_high", "reml_t_df",
             "log_or", "se_log_or", "wald_excludes_1", "profile_excludes_1", "boot_excludes_1", "reml_t_excludes_1",
             "model_direction", "patient_level_direction",
             "direction_agreement", "organ_content")
  setcolorder(long, c(first, setdiff(names(long), first)))

  pct <- function(th) sprintf("%s%%", format(100 * as.numeric(as.character(th)), trim = TRUE))
  sz <- long[in_table == TRUE, .(
    cell_type, hvg_threshold = pct(hvg_threshold), contrast = contrast_label,
    odds_ratio = signif(odds_ratio, 3), ci95_low = signif(ci95_low, 3), ci95_high = signif(ci95_high, 3),
    profile_ci95_low = signif(profile_ci95_low, 3), profile_ci95_high = signif(profile_ci95_high, 3),
    bootstrap_ci95_low = signif(boot_ci95_low, 3), bootstrap_ci95_high = signif(boot_ci95_high, 3),
    reml_t_ci95_low = signif(reml_t_ci95_low, 3), reml_t_ci95_high = signif(reml_t_ci95_high, 3),
    reml_t_df = fifelse(eligible, reml_t_df, NA_integer_),
    intervals_excluding_1 = fifelse(eligible & !is.na(odds_ratio),
                                    methods_excluding_one(wald_excludes_1, profile_excludes_1, boot_excludes_1,
                                                          reml_t_excludes_1), ""),
    first_group, patients_first_group = n_patients_a, cores_first_group = n_cores_a,
    second_group, patients_second_group = n_patients_b, cores_second_group = n_cores_b,
    status,
    patient_level_direction = fifelse(is.na(patient_level_direction), "", patient_level_direction),
    direction_agreement = fifelse(eligible & !is.na(direction_agreement), direction_agreement, "not compared"),
    note = fifelse(organ_content & eligible, "organ content of the liver cores", ""))]

  counts <- summary_counts(long, models, args$thresholds)

  fwrite(sz, file.path(args$out, "supp_table_tma_hierarchical.csv"))
  fwrite(long, file.path(args$out, "glmm_sensitivity.csv"))
  fwrite(counts, file.path(args$out, "summary_counts.csv"))
  fwrite(models, file.path(args$out, "model_fits.csv"))
  fwrite(fit_table, file.path(args$out, "optimizer_checks.csv"))
  fwrite(sizes, file.path(args$out, "group_sizes.csv"))
  fwrite(cohort$flow, file.path(args$out, "cohort_flow.csv"))

  # comparisons with other outputs, after the tables of the model are written; a disagreement
  # is recorded in run_info.json and ends the run with an error
  disagreements <- character()
  cross_check <- "not run (--patient-level not given)"
  if (nzchar(args$patient_level)) {
    ext <- tryCatch(rbindlist(lapply(args$thresholds, function(th)
      cbind(hvg_threshold = th, read_tma_composition(args$patient_level, th)))), error = function(e) conditionMessage(e))
    if (is.character(ext)) {
      disagreements <- c(disagreements, ext)
      cross_check <- list(error = ext)
    } else {
      check <- merge(check, ext, by = c("cell_type", "hvg_threshold", "contrast"), all.x = TRUE, sort = FALSE)
      check[, matches_tma_composition := !is.na(ext_n_a) & pl_n_a == ext_n_a & pl_n_b == ext_n_b &
              same_number(pl_difference, ext_difference) & same_number(pl_p, ext_p) & same_number(pl_p_bh, ext_p_bh) &
              same_number(pl_p_bh_all_labels, ext_p_bh_all_labels)]
      tables <- unlist(lapply(args$thresholds, function(th)
        file.path(args$patient_level, sprintf("hvg_%s", th), c("laterality_tests.csv", "site_tests.csv"))))
      cross_check <- list(
        source = "laterality_tests.csv and site_tests.csv of application/tma_composition.py (pooled proportions)",
        rows_compared = nrow(check), rows_matching = sum(check$matches_tma_composition),
        tables = lapply(tables, function(f) list(path = f, md5 = unname(tools::md5sum(f)))))
      if (!all(check$matches_tma_composition))
        disagreements <- c(disagreements, sprintf("the patient-level summaries differ from tma_composition.py in %d of %d rows",
                                        sum(!check$matches_tma_composition), nrow(check)))
    }
  }
  fwrite(check, file.path(args$out, "patient_level_check.csv"))
  groups_check <- "not run (--expect-groups not given)"
  if (nzchar(args$expect_groups)) {
    same <- file.exists(args$expect_groups) &&
      isTRUE(all.equal(as.data.frame(fread(args$expect_groups)), as.data.frame(sizes), check.attributes = FALSE))
    groups_check <- list(reference = args$expect_groups, identical = same)
    if (!same) disagreements <- c(disagreements, "group_sizes.csv differs from the table given with --expect-groups")
  }

  info <- list(
    script = "application/tma_glmm.R",
    date = format(Sys.time(), "%Y-%m-%d %H:%M:%S"),
    arguments = list(root = args$root, tma_run = MASK, out = args$out, layer = args$layer,
                     thresholds = args$thresholds, min_presence = args$min_presence,
                     n_restarts = args$n_restarts, n_boot = args$n_boot, cores = args$cores, seed = args$seed,
                     patient_level = args$patient_level, expect_groups = args$expect_groups),
    seed_rule = "set.seed(seed + 1000 * index of the threshold + index of the cell type in alphabetical order) before the fits of each cell type",
    model = "cbind(y, n_total - y) ~ site * side + (1 | patient), betabinomial(link = \"logit\"), glmmTMB, maximum likelihood",
    reference_levels = list(site = "primary", side = "left_rectal"),
    intervals = list(
      wald = "estimate plus or minus 1.96 standard errors of the fixed-effect covariance matrix (ci95_low, ci95_high)",
      profile = "profile likelihood by constrained refits, chi-square cut-off with one degree of freedom (profile_ci95_low, profile_ci95_high)",
      reml_t = "REML estimate plus or minus the 0.975 quantile of the t distribution times the REML standard error; degrees of freedom (reml_t_df): patients of the two groups minus 2 for the laterality contrasts, patients with both sites minus 1 for the site contrasts (reml_t_ci95_low, reml_t_ci95_high)",
      bootstrap = sprintf("parametric bootstrap, %d draws per model, 2.5 and 97.5 percent quantiles of the refitted contrasts (boot_ci95_low, boot_ci95_high); seed of a model: seed + 500000 + 1000 * index of the threshold + index of the cell type", args$n_boot)),
    fov_summary = if (is.null(files$fov_summary)) "not found: the FOVs of the metadata are used as they are" else
      "identical to the metadata (FOVs and number of cells)",
    w_right = w_right,
    contrasts = lapply(split(L, rownames(L)), function(v) setNames(as.list(v), COEF_NAMES)),
    singular_sd_threshold = SINGULAR_SD, loglik_tolerance = LOGLIK_TOL,
    checks = c("nlminb (default)", "optim BFGS",
               sprintf("%d nlminb restarts (fixed effects and log-dispersion: estimate plus N(0, 1); log patient sd: N(0, 1))", args$n_restarts),
               "REML refit", "model without the patient effect", "leave-one-patient-out refits"),
    patient_level_cross_check = cross_check,
    group_sizes_check = groups_check,
    disagreements = as.list(disagreements),
    cells_annotated = setNames(lapply(res, `[[`, "n_annotated"), args$thresholds),
    cell_types = setNames(lapply(res, `[[`, "types"), args$thresholds),
    inputs = lapply(files, function(f) list(path = mask_run(f, args$tma_run), md5 = unname(tools::md5sum(f)),
                                            bytes = file.size(f))),
    versions = list(R = R.version.string, glmmTMB = as.character(packageVersion("glmmTMB")),
                    TMB = as.character(packageVersion("TMB")), Matrix = as.character(packageVersion("Matrix")),
                    data.table = as.character(packageVersion("data.table"))),
    platform = R.version$platform)
  writeLines(jsonlite::toJSON(info, auto_unbox = TRUE, pretty = TRUE, digits = NA), file.path(args$out, "run_info.json"))

  if ("matches_tma_composition" %in% names(check))
    cat(sprintf("\npatient-level summaries against tma_composition.py: %d of %d rows identical (difference, n, exact p, both BH)\n",
                sum(check$matches_tma_composition), nrow(check)))
  cat("\nmodel fits\n")
  print(models[, .(cell_type, th = hvg_threshold, status = substr(status, 1, 46), sd_patient = signif(sd_patient, 3),
                   reml_sd = signif(reml_sd_patient, 3), phi = signif(dispersion_phi, 3),
                   lr_patient = signif(lr_statistic_patient_effect, 3), default_best = default_at_best_loglik,
                   bfgs_valid, bfgs_best = bfgs_at_best_loglik, restarts_best = n_restarts_at_best_loglik)], nrows = 200)
  cat("\nSupplementary Table 6\n")
  print(sz[, .(cell_type, th = hvg_threshold, contrast = substr(contrast, 1, 34), odds_ratio, ci95_low, ci95_high,
               profile_ci95_low, profile_ci95_high, bootstrap_ci95_low, bootstrap_ci95_high, reml_t_ci95_low,
               reml_t_ci95_high, excluding_1 = intervals_excluding_1, status = substr(status, 1, 20),
               direction_agreement)], nrows = 200)
  cat("\nsummary counts\n")
  print(dcast(counts, quantity ~ hvg_threshold, value.var = "value"), nrows = 100)
  cat("\noutputs written to", args$out, "\n")
  if (length(disagreements)) stop(paste(disagreements, collapse = "; "))
}

# run when called with Rscript; tma_glmm_check.R sources this file for its functions
if (sys.nframe() == 0L) main()
