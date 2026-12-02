#!/usr/bin/env Rscript
# Check of application/tma_glmm.R. The same beta-binomial mixed model is written out by hand,
# the patient effect is integrated numerically (trapezoid rule on a fine grid, no Laplace
# approximation), and the likelihood is maximized with nlminb. It compares the Laplace
# approximation of glmmTMB, used there with few patients, with a second implementation of the
# likelihood, of the contrasts and of their Wald intervals.
#
#     Rscript --vanilla application/tma_glmm_check.R --root "<cohort output root>" \
#         --tma-run "<TMA run folder>" --out "<output folder>"
#
# Same arguments as tma_glmm.R. Writes quadrature_check.csv (one row per cell type, threshold
# and contrast) to the output folder. Nothing per patient or per core is written.

script_dir <- function() {
  a <- commandArgs(FALSE)
  f <- sub("^--file=", "", a[grepl("^--file=", a)])
  if (!length(f)) stop("run this file with Rscript")
  dirname(normalizePath(f[1]))
}
source(file.path(script_dir(), "tma_glmm.R"))

GRID_HALF_WIDTH <- 8      # in standard deviations of the patient effect
GRID_POINTS <- 801

# log density of the beta-binomial with mean mu and dispersion phi (the parameterization of
# glmmTMB: shape parameters mu * phi and (1 - mu) * phi)
log_betabinom <- function(y, n, mu, phi) {
  a <- mu * phi; b <- (1 - mu) * phi
  lchoose(n, y) + lbeta(y + a, n - y + b) - lbeta(a, b)
}

log_sum_exp <- function(v) { m <- max(v); m + log(sum(exp(v - m))) }

# marginal log-likelihood; par = (beta[1:4], log sd of the patient effect, log phi)
make_loglik <- function(dat) {
  X <- model.matrix(~ site * side, data = dat)
  stopifnot(identical(colnames(X), COEF_NAMES))
  by_patient <- split(seq_len(nrow(dat)), dat$patient, drop = TRUE)
  z <- seq(-GRID_HALF_WIDTH, GRID_HALF_WIDTH, length.out = GRID_POINTS)
  h <- z[2] - z[1]
  log_w <- dnorm(z, log = TRUE) + log(h)
  log_w[c(1, GRID_POINTS)] <- log_w[c(1, GRID_POINTS)] + log(0.5)
  function(par) {
    eta <- as.numeric(X %*% par[1:4]); sd <- exp(par[5]); phi <- exp(par[6])
    total <- 0
    for (rows in by_patient) {
      lin <- outer(eta[rows], sd * z, "+")                       # cores x grid points
      ll <- log_betabinom(dat$y[rows], dat$n_total[rows], plogis(lin), phi)
      total <- total + log_sum_exp(log_w + colSums(ll))
    }
    total
  }
}

check_type <- function(dat, L) {
  ref <- fit_once(dat, "nlminb")
  if (!valid_fit(ref)) return(NULL)
  loglik <- make_loglik(dat)
  start <- c(ref$beta[COEF_NAMES], log(max(ref$sd_patient, 1e-3)), log(ref$dispersion))
  opt <- nlminb(start, function(p) -loglik(p), lower = c(rep(-Inf, 4), -12, -Inf),
                control = list(iter.max = 2000, eval.max = 4000))
  # central-difference gradient at the solution, as the convergence evidence (the optimizer works
  # with numerical derivatives and can stop with a "false convergence" message at the optimum)
  grad <- vapply(seq_along(opt$par), function(j) {
    e <- replace(numeric(length(opt$par)), j, 1e-4)
    (loglik(opt$par + e) - loglik(opt$par - e)) / 2e-4
  }, numeric(1))
  beta <- setNames(opt$par[1:4], COEF_NAMES)
  # Wald covariance of the fixed effects from the numerical Hessian; when the patient variance is
  # at zero its parameter is left out (the Hessian is flat in that direction)
  singular <- exp(opt$par[5]) < SINGULAR_SD
  keep <- if (singular) c(1:4, 6) else 1:6
  H <- optimHess(opt$par, function(p) -loglik(p))[keep, keep]
  V <- tryCatch(solve(H)[1:4, 1:4], error = function(e) NULL)
  if (!is.null(V)) dimnames(V) <- list(COEF_NAMES, COEF_NAMES)
  a <- contrast_table(ref$beta, ref$vcov, L)
  b <- contrast_table(beta, V, L)
  data.table(contrast = a$contrast,
             log_or_glmmTMB = a$log_or, se_glmmTMB = a$se_log_or,
             log_or_quadrature = b$log_or, se_quadrature = b$se_log_or,
             abs_diff_log_or = abs(a$log_or - b$log_or),
             ratio_se = b$se_log_or / a$se_log_or,
             loglik_glmmTMB = ref$loglik, loglik_quadrature_at_glmmTMB_estimates = loglik(start),
             loglik_quadrature = -opt$objective, quadrature_convergence = opt$convergence,
             quadrature_max_abs_gradient_fixed_effects = max(abs(grad[1:4])),
             sd_patient_glmmTMB = ref$sd_patient, sd_patient_quadrature = exp(opt$par[5]),
             phi_glmmTMB = ref$dispersion, phi_quadrature = exp(opt$par[6]))
}

check_main <- function() {
  args <- parse_args(commandArgs(trailingOnly = TRUE))
  if (file.exists(file.path(args$out, "quadrature_check.csv")) && !args$overwrite)
    stop("the output folder already holds quadrature_check.csv; give another folder or --overwrite")
  dir.create(args$out, recursive = TRUE, showWarnings = FALSE)
  files <- input_files(args$root, args$tma_run, args$layer, args$thresholds)
  cohort <- build_cohort(files)
  matched <- cohort$core[, .(both = uniqueN(site) == 2, side = side[1]), by = patient][both == TRUE]
  L <- contrast_vectors(mean(matched$side == "right"))[c("laterality_primary", "laterality_liver", "site"), ]
  out <- list()
  for (th in args$thresholds) {
    tc <- type_counts(files[[paste0("annotation_", th)]], cohort)
    for (type in tc$types) {
      dat <- copy(tc$counts)[, y := tc$counts[[type]]][, .(patient, site, side, n_total, y)]
      presence <- function(g) mean(dat$y[g] > 0) >= args$min_presence
      P <- dat$site == "primary"; R <- dat$side == "right"
      eligible <- c(laterality_primary = presence(P & R) && presence(P & !R),
                    laterality_liver = presence(!P & R) && presence(!P & !R),
                    site = presence(P) && presence(!P))
      if (!any(eligible)) next
      res <- check_type(dat, L)
      if (is.null(res)) next
      res[, eligible := eligible[contrast]]
      out[[paste(th, type)]] <- cbind(cell_type = type, hvg_threshold = th, res)
    }
  }
  out <- rbindlist(out)
  fwrite(out, file.path(args$out, "quadrature_check.csv"))
  e <- out[eligible == TRUE]
  cat(sprintf("quadrature check: %d models, %d eligible contrasts\n", uniqueN(out[, .(cell_type, hvg_threshold)]), nrow(e)))
  cat(sprintf("largest |difference| of a log odds ratio: %.5f; standard-error ratio (quadrature / glmmTMB): %.4f to %.4f\n",
              max(e$abs_diff_log_or), min(e$ratio_se, na.rm = TRUE), max(e$ratio_se, na.rm = TRUE)))
  cat(sprintf("largest |log-likelihood difference| at the glmmTMB estimates: %.5f\n",
              max(abs(out$loglik_glmmTMB - out$loglik_quadrature_at_glmmTMB_estimates))))
  print(unique(out[, .(cell_type, th = hvg_threshold, ll_glmmTMB = round(loglik_glmmTMB, 4),
                       ll_quad_same_par = round(loglik_quadrature_at_glmmTMB_estimates, 4),
                       ll_quad = round(loglik_quadrature, 4), sd_glmmTMB = signif(sd_patient_glmmTMB, 3),
                       sd_quad = signif(sd_patient_quadrature, 3), phi_glmmTMB = signif(phi_glmmTMB, 4),
                       phi_quad = signif(phi_quadrature, 4))]), nrows = 100)
  cat("\nwritten:", file.path(args$out, "quadrature_check.csv"), "\n")
}

if (sys.nframe() == 0L) check_main()
