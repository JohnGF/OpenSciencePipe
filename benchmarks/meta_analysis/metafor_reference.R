suppressPackageStartupMessages(library(metafor))

output <- commandArgs(trailingOnly = TRUE)[1L]
options(digits = 17)
bcg <- escalc(measure = "RR", ai = tpos, bi = tneg, ci = cpos, di = cneg,
              data = dat.bcg)
writing <- dat.bangertdrowns2004
fixtures <- list(
  bcg_log_risk_ratio = bcg[c("yi", "vi")],
  writing_to_learn = writing[c("yi", "vi")],
  zero_heterogeneity = data.frame(yi = c(0.20, 0.21, 0.22, 0.23),
                                  vi = c(0.08, 0.07, 0.08, 0.09)),
  high_precision_probe = data.frame(yi = c(0.20, 0.21, 0.24, 0.18),
                                    vi = c(0.00001, 0.01, 0.015, 0.02))
)
results <- lapply(names(fixtures), function(name) {
  input <- fixtures[[name]]
  stopifnot(all(is.finite(input$yi)), all(is.finite(input$vi)), all(input$vi > 0))
  write.csv(input, file.path(output, paste0(name, ".csv")), row.names = FALSE)
  fixed <- rma.uni(yi, vi, data = input, method = "FE", test = "z")
  random <- rma.uni(yi, vi, data = input, method = "DL", test = "z")
  data.frame(
    case = name, k_studies = random$k,
    fixed_estimate = as.numeric(coef(fixed)), fixed_se = fixed$se,
    fixed_ci_lower = fixed$ci.lb, fixed_ci_upper = fixed$ci.ub,
    random_estimate = as.numeric(coef(random)), random_se = random$se,
    random_ci_lower = random$ci.lb, random_ci_upper = random$ci.ub,
    q = random$QE, i_squared_pct = random$I2, tau_squared = random$tau2,
    metafor = as.character(packageVersion("metafor"))
  )
})
write.csv(do.call(rbind, results), file.path(output, "metafor.csv"), row.names = FALSE)
