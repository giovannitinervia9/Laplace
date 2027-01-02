test_that("a Gaussian copula joins a continuous response and two censored ones", {
  skip_without_library()
  set.seed(5)
  n <- 400L
  score <- matrix(stats::rnorm(3L * n), n) %*% chol(matrix(c(1, 0.6, 0.4, 0.6, 1, 0.3, 0.4, 0.3, 1), 3))
  d <- data.frame(x = stats::rnorm(n))
  d$cost <- 1 + d$x + score[, 1L]
  life <- 2 + 0.5 * d$x + score[, 2L]
  d$time <- pmin(life, 3)
  d$died <- as.integer(life <= 3)
  d$low <- floor(score[, 3L])
  d$high <- d$low + 1
  m <- laplace_model(
    response = c(cost, right_censored_response(time = time, event = died), interval_censored_response(lower = low, upper = high)),
    distrib = gaussian_copula(margins = list(gaussian1_distrib(), gaussian1_distrib(), gaussian1_distrib())),
    formula = list(mu ~ 1 + x)
  )
  f <- laplace(model = m, data = d)
  expect_identical(convergence(f)@state, "converged")
  expect_true(all(c("mu[cost]:x", "mu[time]:x", "mu[low]:x") %in% names(coef(f))))
  expect_lt(abs(coef(f)[["mu[time]:x"]] - 0.5), 0.2)
  rho <- unlist(fitted(f, what = correlation_values())[1L, ])
  expect_lt(max(abs(rho - c(0.6, 0.4, 0.3))), 0.15)
  r <- residuals(f, type = quantile_residuals(seed = 1))
  expect_gt(stats::ks.test(r[["residual(time)"]], "pnorm")$p.value, 0.001)
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  expect_s3_class(plot(f), "ggplot")
  expect_error(plot(f, what = simulation_plot()), "when one is censored", fixed = TRUE)
  expect_named(simulate(f, nsim = 1, seed = 1), c("sim_1(cost)", "sim_1(time)", "sim_1(low)"))
})
