test_that("a Gaussian copula joins a continuous response, a count and a response of 0 and 1", {
  skip_without_library()
  set.seed(6)
  n <- 400L
  score <- matrix(stats::rnorm(3L * n), n) %*% chol(matrix(c(1, 0.6, 0.4, 0.6, 1, 0.3, 0.4, 0.3, 1), 3))
  d <- data.frame(x = stats::rnorm(n))
  d$y <- 1 + d$x + score[, 1L]
  d$k <- stats::qpois(stats::pnorm(score[, 2L]), exp(1 + 0.3 * d$x))
  d$b <- as.integer(score[, 3L] > 0)
  m <- laplace_model(
    response = c(y, k, b),
    distrib = gaussian_copula(margins = list(gaussian1_distrib(), poisson_distrib(), bernoulli_distrib())),
    formula = list(mu ~ 1 + x)
  )
  f <- laplace(model = m, data = d)
  expect_identical(convergence(f)@state, "converged")
  rho <- unlist(fitted(f, what = correlation_values())[1L, ])
  expect_lt(max(abs(rho - c(0.6, 0.4, 0.3))), 0.15)
  expect_true(all(is.na(residuals(f, type = quantile_residuals(seed = 1))$joint)))
  r <- residuals(f, type = quantile_residuals(seed = 1))
  expect_gt(stats::ks.test(r[["residual(k)"]], "pnorm")$p.value, 0.001)
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  expect_identical(sort(unique(plot(f)$data$line)), c("b", "k", "y"))
  expect_s3_class(plot(f, what = simulation_plot()), "patchwork")
  p <- predict(f, newdata = data.frame(x = c(0, 1)), what = moment_values(), interval = confidence_interval())
  expect_true(all(p[["mean(b).lower"]] > 0 & p[["mean(b).upper"]] < 1 & p[["mean(k).lower"]] > 0))
})
