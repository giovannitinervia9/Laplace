# adaptive_quadrature(): the likelihood against integrate(), the comparison of fits, and what is refused.

few_rows <- function() {
  set.seed(3)
  d <- data.frame(g = gl(80, 3), x = stats::rnorm(240))
  d$y <- stats::rbinom(240, 1, stats::plogis(0.3 + d$x + stats::rnorm(80, sd = 1.2)[d$g]))
  d
}

fit_binary <- function(d, integral, distrib = gaussian1_distrib()) {
  laplace(
    model = laplace_model(response = y, distrib = bernoulli_distrib(), formula = list(mu ~ 1 + x + random(1 | g, distrib = distrib))),
    data = d, outer_criterion = ml(integral = integral)
  )
}

test_that("the likelihood with adaptive_quadrature() is the integral over the effects", {
  skip_without_library()
  d <- few_rows()
  f <- fit_binary(d, adaptive_quadrature())
  b <- coef(f)
  sigma <- summary(f)@hyperparameters$estimate
  linear <- b[["mu:(Intercept)"]] + b[["mu:x"]] * d$x
  by_level <- vapply(split(seq_len(nrow(d)), d$g), function(i) {
    of_effect <- function(u) {
      vapply(u, function(v) prod(stats::dbinom(d$y[i], 1, stats::plogis(linear[i] + v))), 0) * stats::dnorm(u, sd = sigma)
    }
    log(stats::integrate(of_effect, -Inf, Inf, rel.tol = 1e-10)$value)
  }, 0)
  expect_equal(as.numeric(logLik(f)), sum(by_level), tolerance = 1e-6)
  k <- convergence(f)
  expect_identical(k@state, "converged")
  expect_identical(k@integral$points, 15)
  expect_lt(abs(k@integral$log_likelihood_change), 0.01)
  expect_match(capture.output(print(f)), "outer criterion: ml(integral = adaptive_quadrature(points = 15))", fixed = TRUE, all = FALSE)
})

test_that("fits with adaptive_quadrature() are compared with each other only", {
  skip_without_library()
  d <- few_rows()
  f <- fit_binary(d, adaptive_quadrature())
  heavy <- fit_binary(d, adaptive_quadrature(points = 25), fixed_distrib(distrib = student_t1_distrib(), values = c(nu = 4)))
  expect_identical(nrow(AIC(f, heavy)), 2L)
  expect_error(AIC(f, fit_binary(d, laplace_approximation())), "cannot be compared: one integrates the random effects with `adaptive_quadrature()`", fixed = TRUE)
})

test_that("what adaptive_quadrature() cannot integrate is refused in plain words", {
  skip_without_library()
  d <- few_rows()
  refuse <- function(formula) {
    m <- laplace_model(response = y, distrib = bernoulli_distrib(), formula = list(formula))
    tryCatch(laplace(model = m, data = d, outer_criterion = ml(integral = adaptive_quadrature())), laplace_error = conditionMessage)
  }
  expect_match(refuse(mu ~ 1 + x), "needs random effects, and the model has none", fixed = TRUE)
  expect_match(refuse(mu ~ 1 + random(1 + x | g)), "integrates one effect for each level in this version, and here each level has 2", fixed = TRUE)
  expect_match(refuse(mu ~ 1 + s(x) + random(1 | g)), "is not available with other penalized terms", fixed = TRUE)
})
