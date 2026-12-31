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
  expect_match(capture.output(print(f)), "outer criterion: ml(integral = adaptive_quadrature())", fixed = TRUE, all = FALSE)
})

test_that("two effects for each level are integrated together", {
  skip_without_library()
  set.seed(8)
  d <- data.frame(g = gl(60, 5), x = stats::runif(300, -1, 1))
  d$y <- stats::rpois(300, exp(0.5 + 0.4 * d$x + stats::rnorm(60, sd = 0.6)[d$g] + stats::rnorm(60, sd = 0.5)[d$g] * d$x))
  fit <- function(integral) {
    laplace(
      model = laplace_model(response = y, distrib = poisson_distrib(), formula = list(mu ~ 1 + x + random(1 + x | g))),
      data = d, outer_criterion = ml(integral = integral)
    )
  }
  f <- fit(adaptive_quadrature())
  k <- convergence(f)
  expect_identical(c(k@integral$points, k@integral$check_points), c(9, 19))
  # the integral over a grid of standardized effects, by the trapezoidal rule
  b <- coef(f)
  h <- summary(f)@hyperparameters$estimate
  z <- seq(-7, 7, by = 0.1)
  grid <- expand.grid(a = z, b = z)
  u <- h[1L] * grid$a
  v <- h[2L] * (h[3L] * grid$a + sqrt(1 - h[3L]^2) * grid$b)
  weight <- stats::dnorm(grid$a, log = TRUE) + stats::dnorm(grid$b, log = TRUE)
  linear <- b[["mu:(Intercept)"]] + b[["mu:x"]] * d$x
  by_level <- vapply(split(seq_len(nrow(d)), d$g), function(i) {
    each <- lapply(i, function(r) stats::dpois(d$y[r], exp(linear[r] + u + v * d$x[r]), log = TRUE))
    log(sum(exp(Reduce(`+`, each) + weight)) * 0.1^2)
  }, 0)
  expect_equal(as.numeric(logLik(f)), sum(by_level), tolerance = 1e-5)
})

test_that("an effect whose exponential is gamma can stand beside any link", {
  skip_without_library()
  set.seed(12)
  d <- data.frame(g = gl(80, 5), x = stats::rnorm(400))
  d$y <- 1 + d$x + log(stats::rgamma(80, shape = 2, rate = 2))[d$g] + stats::rnorm(400, sd = 0.5)
  gamma <- transformed_distrib(distrib = fixed_distrib(distrib = gamma1_distrib(), values = c(mu = 1)), transformer = log_transform())
  f <- laplace(
    model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + random(1 | g, distrib = gamma))),
    data = d, outer_criterion = ml(integral = adaptive_quadrature(points = 25))
  )
  b <- coef(f)
  phi <- summary(f)@hyperparameters$estimate
  rest <- d$y - b[["mu:(Intercept)"]] - b[["mu:x"]] * d$x
  by_level <- vapply(split(rest, d$g), function(r) {
    # over u, whose exponential is gamma with mean 1 and variance phi
    of_effect <- function(u) {
      vapply(u, function(v) prod(stats::dnorm(r - v, sd = exp(b[["sigma:(Intercept)"]]))), 0) * stats::dgamma(exp(u), shape = 1 / phi, scale = phi) * exp(u)
    }
    log(stats::integrate(of_effect, mean(r) - 3, mean(r) + 3, rel.tol = 1e-10)$value)
  }, 0)
  expect_equal(as.numeric(logLik(f)), sum(by_level), tolerance = 1e-6)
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
  expect_match(refuse(mu ~ 1 + random(1 + x + I(x^2) | g)), "integrates one or two effects for each level, and here each level has 3", fixed = TRUE)
  expect_match(
    refuse(mu ~ 1 + random(1 + x | g, distrib = mvstudent_t1_distrib())),
    "`adaptive_quadrature()` takes effects that are independent, joined by a copula, or with `mvgaussian1_distrib()`", fixed = TRUE
  )
  expect_match(refuse(mu ~ 1 + s(x) + random(1 | g)), "is not available with other penalized terms", fixed = TRUE)
})
