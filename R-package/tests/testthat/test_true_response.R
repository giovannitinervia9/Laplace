# Moments, quantiles, residuals and simulated responses, against the functions of `stats`.
skip_if(is.null(getOption("laplace.library")), "the compiled library is not given")

set.seed(11)
n <- 120L
d <- data.frame(x = runif(n), g = gl(12, 10))
d$k <- rpois(n, exp(1 + d$x + rnorm(12, sd = 0.4)[d$g]))
d$y <- 1 + d$x + rnorm(n)
d$z <- d$y + rnorm(n)
of <- function(y, distrib, ...) eval(substitute(laplace_model(response = y, distrib = distrib, formula = list(...))))
counts <- laplace(model = of(k, poisson_distrib(), mu ~ 1 + x + random(1 | g)), data = d)
plain <- laplace(model = of(y, gaussian1_distrib(), mu ~ 1 + x), data = d)

test_that("moments and quantiles are those of the distrib of each row", {
  mu <- fitted(counts)$mu
  got <- fitted(counts, what = list(moment_values(names = c("standard_deviation", "mean", "variance")), quantile_values(probabilities = c(0.9, 1 / 3))))
  expect_s3_class(got, "data.frame")
  expect_identical(names(got), c("standard_deviation", "mean", "variance", "quantile(0.9)", "quantile(0.333333333333333)"))
  expect_equal(got$mean, mu, tolerance = 1e-12)
  expect_equal(got$standard_deviation, sqrt(mu), tolerance = 1e-12)
  expect_equal(got[["quantile(0.9)"]], qpois(0.9, mu))
  expect_equal(got[["quantile(0.333333333333333)"]], qpois(1 / 3, mu))
  new <- data.frame(x = c(a = 0.2, b = 0.7), row.names = c("a", "b"))
  p <- predict(plain, newdata = new, what = list(parameter_values(), quantile_values(probabilities = 0.95)))
  expect_identical(rownames(p), c("a", "b"))
  expect_equal(p[["quantile(0.95)"]], qnorm(0.95, p$mu, p$sigma), tolerance = 1e-10)
  # the extra zeros are in the mean, and not in `mu`
  zeros <- laplace(model = of(k, inflated_distrib(poisson_distrib(), at = 0), mu ~ 1 + x), data = transform(d, k = ifelse(g %in% 1:3, 0, k)))
  v <- fitted(zeros, what = list(parameter_values(), moment_values()))
  expect_true(all(v$mean < v$mu))
})

test_that("a group taken at random has the moments and the quantiles of the mixture over the groups", {
  set.seed(4)
  p <- predict(counts, newdata = data.frame(x = 0.5), effects = averaged_effects(),
               what = list(moment_values(names = c("mean", "variance")), quantile_values(probabilities = 0.9)))
  b <- coef(counts)
  s <- summary(counts)@hyperparameters$estimate[1L]
  node <- qnorm(stats::ppoints(20000))
  mu <- exp(b[["mu:(Intercept)"]] + 0.5 * b[["mu:x"]] + s * node)
  expect_equal(p$mean, mean(mu), tolerance = 1e-3)
  expect_lt(abs(p$variance - (mean(mu) + var(mu))), 4 * p$variance.simulation_error)
  below <- vapply(0:60, function(q) mean(ppois(q, mu)), 1)
  expect_lte(abs(p[["quantile(0.9)"]] - (which(below >= 0.9)[1L] - 1)), 1)
  set.seed(4)
  again <- predict(counts, newdata = data.frame(x = 0.5), effects = averaged_effects(), what = moment_values(names = "variance"))
  expect_identical(again$variance, p$variance)
})

test_that("residuals", {
  v <- fitted(plain)
  expect_identical(.Random.seed, {
    r <- residuals(plain)
    .Random.seed
  })
  expect_identical(dimnames(r), list(as.character(1:n), "residual"))
  expect_equal(r$residual, (d$y - v$mu) / v$sigma, tolerance = 1e-10)
  expect_equal(residuals(plain, type = response_residuals())$residual, d$y - v$mu, tolerance = 1e-12)
  mu <- fitted(counts)$mu
  expect_equal(residuals(counts, type = pearson_residuals())$residual, (d$k - mu) / sqrt(mu), tolerance = 1e-12)
  below <- pnorm(residuals(counts, type = quantile_residuals(seed = 3))$residual)
  expect_true(all(below > ppois(d$k - 1, mu) & below < ppois(d$k, mu)))
  set.seed(1)
  a <- residuals(counts)
  expect_false(identical(a, residuals(counts)))
  set.seed(1)
  expect_identical(residuals(counts), a)
  both <- laplace(model = laplace_model(response = c(y, z), distrib = mvgaussian1_distrib(), formula = list(mu ~ 1 + x)), data = d)
  expect_identical(names(residuals(both, type = response_residuals())), c("residual(y)", "residual(z)"))
  expect_identical(names(simulate(both, nsim = 2)), c("sim_1(y)", "sim_1(z)", "sim_2(y)", "sim_2(z)"))
  expect_error(residuals(both), "no quantile residuals", class = "laplace_error_not_applicable")
  expect_error(residuals(plain, type = "pearson"), "`type`", class = "laplace_error_invalid_value")
})

test_that("quantities with several values are printed as they are written", {
  expect_output(print(moment_values(names = c("mean", "variance"))), 'moment_values(names = c("mean", "variance"))', fixed = TRUE)
  expect_output(print(quantile_values(probabilities = c(0.1, 0.9))), "quantile_values(probabilities = c(0.1, 0.9))", fixed = TRUE)
})

test_that("simulated responses", {
  s <- simulate(counts, nsim = 400, seed = 5)
  expect_identical(attr(s, "seed"), 5)
  expect_identical(names(s)[1:2], c("sim_1", "sim_2"))
  expect_identical(unclass(simulate(counts, nsim = 2, seed = 5))[1:2], unclass(s)[1:2])
  m <- fitted(counts)$mu
  own <- as.matrix(simulate(counts, nsim = 400, seed = 5, effects = estimated_effects()))
  expect_lt(max(abs(rowMeans(own) - m) / sqrt(m / 400)), 4.5)
  # new effects: the rows of a group move together, and more than with the effects of the fit
  expect_gt(var(colMeans(as.matrix(s)[1:10, ])), 3 * var(colMeans(own[1:10, ])))
  new <- data.frame(x = c(0, 1), g = c("new", "1"))
  expect_identical(dim(simulate(counts, newdata = new)), c(2L, 1L))
  expect_error(simulate(counts, newdata = new, effects = estimated_effects()), "`new` of `g`", class = "laplace_error")
  expect_error(simulate(counts, effects = zero_effects()), "`simulated_effects()`", fixed = TRUE, class = "laplace_error_invalid_value")
  expect_error(predict(counts, effects = simulated_effects()), "`averaged_effects()`", fixed = TRUE, class = "laplace_error_invalid_value")
  expect_error(
    predict(counts, what = moment_values(names = "variance"), effects = averaged_effects(), interval = confidence_interval()),
    "no confidence interval", class = "laplace_error_not_available"
  )
  expect_error(moment_values(names = "skewness"), "standard_deviation", class = "laplace_error_invalid_value")
  expect_error(quantile_values(probabilities = 1), "between 0 and 1", class = "laplace_error_invalid_value")
  set.seed(2)
  a <- simulate(plain)
  set.seed(2)
  expect_identical(simulate(plain), a)
})

test_that("break-points of each subject by restricted likelihood", {
  set.seed(3)
  e <- data.frame(id = gl(15, 12), t = rep(seq(0, 1, length.out = 12), 15))
  psi <- 0.5 + rnorm(15, sd = 0.06)[e$id]
  e$y <- 1 + e$t + 3 * pmax(e$t - psi, 0) + rnorm(15, sd = 0.3)[e$id] + rnorm(180, sd = 0.1)
  m <- of(y, gaussian1_distrib(), mu ~ 1 + random(1 | id) + seg(t, subformulas = list(psi[1] ~ 1 + random(1 | id))))
  likelihood <- laplace(model = m, data = e)
  restricted <- laplace(model = m, data = e, outer_criterion = reml())
  expect_true(convergence(restricted)@state == "converged")
  expect_equal(coef(restricted), coef(likelihood), tolerance = 0.02)
  # the standard deviations are larger, since the coefficients are counted
  expect_true(all(summary(restricted)@hyperparameters$estimate[1:2] > summary(likelihood)@hyperparameters$estimate[1:2]))
  expect_output(print(restricted), "reml()", fixed = TRUE)
  expect_error(anova(likelihood, restricted))
})

test_that("the plots of the residuals and of the simulated responses", {
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  q <- plot(plain, what = residual_plot(), level = 0.9)$data
  expect_equal(q$residual, sort(residuals(plain)$residual))
  expect_equal(mean(stats::rbeta(1e5, 3, n - 2) < pnorm(q$upper[3L])), 0.95, tolerance = 0.01)
  expect_identical(names(plot(plain, what = residual_plot(against = "x"))$data), c("x", "residual"))
  expect_no_error(plot(counts, what = residual_plot(against = "g")))
  expect_error(plot(plain, what = residual_plot(against = "w")), "no variable `w`", class = "laplace_error_unknown_name")
  r <- residuals(plain)$residual
  a <- plot(plain, what = autocorrelation_plot())$data
  expect_equal(a$autocorrelation, stats::acf(r, plot = FALSE, lag.max = nrow(a))$acf[-1L], tolerance = 1e-12)
  a <- plot(plain, what = autocorrelation_plot(partial = TRUE, squared = TRUE))$data
  expect_equal(a$autocorrelation, as.vector(stats::pacf(r^2, plot = FALSE, lag.max = nrow(a))$acf), tolerance = 1e-10)
  set.seed(6)
  s <- plot(counts, what = simulation_plot(nsim = 3))$data
  set.seed(6)
  expect_equal(s$value[seq_len(n)], simulate(counts, nsim = 3)$sim_1)
  v <- plot(plain, what = prediction_plot(over = "x", parameters = quantile_values(probabilities = c(0.1, 0.9))))$data
  expect_identical(levels(v$parameter), c("quantile(0.1)", "quantile(0.9)"))
})

test_that("the autocorrelation follows the series and the time of `gas()`", {
  set.seed(8)
  e <- data.frame(s = gl(2, 60), t = c(1:60, 1:60), y = 0)
  e$y <- rpois(120, exp(1 + as.vector(replicate(2, stats::arima.sim(list(ar = 0.6), 60))) / 3))
  f <- laplace(model = of(y, poisson_distrib(), mu ~ 1 + gas(time = t, by = s)), data = e[sample(120), ])
  set.seed(9)
  r <- residuals(f)$residual
  at <- f@data$columns
  r <- (r - mean(r))[order(at$s, at$t)]
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  set.seed(9)
  a <- plot(f, what = autocorrelation_plot())$data
  expect_equal(a$autocorrelation[1L], sum(r[-c(60, 120)] * r[-c(1, 61)]) / sum(r^2), tolerance = 1e-12)
})

test_that("simulated responses of a model that is not fitted", {
  set.seed(8)
  d <- data.frame(x = rep(0:9, 20), z = stats::rnorm(200), g = gl(20, 10))
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + random(1 | g)))
  b <- c("mu:(Intercept)" = 1, "mu:x" = 0.5, "mu:random(1 | g):sigma" = 0.8, "sigma:(Intercept)" = log(0.5))
  s <- as.matrix(simulate(m, nsim = 4000, seed = 1, data = d, coefficients = b))
  expect_identical(dim(s), c(200L, 4000L))
  expect_lt(max(abs(rowMeans(s) - 1 - 0.5 * d$x)), 4.5 * sqrt(0.89 / 4000))
  expect_equal(c(stats::sd(s[1, ]), stats::cor(s[1, ], s[2, ])), c(sqrt(0.89), 0.64 / 0.89), tolerance = 0.05)
  expect_lt(abs(stats::cor(s[1, ], s[11, ])), 0.08)
  set.seed(3)
  again <- simulate(m, data = d, coefficients = b)
  set.seed(3)
  expect_identical(simulate(m, data = d, coefficients = b), again)

  # the numbers of a fit give the draws of that fit
  d$y <- stats::rpois(200, exp(0.5 + 0.2 * d$z + stats::rnorm(20, sd = 0.5)[d$g]))
  m <- laplace_model(response = y, distrib = poisson_distrib(), formula = list(mu ~ 1 + z + random(1 | g)))
  f <- laplace(model = m, data = d)
  b <- c(coef(f), "mu:random(1 | g):sigma" = hyperparameter_rows(ask_fit(f, "hyperparameters")$hyperparameters, f@names)$estimate)
  expect_identical(simulate(m, nsim = 3, seed = 4, data = d[c("z", "g")], coefficients = b)[1:3], simulate(f, nsim = 3, seed = 4)[1:3])

  # a smooth and a penalized term, with their coefficients
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + s(x) + ridge(z)))
  d$y <- sin(d$x) + d$z + stats::rnorm(200, sd = 0.3)
  f <- laplace(model = m, data = d)
  own <- ask_fit(f, "coefficients")$coefficients
  all_of <- stats::setNames(own$estimate, coefficient_paths(own, f@names))
  expect_true(all(c("mu:s(x):basis[1]", "mu:ridge(z):z") %in% names(all_of)))
  expect_equal(simulate(m, nsim = 2, seed = 4, data = d, coefficients = all_of)[1:2], simulate(f, nsim = 2, seed = 4)[1:2], tolerance = 1e-12)
  m <- laplace_model(response = y, distrib = poisson_distrib(), formula = list(mu ~ 1 + z + random(1 | g)))

  refused <- function(code, ..., data = d, coefficients = b) {
    expect_error(simulate(m, data = data, coefficients = coefficients), ..., fixed = TRUE, class = paste0("laplace_error_", code))
  }
  refused("missing_statement", "`coefficients` has no value for `mu:z`, `mu:random(1 | g):sigma`.", coefficients = b[1])
  refused("unknown_name", "there is no `mu:w`", coefficients = c(b, "mu:w" = 1))
  refused("invalid_value", "must be greater than 0", coefficients = replace(b, 3, -1))
  refused("unknown_name", "`g` is not in `data`", data = d["z"])
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + seg(z)))
  refused("not_applicable", "break", coefficients = c(
    "mu:(Intercept)" = 1, "mu:z" = 1, "mu:seg(z):gamma[1]:(Intercept)" = 1, "mu:seg(z):psi[1]:(Intercept)" = 0, "sigma:(Intercept)" = 0
  ))
})

test_that("the intervals of moments and quantiles", {
  new <- data.frame(x = c(0.2, 0.9))
  b <- coef(plain)
  X <- cbind(1, new$x)
  v <- vcov(plain)
  p <- predict(plain, newdata = new, what = list(moment_values(names = c("mean", "standard_deviation")), quantile_values(probabilities = 0.9)),
               interval = confidence_interval(level = 0.9))
  z <- qnorm(0.95)
  mu <- drop(X %*% b[1:2])
  mu_se <- sqrt(diag(X %*% v[1:2, 1:2] %*% t(X)))
  expect_equal(p$mean.se, mu_se, tolerance = 1e-8)
  expect_equal(p$mean.lower, mu - z * mu_se, tolerance = 1e-8)
  # sigma is the exponential of its equation, and so are the ends of its interval
  sigma <- exp(b[[3L]])
  expect_equal(p$standard_deviation.se, rep(sigma * sqrt(v[3L, 3L]), 2L), tolerance = 1e-8)
  expect_equal(p$standard_deviation.upper, rep(exp(b[[3L]] + z * sqrt(v[3L, 3L])), 2L), tolerance = 1e-7)
  g <- cbind(X, qnorm(0.9) * sigma)
  expect_equal(p[["quantile(0.9).se"]], sqrt(diag(g %*% v %*% t(g))), tolerance = 1e-8)
  # a positive response has a positive interval; the mean of a Poisson law is its parameter
  m <- predict(counts, what = list(parameter_values(), moment_values()), interval = confidence_interval())
  expect_equal(m$mean.lower, m$mu.lower, tolerance = 1e-6)
  # the quantiles of counts move by jumps
  expect_warning(q <- predict(counts, what = quantile_values(probabilities = 0.5), interval = confidence_interval()), "no interval for 120 rows")
  expect_true(all(is.na(q[["quantile(0.5).se"]])) && !anyNA(q[["quantile(0.5)"]]))
})

test_that("summary() names the pair of each number of a correlation, and gives the correlations two by two", {
  e <- stats::setNames(iris, c("a", "b", "c", "d", "sp"))
  m <- laplace_model(response = c(a, b, c, d), distrib = mvgaussian1_distrib(correlation = unstructured_matrix()), formula = list(mu ~ 1))
  f <- laplace(model = m, data = e)
  free <- tanh(coef(f)[paste0("correlation[", 1:6, "]:(Intercept)")])
  r <- cor(e[1:4])
  # each number against the partial correlation from the inverse of the matrix of its columns
  partial <- function(...) -cov2cor(solve(r[c(...), c(...)]))[1, 2]
  expect_equal(unname(free), c(r[1, 2], r[1, 3], partial(2, 3, 1), r[1, 4], partial(2, 4, 1), partial(3, 4, 1, 2)), tolerance = 1e-5)
  lines <- summary(f)@lines
  expect_true(all(c(
    "correlation[2], rhobit link, between a and c", "correlation[6], rhobit link, between c and d given a, b"
  ) %in% lines))
  at <- match("correlations of the responses", lines)
  shown <- utils::read.table(text = sub("^ *(.), (.)", "\\1\\2", lines[at + 2:7]))
  expect_identical(shown$V1, c("ab", "ac", "bc", "ad", "bd", "cd"))
  expect_equal(shown$V2, r[upper.tri(r)], tolerance = 1e-3)
  expect_equal(shown$V3[1L], (1 - r[1, 2]^2) / sqrt(150), tolerance = 1e-3)
  varying <- laplace(model = update(m, formula = list(correlation[1] ~ 1 + sp)), data = e)
  expect_false("correlations of the responses" %in% summary(varying)@lines)
})

test_that("a response of any sign takes the Yeo-Johnson transform, with its exponent estimated or held", {
  skip_without_library()
  set.seed(1)
  d <- data.frame(x = runif(300))
  d$y <- sinh(0.3 + d$x + rnorm(300, sd = 0.5))
  f <- laplace(model = of(yeo_johnson_response(y = y), gaussian1_distrib(), mu ~ 1 + x), data = d)
  p <- coef(f)[["exponent:(Intercept)"]]
  z <- ifelse(d$y >= 0, ((d$y + 1)^p - 1) / p, -((1 - d$y)^(2 - p) - 1) / (2 - p))
  r <- lm(z ~ x, d)
  jacobian <- (p - 1) * sum(sign(d$y) * log1p(abs(d$y)))
  expect_equal(as.numeric(logLik(f)), as.numeric(logLik(r)) + jacobian, tolerance = 1e-10)
  expect_equal(unname(coef(f)[1:2]), unname(coef(r)), tolerance = 1e-6)
  as_it_is <- laplace(model = of(yeo_johnson_response(y = y, exponent = 1), gaussian1_distrib(), mu ~ 1 + x), data = d)
  expect_equal(unname(coef(as_it_is)[1:2]), unname(coef(lm(y ~ x, d))), tolerance = 1e-6)
  expect_error(simulate(f), "`yeo_johnson_response()` is not simulated", fixed = TRUE)
  expect_error(predict(f, interval = prediction_interval()), "`yeo_johnson_response()` has no `prediction_interval()`", fixed = TRUE)
  expect_error(plot(f, what = simulation_plot()), "without censoring or a transform")
})

test_that("the start of `gas()` can change with the explanatory variables of a series", {
  skip_without_library()
  set.seed(1)
  e <- data.frame(id = gl(40, 20), time = rep(1:20, 40), w = rep(rnorm(40), each = 20), trt = factor(rep(rep(c("a", "b"), 20), each = 20)))
  e$n <- rpois(800, exp(1 + 0.8 * e$w * 0.7^(e$time - 1)))
  started <- function(init) {
    laplace(model = laplace_model(response = n, distrib = poisson_distrib(), formula = list(mu ~ 1 + gas(time = time, by = id, init = init))), data = e)
  }
  w <- started(estimated_init(formula = ~ 1 + w))
  expect_gt(as.numeric(logLik(w)), as.numeric(logLik(started(estimated_init()))) + 20)
  # with a coefficient of the score of 0 the state goes back from its start by the same factor at each step
  decay <- function(p) -sum(dpois(e$n, exp(p[1] + p[2] * e$w * p[3]^(e$time - 1)), log = TRUE))
  least <- -stats::optim(c(1, 0.8, 0.7), decay, method = "BFGS")$value
  expect_gt(as.numeric(logLik(w)), least)
  expect_lt(as.numeric(logLik(w)), least + 5)
  a <- started(estimated_init(formula = ~ 0 + trt))
  b <- started(estimated_init(formula = ~ 1 + trt))
  expect_equal(as.numeric(logLik(a)), as.numeric(logLik(b)), tolerance = 1e-8)
  expect_equal(coef(a)[["mu:gas():init:trtb"]], sum(coef(b)[c("mu:gas():init:(Intercept)", "mu:gas():init:trtb")]), tolerance = 1e-4)
  expect_error(started(estimated_init(formula = ~ 1 + time)), "do not tell its coefficients apart.\n  Leave a term out.", fixed = TRUE)
})
