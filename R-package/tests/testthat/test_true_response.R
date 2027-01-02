# Moments, quantiles, residuals and simulated responses, against the functions of `stats`.
skip_if(is.null(getOption("laplace.library")), "the compiled library is not given")
# the ordinal and the multinomial distrib are in a library of laws beside the compiled one: without it they would be compiled here
laws <- file.path(dirname(getOption("laplace.library")), "laplace_laws.dll")
if (file.exists(laws)) load_distribs(file = laws)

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
  # each response by itself, and the distance of the row from its mean
  r <- residuals(both)
  expect_identical(names(r), c("residual(y)", "residual(z)", "joint"))
  e <- stats::residuals(stats::lm(cbind(y, z) ~ x, data = d))
  covariance <- crossprod(e) / n
  expect_equal(as.matrix(r[1:2]), sweep(e, 2L, sqrt(diag(covariance)), "/"), tolerance = 1e-6, ignore_attr = TRUE)
  expect_equal(r$joint, unname(stats::qnorm(stats::pchisq(stats::mahalanobis(e, 0, covariance), 2))), tolerance = 1e-6)
  # four responses, whose correlations have to be in their places
  flowers <- laplace(
    model = laplace_model(
      response = c(Sepal.Length, Sepal.Width, Petal.Length, Petal.Width), distrib = mvgaussian1_distrib(), formula = list(mu ~ 1)
    ), data = datasets::iris
  )
  e <- scale(datasets::iris[1:4], scale = FALSE)
  far <- stats::mahalanobis(e, 0, crossprod(e) / 150)
  expect_equal(residuals(flowers)$joint, unname(stats::qnorm(stats::pchisq(far, 4))), tolerance = 1e-5)
  expect_error(residuals(plain, type = "pearson"), "`type`", class = "laplace_error_invalid_value")
})

test_that("quantile residuals of several Student t responses", {
  set.seed(1)
  d <- data.frame(x = rnorm(200))
  z <- matrix(rnorm(400), 200L) * sqrt(5 / rchisq(200, 5))
  d$y <- d$x + z[, 1L]
  d$z <- z[, 1L] + 2 * z[, 2L]
  student <- tryCatch(
    laplace(model = laplace_model(response = c(y, z), distrib = mvstudent_t1_distrib(), formula = list(mu ~ 1 + x)), data = d, compile = FALSE),
    laplace_error_not_compiled = function(e) skip("the library of laws does not have these")
  )
  v <- fitted(student)
  r <- residuals(student)
  expect_equal(r[["residual(y)"]], stats::qnorm(stats::pt((d$y - v[["mu[y]"]]) / v[["scale[y]"]], v$nu)), tolerance = 1e-6)
  s <- diag(c(v[["scale[y]"]][1L], v[["scale[z]"]][1L]))
  s <- s %*% matrix(c(1, v[["cor[y, z]"]][1L], v[["cor[y, z]"]][1L], 1), 2L) %*% s
  far <- stats::mahalanobis(cbind(d$y - v[["mu[y]"]], d$z - v[["mu[z]"]]), 0, s)
  expect_equal(r$joint, stats::qnorm(stats::pf(far / 2, 2, v$nu)), tolerance = 1e-6)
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
  q <- plot(plain, what = residual_plot(difference = FALSE), level = 0.9)$data
  expect_equal(q$residual, sort(residuals(plain)$residual))
  expect_equal(mean(stats::rbeta(1e5, 3, n - 2) < pnorm(q$upper[3L])), 0.95, tolerance = 0.01)
  # the worm plot is the same plot less the Gaussian quantiles
  w <- plot(plain, what = residual_plot(), level = 0.9)$data
  expect_equal(w[c("residual", "lower", "upper")], q[c("residual", "lower", "upper")] - qnorm(ppoints(n, a = 0.5)))
  expect_identical(names(plot(plain, what = residual_plot(against = "x"))$data), c("x", "residual"))
  expect_no_error(plot(counts, what = residual_plot(against = "g")))
  expect_error(plot(plain, what = residual_plot(against = "w")), "no variable `w`", class = "laplace_error_unknown_name")
  r <- residuals(plain)$residual
  a <- plot(plain, what = autocorrelation_plot())$data
  expect_equal(a$autocorrelation, stats::acf(r, plot = FALSE, lag.max = nrow(a))$acf[-1L], tolerance = 1e-12)
  a <- plot(plain, what = autocorrelation_plot(partial = TRUE, squared = TRUE))$data
  expect_equal(a$autocorrelation, as.vector(stats::pacf(r^2, plot = FALSE, lag.max = nrow(a))$acf), tolerance = 1e-10)
  set.seed(6)
  s <- plot(plain, what = simulation_plot(nsim = 3))$data
  set.seed(6)
  drawn <- simulate(plain, nsim = 3)
  expect_equal(s$density[1:512], density(drawn$sim_1, from = min(s$x), to = max(s$x), n = 512)$y)
  set.seed(6)
  p <- plot(plain, what = simulation_plot(nsim = 3, difference = TRUE))
  expect_lt(max(abs(rowsum(p$data$density, p$data$x))), 1e-12)
  v <- plot(plain, what = prediction_plot(over = "x", parameters = quantile_values(probabilities = c(0.1, 0.9))))$data
  expect_identical(levels(v$parameter), c("quantile(0.1)", "quantile(0.9)"))
})

test_that("the response against its fitted value, with either axis", {
  skip_without_library()
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  p <- plot(plain, what = response_plot())
  expect_equal(p$data$fitted, fitted(plain, what = quantile_values(probabilities = 0.5))[[1L]])
  expect_equal(p$data$observed, plain@data$columns[[1L]])
  expect_identical(p$labels$x, "fitted median")
  p <- plot(counts, what = response_plot())
  expect_equal(p$data$fitted, fitted(counts, what = moment_values())$mean)
  # the scale is the square root, also with the axes exchanged
  drawn <- function(p) ggplot2::layer_data(p, 2L)
  expect_equal(drawn(p)$x, sqrt(p$data$fitted))
  expect_s3_class(plot(counts, what = response_plot(swap_axes = TRUE))$coordinates, "CoordFlip")
  expect_identical(square_root_breaks(c(0, 110)), c(0, 1, 2, 5, 10, 20, 50, 100))
  expect_gte(length(square_root_breaks(c(0.3, 0.8))), 3L)
  d <- transform(MASS::bacteria, one = as.integer(y == "y"))
  f <- laplace(model = of(one, bernoulli_distrib(), mu ~ 1 + trt), data = d)
  expect_equal(plot(f, what = response_plot())$data, plot(f, what = simulation_plot())$data)
  d$level <- factor(d$one, ordered = TRUE)
  f <- laplace(model = of(level, ordinal_distrib(), mu ~ 1 + trt), data = d)
  # two ordered categories are a response of 0 and 1
  two <- plot(f, what = response_plot())$data
  expect_equal(two[c("x", "observed")], plot(laplace(model = of(one, bernoulli_distrib(), mu ~ 1 + trt), data = d), what = simulation_plot())$data, tolerance = 1e-5)
  expect_identical(as.character(unique(two$panel)), "level > 0")
})

test_that("plot() draws the diagnostics, and leaves out what the model does not have", {
  skip_without_library()
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  p <- plot(plain)
  axes <- function(p) vapply(seq_along(p), function(i) p[[i]]$labels$y, "")
  expect_identical(axes(p), c("density", "y", "deviation", "quantile residual"))
  expect_null(p$patches$annotation$caption)
  f <- laplace(model = of(one, bernoulli_distrib(), mu ~ 1 + trt), data = transform(MASS::bacteria, one = as.integer(y == "y")))
  p <- plot(f)
  expect_identical(axes(p), c("proportion of one = 1", "true positive rate"))
  # without the data only the residuals are left
  d <- data.frame(g = gl(20, 5), x = rnorm(100))
  d$y <- d$x + rnorm(20)[d$g] + rnorm(100)
  d$z <- d$y + rnorm(100)
  f <- laplace(model = of(y, gaussian1_distrib(), mu ~ 1 + x), data = d, control = laplace_control(keep_data = FALSE))
  p <- plot(f)
  expect_identical(axes(p), c("deviation", "quantile residual"))
  expect_identical(p$patches$annotation$caption, "not available for this model: simulation_plot(), response_plot()")
  # the median of a mixture is no fitted value
  f <- laplace(model = laplace_model(response = eruptions, distrib = mixture_distrib(gaussian1_distrib(), 2), formula = list(mu ~ 1 + waiting)), data = faithful)
  expect_identical(axes(plot(f)), c("density", "deviation", "quantile residual"))
  # two columns have the plot of their residuals, and so do the counts of several categories
  both <- laplace(
    model = laplace_model(response = c(y, z), distrib = mvgaussian1_distrib(), formula = list(mu[y] ~ 1 + x + random(1 | g), mu[z] ~ 1 + x)),
    data = d
  )
  expect_identical(unique(plot(both)$data$line), c("y", "z", "joint"))
  d[c("a", "b", "c")] <- t(stats::rmultinom(100, 10, c(1, 2, 3)))
  shares <- laplace(model = laplace_model(response = c(a, b, c), distrib = multinomial_distrib(), formula = list(mu ~ 1)), data = d)
  expect_identical(unique(plot(shares)$data$line), c("a", "b", "c", "joint"))
})

test_that("quantile residuals of shares that sum to 1", {
  set.seed(2)
  shape <- c(2, 5, 8)
  y <- matrix(stats::rgamma(900, rep(shape, each = 300)), 300L)
  d <- stats::setNames(data.frame(y / rowSums(y)), c("a", "b", "c"))
  f <- tryCatch(
    laplace(model = laplace_model(response = c(a, b, c), distrib = dirichlet_distrib(), formula = list(mu ~ 1)), data = d, compile = FALSE),
    laplace_error_not_compiled = function(e) skip("the library of laws does not have this one")
  )
  r <- residuals(f, type = quantile_residuals(seed = 1))
  mean <- fitted(f, what = moment_values())[["mean(b)"]]
  phi <- fitted(f)$phi
  expect_equal(r[["residual(b)"]], stats::qnorm(stats::pbeta(d$b, mean * phi, (1 - mean) * phi)), tolerance = 1e-8)
  expect_gt(stats::ks.test(r$joint, "pnorm")$p.value, 0.001)
})

test_that("the ROC curve is that of the thresholds, also with equal probabilities and random effects", {
  skip_without_library()
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  d <- transform(MASS::bacteria, one = as.integer(y == "y"))
  by_threshold <- function(p, y) {
    at <- sort(unique(signif(p, 10)), decreasing = TRUE)
    rate <- function(value) c(0, vapply(at, function(a) mean(signif(p, 10)[y == value] >= a), 1))
    data.frame(x = rate(0), y = rate(1))
  }
  # three probabilities, one for each treatment
  f <- laplace(model = of(one, bernoulli_distrib(), mu ~ 1 + trt), data = d)
  p <- plot(f, what = roc_plot(nsim = 3))
  expect_equal(ggplot2::layer_data(p, 3L)[c("x", "y")], by_threshold(fitted(f)$mu, d$one))
  expect_identical(nrow(p$data), 12L)
  f <- laplace(model = of(one, bernoulli_distrib(), mu ~ 1 + trt + week + random(1 | ID)), data = d)
  p <- plot(f, what = roc_plot(nsim = 3))
  expect_equal(ggplot2::layer_data(p, 3L)[c("x", "y")], by_threshold(predict(f, effects = zero_effects())$mu, d$one))
  expect_error(plot(plain, what = roc_plot()), "0 and 1", class = "laplace_error_not_available")
})

test_that("the residuals against the fitted value, with their quantiles in groups", {
  skip_without_library()
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  p <- plot(plain, what = residual_fitted_plot())
  expect_equal(p$data$fitted, fitted(plain, what = quantile_values(probabilities = 0.5))[[1L]])
  expect_equal(p$data$residual, residuals(plain)$residual)
  line <- ggplot2::layer_data(p, 3L)
  k <- min(10, n %/% 10)
  expect_identical(nrow(line), as.integer(3 * k))
  first <- order(p$data$fitted)[seq_len(floor(n / k))]
  expect_equal(line$y[line$x == min(line$x)], unname(quantile(p$data$residual[first], c(0.05, 0.5, 0.95))))
  # how often a quantile of the residuals of one group is in its band
  size <- n / k
  band <- ggplot2::layer_data(p, 1L)
  set.seed(4)
  drawn <- replicate(4000, quantile(rnorm(round(size)), c(0.05, 0.5, 0.95)))
  expect_equal(unname(rowMeans(drawn > band$ymin & drawn < band$ymax)), rep(0.95, 3), tolerance = 0.02)
  # equal fitted values stay in one group, with the band of its size
  set.seed(5)
  d <- data.frame(g = factor(rep(1:3, c(20, 80, 200))), y = rnorm(300))
  # one group has no line to draw
  one <- plot(laplace(model = of(y, gaussian1_distrib(), mu ~ 1), data = d), what = residual_fitted_plot())
  expect_length(one$layers, 1L)
  ties <- plot(laplace(model = of(y, gaussian1_distrib(), mu ~ 1 + g), data = d), what = residual_fitted_plot())
  line <- ggplot2::layer_data(ties, 3L)
  own <- order(tapply(ties$data$fitted, d$g, mean))
  expect_equal(line$y, unname(as.vector(t(simplify2array(tapply(ties$data$residual, d$g, quantile, c(0.05, 0.5, 0.95)))[, own]))))
  band <- ggplot2::layer_data(ties, 1L)
  wide <- tapply(band$ymax - band$ymin, band$x, max)
  expect_identical(order(unname(wide), decreasing = TRUE), order(c(20, 80, 200)[own]))
  few <- laplace(model = of(y, gaussian1_distrib(), mu ~ 1 + x), data = data.frame(x = 1:30, y = sin(1:30)))
  expect_length(plot(few, what = residual_fitted_plot())$layers, 1L)
  expect_identical(plot(counts, what = residual_fitted_plot())$labels$x, "fitted mean")
})

test_that("the simulated numbers of observations and proportions of 1 are those of simulate()", {
  skip_without_library()
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  f <- laplace(model = of(count, poisson_distrib(), mu ~ 1 + spray), data = InsectSprays)
  p <- plot(f, what = simulation_plot(nsim = 250))
  y <- InsectSprays$count
  expect_equal(p$data$observed, tabulate(y + 1, nrow(p$data)))
  # the darkest shade of each column is near the mean of the simulated numbers, here the one of the Poisson probabilities
  shade <- ggplot2::layer_data(p, 1L)
  mode <- vapply(split(shade, shade$xmin), function(k) k$ymax[which.max(k$alpha)], 1)
  expected <- vapply(p$data$x, function(k) sum(dpois(k, fitted(f)$mu)), 1)
  expect_lt(max(abs(mode - expected)), 1.6)
  apart <- plot(f, what = simulation_plot(nsim = 250, difference = TRUE))
  expect_equal(apart$data$observed, p$data$observed - expected, tolerance = 0.2)
  expect_identical(apart$labels$y, "number - simulated mean")
  # more than 30 values are joined, and no observation is lost
  f <- laplace(model = of(Days, negbin2_distrib(), mu ~ 1 + Age), data = MASS::quine)
  p <- plot(f, what = simulation_plot(nsim = 50))
  expect_lte(nrow(p$data), 30L)
  expect_equal(sum(p$data$observed), 146)
  for (ends in list(c(0, 30), c(0, 81), c(0, 2931), c(500, 640), c(7, 1e5))) {
    starts <- laplace:::widening_groups(ends)
    expect_equal(range(starts), ends + c(0, 1))
    expect_false(is.unsorted(diff(starts)))
    expect_lte(length(starts), 31L)
  }
  # the smallest values keep a point each, at their label on the axis
  expect_equal(p$data$observed[1:3], tabulate(MASS::quine$Days + 1L)[1:3])
  axis <- ggplot2::ggplot_build(p)$layout$panel_params[[1L]]$x
  expect_equal(as.numeric(axis$get_labels()[1L]), 0)
  expect_equal(p$data$x[1L], axis$breaks[1L])

  # proportions of 1: the groups are the values of the probability when they are few
  d <- transform(MASS::bacteria, one = as.integer(y == "y"))
  f <- laplace(model = of(one, bernoulli_distrib(), mu ~ 1 + trt), data = d)
  p <- plot(f, what = simulation_plot(nsim = 30))
  expect_equal(sort(p$data$observed), sort(as.vector(tapply(d$one, d$trt, mean))))
  expect_equal(p$data$x, p$data$observed, tolerance = 1e-5)
  # with random effects the probability on the axis is the average over new effects
  f <- laplace(model = of(one, bernoulli_distrib(), mu ~ 1 + trt + random(1 | ID)), data = d)
  set.seed(4)
  p <- plot(f, what = simulation_plot(nsim = 150))
  set.seed(4)
  drawn <- cbind(simulate(f, nsim = 100), simulate(f, nsim = 50))
  expect_equal(sort(p$data$x), sort(as.vector(tapply(rowMeans(drawn), d$trt, mean))), tolerance = 1e-12)
  # one probability for all the rows, and few rows
  f <- laplace(model = of(one, bernoulli_distrib(), mu ~ 1), data = d)
  expect_equal(nrow(plot(f, what = simulation_plot(nsim = 1))$data), 1L)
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
  p <- plot(f, what = autocorrelation_plot())
  a <- p$data
  expect_equal(a$autocorrelation[1L], sum(r[-c(60, 120)] * r[-c(1, 61)]) / sum(r^2), tolerance = 1e-12)
  # one band for all the lags together
  expect_equal(ggplot2::layer_data(p, 1L)$ymax, stats::qnorm((1 + 0.95^(1 / nrow(a))) / 2) / sqrt(120))
  # the figure of a model for a series has it, the figure of another model does not
  names_of <- function(p) vapply(seq_along(p), function(i) p[[i]]$labels$y, "")
  expect_true("autocorrelation" %in% names_of(plot(f)))
  expect_false("autocorrelation" %in% names_of(plot(plain)))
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

# The `n` lines of a table of summary().
matrix_shown <- function(f, title, n) {
  lines <- summary(f)@lines
  numbers <- strsplit(sub("^ *", "", lines[match(ruled(title), lines) + 1L + seq_len(n)]), " {2,}")
  out <- as.data.frame(t(vapply(numbers, function(x) as.numeric(x[-1L]), numeric(4L))))
  dimnames(out) <- list(vapply(numbers, `[`, "", 1L), c("estimate", "se", "lower", "upper"))
  # print() has the same names and estimates
  lines <- format_fit(f)
  printed <- strsplit(sub("^ *", "", lines[match(ruled(title), lines) + seq_len(n)]), " {2,}")
  expect_identical(vapply(printed, `[`, "", 1L), rownames(out))
  expect_equal(as.numeric(vapply(printed, `[`, "", 2L)), out$estimate)
  out
}

test_that("summary() names the pair of each number of a correlation, and gives the correlations two by two", {
  e <- stats::setNames(iris, c("a", "b", "c", "d", "sp"))
  m <- laplace_model(response = c(a, b, c, d), distrib = mvgaussian1_distrib(correlation = unstructured_matrix()), formula = list(mu ~ 1))
  f <- laplace(model = m, data = e)
  free <- tanh(coef(f)[paste0("cor[", c("a, b", "a, c", "b, c", "a, d", "b, d", "c, d"), "]:(Intercept)")])
  r <- cor(e[1:4])
  # each number against the partial correlation from the inverse of the matrix of its columns
  partial <- function(...) -cov2cor(solve(r[c(...), c(...)]))[1, 2]
  expect_equal(unname(free), c(r[1, 2], r[1, 3], partial(2, 3, 1), r[1, 4], partial(2, 4, 1), partial(3, 4, 1, 2)), tolerance = 1e-5)
  lines <- summary(f)@lines
  # with constant correlations there is one table, with the correlations themselves
  lines <- summary(f)@lines
  expect_false(any(grepl("^--- cor\\[", lines)))
  shown <- matrix_shown(f, "cor", 6L)
  expect_identical(rownames(shown), paste0("cor[", c("a, b", "a, c", "b, c", "a, d", "b, d", "c, d"), "]"))
  expect_equal(shown$estimate, r[upper.tri(r)], tolerance = 1e-3)
  expect_equal(shown$se[1L], (1 - r[1, 2]^2) / sqrt(150), tolerance = 1e-3)
  # a formula on one of them brings back the equation of each
  varying <- laplace(model = update(m, formula = list(cor[a, b] ~ 1 + sp)), data = e)
  lines <- summary(varying)@lines
  expect_false(ruled("cor") %in% lines)
  expect_true(all(c(ruled("cor[a, c], rhobit link"), ruled("cor[c, d | a, b], rhobit link")) %in% lines))
})

test_that("summary() has the numbers of the matrix for each structure", {
  e <- stats::setNames(iris[1:3], c("a", "b", "c"))
  n <- nrow(e)
  s <- cov(e) * (n - 1) / n
  fit <- function(distrib) {
    f <- tryCatch(
      laplace(model = laplace_model(response = c(a, b, c), distrib = distrib, formula = list(mu ~ 1)), data = e, compile = FALSE),
      laplace_error_not_compiled = function(e) NULL
    )
    if (is.null(f)) skip("the library of laws does not have this one")
    f
  }
  f <- fit(mvgaussian1_distrib(covariance = unstructured_matrix()))
  shown <- matrix_shown(f, "sd", 3L)
  expect_equal(shown$estimate, unname(sqrt(diag(s))), tolerance = 1e-3)
  expect_equal(shown$se, unname(sqrt(diag(s) / (2 * n))), tolerance = 1e-3)
  expect_equal(log(shown$upper / shown$estimate), rep(stats::qnorm(0.975) / sqrt(2 * n), 3L), tolerance = 5e-3)
  expect_equal(matrix_shown(f, "cor", 3L)$estimate, cov2cor(s)[upper.tri(s)], tolerance = 1e-3)
  # with a formula: the names of the entries, and the entries themselves with their errors, here those of each species
  by_species <- e
  by_species$sp <- iris$Species
  g <- laplace(model = update(f@model, formula = list(mu ~ 1 + sp, covariance ~ 1 + sp)), data = by_species)
  entries <- paste0("covariance[", c("a", "a, b", "b", "a, c", "b, c", "c"), "]")
  expect_true(all(c(ruled("covariance[a, b], Cholesky scale"), ruled("covariance[b, c | a], Cholesky scale"), ruled("covariance[c | a, b], Cholesky scale")) %in% summary(g)@lines))
  expect_true(all(paste0(entries, ":spvirginica") %in% names(coef(g))))
  own <- cov(e[1:50, ]) * 49 / 50
  upper <- upper.tri(own, diag = TRUE)
  p <- predict(g, what = parameter_values(names = "covariance"), interval = confidence_interval())[1L, ]
  expect_equal(unname(unlist(p[entries])), own[upper], tolerance = 1e-3)
  expect_equal(unname(unlist(p[paste0(entries, ".se")])), sqrt((outer(diag(own), diag(own)) + own^2)[upper] / 50), tolerance = 1e-3)
  expect_equal(p[["covariance[a].upper"]] * p[["covariance[a].lower"]], p[["covariance[a]"]]^2)
  expect_equal(fitted(g, what = parameter_values(names = "covariance[a]", link_scale = TRUE))[[1L]][1L], log(own[1, 1]) / 2, tolerance = 1e-3)
  # of a precision matrix, what it says of each response given the others: here by the regressions on them
  g <- fit(mvgaussian2_distrib(precision = unstructured_matrix()))
  shown <- matrix_shown(g, "sd given the others", 3L)
  left <- vapply(names(e), function(y) sqrt(mean(residuals(lm(reformulate(setdiff(names(e), y), y), e))^2)), 0)
  expect_identical(rownames(shown), paste0("sd[", names(e), " | others]"))
  expect_equal(shown$estimate, unname(left), tolerance = 1e-3)
  expect_equal(shown$se, unname(left) / sqrt(2 * n), tolerance = 2e-3)
  expect_equal(shown$lower * shown$upper, shown$estimate^2, tolerance = 2e-3)
  shown <- matrix_shown(g, "cor given the others", 3L)
  partial <- -cov2cor(solve(s))[upper.tri(s)]
  expect_identical(rownames(shown), paste0("cor[", c("a, b", "a, c", "b, c"), " | others]"))
  expect_equal(shown$estimate, partial, tolerance = 1e-3)
  expect_equal(shown$se, (1 - partial^2) / sqrt(n), tolerance = 2e-3)
  expect_equal(atanh(shown$upper) - atanh(shown$lower), rep(2 * stats::qnorm(0.975) / sqrt(n), 3L), tolerance = 2e-3)
  # predict() has the entries of the matrix
  q <- predict(g, what = parameter_values(names = "precision"), interval = confidence_interval())[1L, ]
  p <- solve(s)
  expect_equal(q[["precision[a, b]"]], p[1, 2], tolerance = 1e-3)
  expect_equal(q[["precision[a, b].se"]], sqrt((p[1, 1] * p[2, 2] + p[1, 2]^2) / n), tolerance = 1e-3)
  g <- fit(mvgaussian2_distrib(precision = diagonal_matrix()))
  shown <- matrix_shown(g, "sd", 3L)
  expect_equal(shown$estimate, unname(sqrt(diag(s))), tolerance = 1e-3)
  expect_equal(shown$se, unname(sqrt(diag(s) / (2 * n))), tolerance = 1e-3)
  expect_equal(fitted(g)[["precision[a]"]][1L], 1 / s[1, 1], tolerance = 1e-3)
  # the standard deviations have the same table, unless one of them has a formula
  f <- fit(mvgaussian1_distrib(covariance = diagonal_matrix()))
  expect_equal(matrix_shown(f, "sd", 3L)$estimate, unname(sqrt(diag(s))), tolerance = 1e-3)
  lines <- summary(laplace(model = update(f@model, formula = list(sd[a] ~ 1 + b)), data = e))@lines
  expect_false(ruled("sd") %in% lines)
  expect_true(all(c(ruled("sd[a], log link"), ruled("sd[b], log link")) %in% lines))
  expect_identical(rownames(matrix_shown(fit(mvgaussian1_distrib(correlation = compound_symmetry_matrix())), "cor", 1L)), "cor")
  m <- laplace_model(
    response = c(a, b, c), distrib = mvgaussian1_distrib(correlation = compound_symmetry_matrix()), formula = list(mu ~ 1, cor ~ 1 + sp)
  )
  expect_true(ruled("cor, logit link on (-0.5, 1)") %in% summary(laplace(model = m, data = cbind(e, sp = iris$Species)))@lines)
  expect_identical(rownames(matrix_shown(fit(mvgaussian1_distrib(correlation = ar1_matrix())), "cor", 1L)), "cor")
  expect_identical(rownames(matrix_shown(fit(mvgaussian1_distrib(correlation = toeplitz_matrix())), "cor", 2L)), c("cor[lag 1]", "cor[lag 2]"))
  f <- fit(mvgaussian1_distrib(correlation = graph_matrix(edges = list(c("c", "b"), c("a", "b")))))
  expect_identical(rownames(matrix_shown(f, "cor", 2L)), c("cor[a, b]", "cor[b, c]"))
  # every function has the names of the pairs and of the distances, and gives the correlations themselves
  e$sp <- iris$Species
  same <- function(structure, formula, names, pairs) {
    f <- laplace(model = laplace_model(response = c(a, b, c), distrib = mvgaussian1_distrib(correlation = structure), formula = formula), data = e)
    rows <- paste0(names, ":(Intercept)")
    expect_true(all(rows %in% names(coef(f))) && all(rows %in% rownames(vcov(f))))
    expect_identical(confint(f, parm = rows)$parameter, rows)
    p <- predict(f, what = parameter_values(names = "cor"), interval = confidence_interval())
    q <- predict(f, what = correlation_values(), interval = confidence_interval())
    expect_identical(names(p)[c(1L, 5L)], names)
    expect_equal(unname(as.list(p)), unname(as.list(q[paste0(rep(pairs, each = 4L), c("", ".se", ".lower", ".upper"))])))
    summary(f)@lines
  }
  lines <- same(
    graph_matrix(edges = list(c("c", "b"), c("a", "b"))), list(mu ~ 1, cor[b, c] ~ 1 + sp), c("cor[a, b]", "cor[b, c]"), c("cor[a, b]", "cor[b, c]")
  )
  expect_true(all(c(ruled("cor[a, b], Cholesky scale"), ruled("cor[b, c | a], Cholesky scale")) %in% lines))
  for (formula in list(cor[lag2] ~ 1 + sp, cor[2] ~ 1 + sp)) {
    lines <- same(toeplitz_matrix(), list(mu ~ 1, formula), c("cor[lag 1]", "cor[lag 2]"), c("cor[a, b]", "cor[a, c]"))
    expect_true(ruled("cor[lag 2 | lag 1], rhobit link") %in% lines)
  }
})

test_that("a free covariance matrix of random effects has its entries in every table", {
  fit <- function(distrib, start = NULL) {
    m <- laplace_model(
      response = distance, distrib = gaussian1_distrib(),
      formula = list(mu ~ 1 + age + random(1 + age | Subject, distrib = distrib))
    )
    laplace(model = m, data = as.data.frame(nlme::Orthodont), start = start)
  }
  f <- fit(mvgaussian1_distrib(covariance = unstructured_matrix()))
  by_sd <- fitted_hyperparameters(fit(mvgaussian1_distrib(correlation = unstructured_matrix())))$estimate
  names <- paste0("mu:random(1 + age | Subject):covariance[", c("(Intercept)", "(Intercept), age", "age"), "]")
  sigma <- c(by_sd[1L]^2, prod(by_sd), by_sd[2L]^2)
  t <- confint(f, parm = names)
  expect_equal(t$estimate, sigma, tolerance = 1e-3)
  expect_equal(t$lower[c(1L, 3L)] * t$upper[c(1L, 3L)], t$estimate[c(1L, 3L)]^2)
  expect_equal(mean(c(t$lower[2L], t$upper[2L])), t$estimate[2L])
  expect_identical(fitted_hyperparameters(f)$name, names)
  # summary() writes the standard deviations and the correlation, with the numbers of the fit by `correlation`
  shown <- function(f) {
    lines <- sub("^ +", "", grep("^ +(sd|cor)\\[", summary(f)@lines, value = TRUE))
    t(vapply(strsplit(sub("^.*\\] +", "", lines), " +"), as.numeric, numeric(4L)))
  }
  expect_equal(shown(f), shown(fit(mvgaussian1_distrib(correlation = unstructured_matrix()))), tolerance = 2e-3)
  expect_identical(nrow(shown(f)), 3L)
  expect_true(any(grepl("sd[(Intercept)]", utils::capture.output(print(f)), fixed = TRUE)))
  edf <- effective_degrees(f)
  expect_true(all(paste0("mu:random(1 + age | Subject):", c("(Intercept)", "age")) %in% names(edf)))
  expect_identical(summary(f)@hyperparameters$name, names)
  start <- stats::setNames(as.list(sigma), names)
  expect_equal(as.numeric(logLik(fit(mvgaussian1_distrib(covariance = unstructured_matrix()), start))), as.numeric(logLik(f)), tolerance = 1e-6)
  start[[2L]] <- 100
  expect_error(fit(mvgaussian1_distrib(covariance = unstructured_matrix()), start), "no covariance matrix")
})

test_that("the numbers of factor_matrix() name the response, and the factor when there are several", {
  fit <- function(...) {
    m <- laplace_model(
      response = c(complaints, learning, raises), distrib = mvgaussian1_distrib(covariance = factor_matrix(factors = 1)), formula = list(mu ~ 1, ...)
    )
    laplace(model = m, data = attitude)
  }
  f <- fit()
  loading <- matrix_shown(f, "loading", 3L)
  residual <- matrix_shown(f, "residual_sd", 3L)
  names <- c("complaints", "learning", "raises")
  expect_identical(c(rownames(loading), rownames(residual)), c(paste0("loading[", names, "]"), paste0("residual_sd[", names, "]")))
  s <- cov(attitude[names]) * 29 / 30
  expect_equal(unname(tcrossprod(loading$estimate) + diag(residual$estimate^2)), unname(s), tolerance = 1e-3)
  g <- fit(loading[learning] ~ 1 + advance, residual_sd ~ 1)
  expect_true("loading[learning]:advance" %in% names(coef(g)))
  expect_true(ruled("loading[learning], identity link") %in% summary(g)@lines)
  expect_identical(nrow(matrix_shown(g, "residual_sd", 3L)), 3L)
  expect_false(any(grepl("fixed", c(summary(f)@lines, summary(g)@lines))))
  # with two factors the first response has a loading of 0 on the second
  m <- laplace_model(
    response = c(mpg, qsec, disp, hp, drat, wt), distrib = mvgaussian1_distrib(covariance = factor_matrix(factors = 2)),
    formula = list(mu ~ 1)
  )
  f <- laplace(model = m, data = mtcars)
  lines <- format_fit(f)
  expect_match(lines[match(ruled("loading"), lines) + 2L], "^  loading\\[mpg, factor 2\\] +0 \\(fixed\\)$")
  lines <- summary(f)@lines
  at <- match(ruled("loading"), lines)
  expect_match(lines[at + 3L], "^  loading\\[mpg, factor 2\\] +0 \\(fixed\\)$")
  expect_identical(regexpr("0 (fixed)", lines[at + 3L], fixed = TRUE)[1L], regexpr("estimate", lines[at + 1L])[1L] + 7L)
  lines <- summary(laplace(model = update(m, formula = list(loading[qsec, factor1] ~ 1 + am)), data = mtcars))@lines
  expect_identical(lines[match(ruled("loading[mpg, factor 2]"), lines) + 1L], "  0 (fixed)")
  expect_identical(zero_loadings(update(m, distrib = mvgaussian1_distrib(covariance = factor_matrix(factors = 3)))), list(
    "loading[mpg, factor 1]" = c("loading[mpg, factor 2]", "loading[mpg, factor 3]"), "loading[qsec, factor 2]" = "loading[qsec, factor 3]"
  ))
})

test_that("the sizes of the effects of a block are below their terms, and the block has the correlations", {
  set.seed(4)
  g <- gl(80, 12)
  u <- matrix(stats::rnorm(240), 80) %*% chol(matrix(c(1, 0.5, 0.3, 0.5, 1, 0.4, 0.3, 0.4, 1), 3))
  d <- data.frame(g, x = stats::rnorm(960))
  d$y <- u[g, 1] + u[g, 2] * d$x + exp(0.3 * u[g, 3]) * stats::rnorm(960)
  fit <- function(distrib) {
    laplace(
      model = laplace_model(
        response = y, distrib = gaussian1_distrib(),
        formula = list(mu ~ 1 + x + random(1 | g, block = "u") + random(0 + x | g, block = "u"), sigma ~ 1 + random(1 | g, block = "u")),
        blocks = joint_random(block = "u", distrib = distrib)
      ),
      data = d
    )
  }
  for (distrib in list(mvgaussian1_distrib(), mvgaussian1_distrib(covariance = unstructured_matrix()))) {
    f <- fit(distrib)
    lines <- summary(f)@lines
    terms <- grep("in block `u`", lines)
    expect_length(terms, 3L)
    expect_match(lines[terms + 1L], "^    sd +[0-9]")
    block <- lines[-seq_len(grep("^--- random effects of", lines))]
    expect_false(any(grepl("sd", block)))
    expect_length(grep("^  cor\\[", block), 3L)
    expect_length(grep("in block `u`, sd [0-9.]+, 80 levels", utils::capture.output(print(f))), 3L)
  }
  model <- utils::capture.output(print(fit(mvgaussian1_distrib())@model))
  expect_length(grep("^    sd ~ 1, log link$", model), 3L)
  # one size for all the effects belongs to the block
  lines <- summary(fit(mvgaussian1_distrib(covariance = scaled_identity_matrix())))@lines
  expect_length(grep("^  sd +[0-9]", lines[-seq_len(grep("^--- random effects of", lines))]), 1L)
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
  v <- fitted(f)
  back <- function(z) ifelse(z >= 0, (z * p + 1)^(1 / p) - 1, 1 - (1 - (2 - p) * z)^(1 / (2 - p)))
  q <- fitted(f, what = quantile_values(probabilities = 0.9))[[1L]]
  expect_equal(q, back(stats::qnorm(0.9, v$mu, v$sigma)), tolerance = 1e-8)
  drawn <- simulate(f, nsim = 200, seed = 1)
  expect_lt(abs(mean(as.matrix(drawn) < q) - 0.9), 0.01)
  expect_error(predict(f, interval = prediction_interval()), "`yeo_johnson_response()` has no `prediction_interval()`", fixed = TRUE)
  expect_s3_class(plot(f, what = simulation_plot()), "ggplot")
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

test_that("the coefficients of `gas()` have equations: a factor of the series gives the fits of its levels", {
  skip_without_library()
  set.seed(5)
  d <- expand.grid(time = 1:30, id = factor(1:40))
  d$w <- stats::runif(1200)
  d$kind <- factor(ifelse(as.integer(d$id) <= 20, "a", "b"))
  d$n <- stats::rpois(1200, exp(1 + unlist(tapply(stats::rnorm(1200, sd = 0.5), d$id, stats::filter, c(0.5, 0.3), "recursive"))))
  fit <- function(equation, data = d) {
    laplace(model = laplace_model(response = n, distrib = poisson_distrib(), formula = list(equation)), data = data)
  }
  # with two lags, four equations, the most that a model with gas() can have
  for (lags in 1:2) {
    apart <- vapply(split(d, d$kind), function(k) {
      as.numeric(logLik(fit(eval(bquote(mu ~ 1 + gas(time = time, by = id, q = .(lags)))), droplevels(k))))
    }, 0)
    f <- fit(eval(bquote(
      mu ~ 1 + kind + gas(time = time, by = id, q = .(lags), subformulas = list(kappa ~ 1 + kind, xi ~ 1 + kind))
    )))
    expect_equal(as.numeric(logLik(f)), sum(apart), tolerance = 1e-6)
  }
  # an equation without a constant, and one with random effects
  none <- fit(mu ~ 1 + gas(time = time, by = id, subformulas = list(kappa ~ 0 + w)))
  expect_identical(names(coef(none))[2L], "mu:gas():kappa[1]:w")
  expect_identical(convergence(none)@state, "converged")
  random <- fit(mu ~ 1 + gas(time = time, by = id, subformulas = list(kappa ~ 1 + random(1 | id))))
  expect_identical(unique(random_effects(random)$parameter), "mu:gas():kappa[1]")
  # a constant coefficient of a level that depends on the equation of another one says its scale
  one <- fit(mu ~ 1 + gas(time = time, by = id, q = 2, subformulas = list(xi[1] ~ 1 + kind)))
  for (lines in list(summary(one)@lines, utils::capture.output(print(one)))) {
    at <- match("    xi[2], partial autocorrelation scale", lines)
    expect_match(lines[at + 1L], "^      \\(Intercept\\) ")
  }
})

test_that("the start of `gas()` has random effects, with the likelihood computed by hand", {
  skip_without_library()
  set.seed(1)
  n <- 15
  e <- data.frame(id = gl(40, n), time = rep(seq_len(n), 40), w = rep(rnorm(40), each = n))
  e$n <- rpois(600, exp(1 + (0.8 * e$w + rnorm(40, sd = 0.7)[e$id]) * 0.8^(e$time - 1)))
  f <- laplace(
    model = laplace_model(
      response = n, distrib = poisson_distrib(),
      formula = list(mu ~ 1 + gas(time = time, by = id, init = estimated_init(formula = ~ 1 + w + random(1 | id)))),
      fixed = c("mu:gas():kappa[1]:(Intercept)" = 0)
    ),
    data = e
  )
  b <- coef(f)
  sigma <- ask_fit(f, "hyperparameters")$hyperparameters$estimate
  xi <- tanh(b[["mu:gas():xi[1]:(Intercept)"]])
  # without the score the level is a line in the effect of the series, and each series is an integral in one dimension
  one_series <- function(d) {
    eta <- function(u) {
      level <- b[["mu:gas():init:(Intercept)"]] + b[["mu:gas():init:w"]] * d$w[1L] + u
      Reduce(function(h, i) b[["mu:(Intercept)"]] + xi * h, seq_len(n - 1L), level, accumulate = TRUE)
    }
    joint <- function(u) sum(dpois(d$n, exp(eta(u)), log = TRUE)) + dnorm(u, sd = sigma, log = TRUE)
    mode <- stats::optimize(joint, c(-5, 5), maximum = TRUE, tol = 1e-10)$maximum
    joint(mode) + 0.5 * log(2 * pi) - 0.5 * log(sum(exp(eta(mode)) * xi^(2 * (seq_len(n) - 1))) + 1 / sigma^2)
  }
  expect_equal(as.numeric(logLik(f)), sum(vapply(split(e, e$id), one_series, 1)), tolerance = 1e-8)
  expect_identical(unique(random_effects(f)$parameter), "mu:gas():init")
  tests <- anova(f)
  expect_identical(rownames(tests), c("mu:gas():init:w", "mu:gas():init:random(1 | id)"))
  expect_equal(tests$statistic[1L], (b[["mu:gas():init:w"]] / sqrt(vcov(f)["mu:gas():init:w", "mu:gas():init:w"]))^2)
})

test_that("the degrees of freedom of each column are those of the library, for effects that are not normal and for many effects", {
  skip_without_library()
  set.seed(5)
  d <- data.frame(g = gl(40, 6), x = rep(0:5, 40))
  d$y <- 1 + d$x + stats::rt(40, 4)[d$g] + 0.3 * stats::rnorm(40)[d$g] * d$x + stats::rnorm(240, sd = 0.5)
  of <- function(formula, ..., data = d) laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = formula, ...), data = data)
  check <- function(f) {
    edf <- effective_degrees(f)
    t <- ask_fit(f, "degrees_of_freedom")$degrees_of_freedom
    own <- edf[unlist(lapply(f@names$effects, function(e) e$paths))]
    expect_false(anyNA(own))
    expect_equal(sum(own), sum(t$degrees_of_freedom[grepl("random|^u$", t$term)]), tolerance = 1e-8)
  }
  check(of(
    list(mu ~ 1 + x + random(1 + x | g, block = "u")),
    blocks = joint_random(block = "u", distrib = mvstudent_t1_distrib(correlation = unstructured_matrix()))
  ))
  many <- data.frame(g = gl(3200, 2))
  many$y <- stats::rnorm(3200)[many$g] + stats::rnorm(6400)
  check(of(list(mu ~ 1 + random(1 | g)), data = many))
})

test_that("the edf of each effect are below the term when its line is longer than the console", {
  set.seed(5)
  d <- data.frame(g = gl(40, 20), period = gl(5, 4, 800, labels = paste0("quarter", 1:5)))
  d$y <- stats::rnorm(200)[interaction(d$g, d$period)] + stats::rnorm(800)
  f <- laplace(
    model = laplace_model(
      response = y, distrib = gaussian1_distrib(),
      formula = list(mu ~ 1 + random(0 + period | g, distrib = mvgaussian1_distrib(covariance = diagonal_matrix())))
    ),
    data = d
  )
  lines_at <- function(width) {
    old <- options(width = width)
    on.exit(options(old))
    summary(f)@lines
  }
  short <- lines_at(80L)
  at <- grep("random(0 + period | g)", short, fixed = TRUE)
  expect_match(short[at], "edf [0-9.]+, 40 levels$")
  expect_match(short[at + 1L], "^    \\(periodquarter1 [0-9.]+, ")
  expect_match(short[at + 2L], "^     period.* [0-9.]+\\)$")
  expect_true(all(nchar(short[at + 1:2]) <= 80L))
  expect_match(short[at + 3L], "^    sd\\[periodquarter1\\]")
  long <- lines_at(200L)
  expect_match(long[at], "edf [0-9.]+ \\(periodquarter1 .*\\), 40 levels$")
  # the numbers are the same, only the lines change
  words <- function(x) sort(strsplit(gsub("[(),]", " ", paste(x, collapse = " ")), " +")[[1L]])
  expect_identical(words(short[at + 0:2]), words(long[at]))
})

test_that("a fit without a covariance has NA for it, and its reason names the coefficients of the model", {
  set.seed(3)
  d <- data.frame(x = stats::rnorm(200), g = gl(2, 100, labels = c("a", "b")))
  d$y <- 1 + d$x + (d$g == "b") + stats::rnorm(200)
  # both levels of `g` and the intercept
  f <- laplace(
    model = laplace_model(
      response = y, distrib = gaussian1_distrib(),
      formula = list(mu ~ 1 + penalized(0 + x + g, distrib = laplace1_distrib(), hyper = c(sigma = 0.5)))
    ),
    data = d
  )
  expect_error(vcov(f), class = "laplace_error_not_applicable")
  expect_identical(covariance_if_any(f, full_covariance(), "mu:(Intercept)"), matrix(NA_real_, 1L, 1L))
  expect_match(convergence(f)@reason, "`mu:(Intercept)`; `mu:penalized(0 + x + g):ga`", fixed = TRUE)
  k <- convergence(f)
  expect_identical(utils::capture.output(print(k))[1L], "converged: not known, coefficients not determined")
  expect_identical(k@estimates$name[1:2], c("mu:(Intercept)", "mu:penalized(0 + x + g):ga"))
  expect_equal(k@estimates$estimate[1L], coef(f)[["mu:(Intercept)"]])
  expect_identical(unique(k@estimates$state), "not determined")
  expect_no_error(summary(f))
})

test_that("the edf of a smooth with a factor in `by` are printed for each level when the library gives them", {
  set.seed(6)
  d <- data.frame(x = stats::runif(300), z = stats::runif(300), w = stats::runif(300), sex = gl(2, 1, 300, labels = c("F", "M")))
  d$y <- sin(6 * d$x) + stats::rnorm(300, sd = 0.3)
  f <- laplace(
    model = laplace_model(
      response = y, distrib = gaussian1_distrib(),
      formula = list(mu ~ 1 + sex + s(x, by = sex) + te(w, z, by = sex, smooths = bspline_smooth(k = 4)))
    ),
    data = d
  )
  edf_lines <- function() grep("by = sex)  *edf", summary(f)@lines, value = TRUE)
  ask <- ask_fit
  # the rows of the levels as the library gives them, with made-up numbers
  answer <- function(levels) {
    function(f, question, ...) {
      out <- ask(f, question, ...)
      if (question != "degrees_of_freedom") return(out)
      out$by_column <- out$by_column[nzchar(out$by_column$grouping), ]
      if (!levels) return(out)
      total <- out$degrees_of_freedom
      total <- total[!is.na(f@names$terms[term_key(total$equation, total$term)]), ]
      rows <- total[rep(seq_len(nrow(total)), each = 2L), ]
      out$by_column <- data.frame(
        grouping = "", equation = rows$equation, term = rows$term, column = c("F", "M"), coefficients = 1,
        degrees_of_freedom = c(1.25, 2.5, 3.75, 4.5), corrected_degrees_of_freedom = 1
      )
      out
    }
  }
  local_mocked_bindings(ask_fit = answer(levels = FALSE))
  expect_match(edf_lines(), "edf [0-9.]+$")
  local_mocked_bindings(ask_fit = answer(levels = TRUE))
  lines <- edf_lines()
  expect_length(lines, 2L)
  expect_match(lines[1L], "s\\(x, by = sex\\) .*edf [0-9.]+ \\(F 1.25, M 2.50\\)$")
  expect_match(lines[2L], "te\\(w, z, by = sex\\) .*edf [0-9.]+ \\(F 3.75, M 4.50\\)$")
})

test_that("a smoothing parameter whose interval says nothing is printed without it", {
  rows <- data.frame(
    name = c("mu:s(x):lambda", "mu:te(x, z):lambda[x]", "mu:s(z):lambda", "mu:random(1 | g):sigma", "mu:s(w):lambda", "mu:s(v):lambda"),
    estimate = 1, se = 1, lower = c(1e-6, 1e-5, 1e-4, 1e-6, NA, 1), upper = c(1e5, 2e5, 1e5, 1e5, NA, NA)
  )
  out <- without_vague_intervals(rows)
  expect_identical(is.na(out$se), c(TRUE, TRUE, FALSE, FALSE, FALSE, FALSE))
  expect_identical(is.na(out$lower), c(TRUE, TRUE, FALSE, FALSE, TRUE, FALSE))
  expect_identical(is.na(out$upper), c(TRUE, TRUE, FALSE, FALSE, TRUE, TRUE))
  expect_identical(out$estimate, rows$estimate)
})

test_that("the head of a fit names a censored response and counts its observations", {
  d <- data.frame(
    a = c(1, 2, 3, -Inf, 2, 1.5), b = c(2, 2, Inf, 1, 3, 1.5), seen = c(TRUE, TRUE, FALSE, TRUE, TRUE, FALSE), from = 0
  )
  of <- function(response) c(response_text(response), censoring_text(response, d))
  expect_identical(of(right_censored_response(time = b, event = seen)), c("`b`, right censored, event = `seen`", "4 exact, 2 right censored"))
  expect_identical(of(left_censored_response(time = b, event = seen, exit = a, entry = from)), c(
    "`b`, left censored, event = `seen`, entry = `from`, exit = `a`", "4 exact, 2 left censored"
  ))
  expect_identical(of(interval_censored_response(lower = a, upper = b)), c(
    "`a` to `b`, interval censored", "2 exact, 1 right censored, 1 left censored, 2 interval censored"
  ))
  expect_identical(of(exact_response(y = b, entry = from)), "`b`, entry = `from`")
  expect_identical(censoring_text(interval_censored_response(lower = from, upper = seen), d[1:2, ]), "all interval censored")

  set.seed(7)
  d <- data.frame(y = stats::rnorm(60), seen = rep(c(TRUE, TRUE, FALSE), 20))
  f <- laplace(
    model = laplace_model(
      response = right_censored_response(time = y, event = seen), distrib = gaussian1_distrib(), formula = list(mu ~ 1)
    ),
    data = d, control = laplace_control(keep_data = FALSE)
  )
  head <- c("Laplace fit of `y`, right censored, event = `seen`", "gaussian1 distrib", "observations: 60 (40 exact, 20 right censored)")
  expect_identical(summary(f)@lines[1:3], head)
  expect_identical(utils::capture.output(print(f))[1:3], head)
})

test_that("a constant probability of a point is printed as a probability, and with a formula on its link", {
  set.seed(8)
  d <- data.frame(x = stats::runif(300), g = gl(2, 1, 300))
  d$y <- ifelse(stats::runif(300) < 0.3, 0, stats::rpois(300, 3))
  d$z <- ifelse(d$y == 0, 0, stats::rgamma(300, shape = 2))
  fit <- function(response, distrib, mass = mass[0] ~ 1, ...) {
    eval(bquote(laplace(model = laplace_model(response = .(as.name(response)), distrib = distrib, formula = list(mu ~ 1 + x, mass)), data = d, ...)))
  }
  shown <- function(f, title) {
    lines <- summary(f, level = 0.9)@lines
    expect_false(any(grepl("mass[0], ", lines, fixed = TRUE)))
    unlist(utils::read.table(text = lines[match(ruled(title), lines) + 2L], row.names = 1L), use.names = FALSE)
  }
  expected <- function(f) {
    r <- summary(f, level = 0.9)@coefficients
    r <- r[r$name == "mass[0]:(Intercept)", ]
    c(stats::plogis(r$estimate), stats::dlogis(r$estimate) * r$se, stats::plogis(r$lower), stats::plogis(r$upper))
  }
  inflated <- inflated_distrib(distrib = poisson_distrib())
  a <- fit("y", inflated, control = laplace_control(keep_data = FALSE))
  expect_equal(shown(a, "added probability"), expected(a), tolerance = 1e-3)
  lines <- format_fit(a)
  expect_equal(as.numeric(sub("^.* ", "", lines[match(ruled("added probability"), lines) + 1L])), expected(a)[1L], tolerance = 1e-3)
  b <- fit("z", adjusted_distrib(distrib = gamma1_distrib()))
  expect_equal(shown(b, "probability of the point"), expected(b), tolerance = 1e-3)
  varying <- summary(fit("y", inflated, mass[0] ~ 1 + g))@lines
  expect_true(ruled("mass[0], logit link") %in% varying)
  expect_false(any(grepl("added probability", varying, fixed = TRUE)))
})

test_that("several points with a probability of their own", {
  skip_without_library()
  set.seed(10)
  d <- data.frame(x = stats::runif(400), k = gl(3, 1, 400))
  d$share <- ifelse(d$k == 1, sample(0:1, 400, TRUE), stats::rbeta(400, 2, 3))
  law <- adjusted_distrib(distrib = beta_distrib(), at = c(none = 0, all = 1))
  f <- laplace(model = laplace_model(response = share, distrib = law, formula = list(mu ~ 1 + x)), data = d)
  # constant probabilities are the frequencies of the points, and the coefficients the logarithms of their ratios
  p <- c(mean(d$share == 0), mean(d$share == 1))
  expect_equal(unname(coef(f)[c("mass[none]:(Intercept)", "mass[all]:(Intercept)")]), log(p / (1 - sum(p))), tolerance = 1e-5)
  v <- predict(f, newdata = d[1L, ], what = parameter_values(names = "mass"), interval = confidence_interval())
  se <- sqrt(p * (1 - p) / 400)
  expect_equal(unlist(v[c("mass[none]", "mass[all]")], use.names = FALSE), p, tolerance = 1e-5)
  expect_equal(unlist(v[c("mass[none].se", "mass[all].se")], use.names = FALSE), se, tolerance = 1e-4)
  z <- stats::qnorm(0.975) * se / (p * (1 - p))
  expect_equal(unlist(v[c("mass[none].lower", "mass[all].lower")], use.names = FALSE), stats::plogis(stats::qlogis(p) - z), tolerance = 1e-4)
  lines <- summary(f)@lines
  at <- match(ruled("probabilities of the points"), lines)
  shown <- utils::read.table(text = sub("beta part", "beta_part", lines[at + 2:4]), row.names = 1L)
  expect_identical(rownames(shown), c("mass[none]", "mass[all]", "beta_part"))
  # what is left to the distrib is a frequency too
  rest <- 1 - sum(p)
  expect_equal(shown[[1L]], c(p, rest), tolerance = 1e-3)
  expect_equal(shown[[2L]][3L], sqrt(rest * (1 - rest) / 400), tolerance = 1e-3)
  expect_equal(unlist(shown[3L, 3:4], use.names = FALSE), stats::plogis(stats::qlogis(rest) + c(-1, 1) * stats::qnorm(0.975) / sqrt(400 * rest * (1 - rest))), tolerance = 1e-3)
  expect_false(any(grepl("logit link", lines[at:length(lines)], fixed = TRUE)))

  # with an explanatory variable the equations stay on their scale: a factor gives the frequencies of its levels
  g <- laplace(model = laplace_model(response = share, distrib = law, formula = list(mu ~ 1, mass ~ 1 + big)), data = transform(d, big = x > 0.5))
  expect_true(ruled("mass[none], log ratio to the beta part") %in% summary(g)@lines)
  v <- fitted(g, what = parameter_values(names = "mass"))
  expect_equal(v[["mass[all]"]], stats::ave(as.numeric(d$share == 1), d$x > 0.5), tolerance = 1e-5)

  # a held number is the logarithm of a ratio: the probability of its point follows that of the other one
  held <- fixed_distrib(distrib = law, values = c("mass[all]" = -2))
  h <- laplace(model = laplace_model(response = share, distrib = held, formula = list(mu ~ 1)), data = d)
  v <- unlist(fitted(h, what = parameter_values(names = "mass"))[1L, ])
  expect_equal(v[["mass[all]"]] / (1 - sum(v)), exp(-2), tolerance = 1e-8)
  expect_equal(v[["mass[none]"]], p[1L], tolerance = 1e-5)
})

test_that("numbers that are the same at every row are printed for a fit that keeps no rows", {
  set.seed(9)
  d <- data.frame(a = stats::rnorm(200), x = stats::runif(200), g = gl(10, 20), t = letters[1:4], l = c(TRUE, FALSE))
  d$b <- d$a + stats::rnorm(200)
  d$z <- matrix(stats::rnorm(400), ncol = 2)
  m <- laplace_model(
    response = c(a, b), distrib = mvgaussian1_distrib(covariance = unstructured_matrix()),
    formula = list(mu ~ 1 + poly(x, 2) + t + l + z + random(1 | g))
  )
  f <- laplace(model = m, data = d)
  g <- laplace(model = m, data = d, control = laplace_control(keep_data = FALSE))
  without_time <- function(f) grep("elapsed", summary(f)@lines, value = TRUE, invert = TRUE)
  expect_identical(without_time(g), without_time(f))
})

test_that("the numbers of random effects go one for each line when print() has no room for them", {
  set.seed(11)
  d <- data.frame(y = stats::rnorm(90), x = stats::runif(90), g = gl(9, 10))
  f <- laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + random(1 + x | g))), data = d)
  old <- options(width = 200)
  on.exit(options(old))
  wide <- grep("random(", format_fit(f), fixed = TRUE, value = TRUE)
  expect_match(wide, "sd\\[x\\] .*, cor\\[\\(Intercept\\), x\\] .*, 9 levels")
  options(width = 60)
  lines <- format_fit(f)
  at <- grep("random(", lines, fixed = TRUE)
  expect_match(lines[at], "^  random\\(1 \\+ x \\| g\\) +mvgaussian1 distrib, 9 levels")
  each <- strsplit(trimws(lines[at + 1:3]), " {2,}")
  expect_identical(vapply(each, `[`, "", 1L), c("sd[(Intercept)]", "sd[x]", "cor[(Intercept), x]"))
})

test_that("the head of a summary has the options that differ from the defaults", {
  expect_identical(option_text(ml()), "ml()")
  expect_identical(option_text(ml(information = expected_info())), "ml(information = expected_info())")
  expect_identical(option_text(bic(observations = 40)), "bic(observations = 40)")
  expect_identical(option_text(cv(by = g)), "cv(by = `g`)")
  set.seed(10)
  d <- data.frame(y = stats::rnorm(90), g = gl(9, 10), w = 1:3)
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + random(1 | g)))
  plain <- laplace(model = m, data = d)
  f <- laplace(
    model = m, data = d, weights = w, outer_criterion = reml(information = expected_info()), control = laplace_control(keep_data = FALSE)
  )
  expect_identical(summary(plain)@lines[3:6], c("observations: 90", "converged: yes", "outer criterion: ml()", ""))
  expect_identical(summary(f, level = 0.9, covariance = conditional_covariance())@lines[3:7], c(
    "observations: 90, weights = `w`", "converged: yes", "outer criterion: reml(information = expected_info())",
    "intervals: level = 0.9, conditional_covariance()", ""
  ))
  expect_identical(summary(f, level = 0.9)@lines[6L], "intervals: level = 0.9")
})

test_that("the curve of a smooth of another parameter adds up to the value of the equation, alone and by a number", {
  skip_without_library()
  set.seed(2)
  d <- data.frame(x = runif(400), z = runif(400), g = gl(2, 1, 400, labels = c("a", "b")))
  d$in_a <- as.double(d$g == "a")
  d$in_b <- 1 - d$in_a
  d$y <- 2 * d$x + rnorm(400, sd = exp(-1 + sin(3 * d$x)))
  over <- bspline_smooth(k = 6, lower = -0.5, upper = 2.8)
  of <- function(sigma) laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x, sigma)), data = d)
  f <- of(sigma ~ 1 + s(predictor_of(mu), smoother = over))
  p <- fitted(f, what = parameter_values(link_scale = TRUE))
  at <- term_curve(f, newdata = list("predictor_of(mu)" = p[[1L]]))
  expect_equal(mean(at$estimate), 0, tolerance = 1e-8)
  expect_equal(coef(f)[["sigma:(Intercept)"]] + at$estimate, p[[2L]], tolerance = 1e-8)
  expect_true(all(at$se > 0))
  grid <- term_curve(f)
  expect_equal(range(grid[["predictor_of(mu)"]]), range(p[[1L]]))
  expect_s3_class(plot(f, what = curve_plot()), "ggplot")
  expect_error(term_curve(f, newdata = d), "must have a column `predictor_of(mu)` of finite numbers", fixed = TRUE)

  h <- of(sigma ~ 1 + z + s(value_of(mu), by = z, smoother = over))
  p <- fitted(h, what = parameter_values(link_scale = TRUE))
  at <- term_curve(h, newdata = list("value_of(mu)" = p[[1L]], z = d$z))
  expect_equal(coef(h)[["sigma:(Intercept)"]] + coef(h)[["sigma:z"]] * d$z + at$estimate, p[[2L]], tolerance = 1e-8)
  expect_error(of(sigma ~ 1 + s(value_of(mu), by = g, smoother = over)), "a curve of `value_of(mu)` for each level of `g`", fixed = TRUE)
  # what the message says to write
  two <- of(sigma ~ 0 + in_a + in_b + s(value_of(mu), by = in_a, smoother = over) + s(value_of(mu), by = in_b, smoother = over))
  expect_identical(nrow(term_curve(two)), 200L)
})

test_that("the probability of one point takes the links of a probability", {
  skip_without_library()
  set.seed(8)
  n <- 500
  d <- data.frame(x = stats::rnorm(n))
  d$y <- ifelse(stats::runif(n) < stats::pnorm(-0.5 + 0.6 * d$x), 0, stats::rgamma(n, shape = 2, rate = 1))
  for (name in c("probit", "cauchit", "cloglog")) {
    link <- get(paste0(name, "_link"))()
    m <- laplace_model(
      response = y, distrib = adjusted_distrib(distrib = gamma1_distrib(), at = 0, link_mass = link),
      formula = list(mu ~ 1, phi ~ 1, mass[0] ~ 1 + x)
    )
    f <- laplace(model = m, data = d)
    g <- stats::glm(y == 0 ~ x, family = stats::binomial(link = name), data = d)
    names <- c("mass[0]:(Intercept)", "mass[0]:x")
    expect_equal(unname(coef(f)[names]), unname(stats::coef(g)), tolerance = 1e-5)
    expect_equal(fitted(f, what = parameter_values(names = "mass"))[["mass[0]"]], unname(stats::fitted(g)), tolerance = 1e-5)
  }
})

test_that("the distribution of a censored response is estimated from what is known of each row", {
  estimate <- function(from, to, t, discrete = FALSE) {
    probability_above(distribution_of_intervals(from, to, discrete), t, discrete)
  }
  # right censoring, by hand: 5 values, those of 2 and 4 censored
  expect_equal(estimate(c(1, 2, 3, 4, 5), c(1, Inf, 3, Inf, 5), c(0, 1, 2.5, 3, 4.5, 5)), c(5, 4, 4, 8 / 3, 8 / 3, 0) / 5, tolerance = 1e-5)
  # nothing is known after the last limit
  expect_equal(estimate(c(1, 2, 3), c(1, 2, Inf), c(1, 2.5, 3, 4)), c(2 / 3, 1 / 3, 1 / 3, NA))
  # left censoring is right censoring with the signs changed
  y <- c(3.1, 4, 5.2, 6, 7.3)
  seen <- c(TRUE, FALSE, TRUE, FALSE, TRUE)
  t <- c(3.5, 4.5, 6.5)
  left <- estimate(ifelse(seen, y, -Inf), y, t)
  expect_equal(left, 1 - estimate(-y, ifelse(seen, -y, Inf), -t))
  # intervals side by side: their proportions, spread evenly inside them
  expect_equal(estimate(c(0, 0, 0, 1), c(1, 1, 1, 3), c(0, 0.5, 1, 2, 3)), c(1, 0.625, 0.25, 0.125, 0))
  # counts known two by two: 0 or 1 in three rows, 2 or 3 in one
  expect_equal(estimate(c(-1, -1, -1, 1), c(1, 1, 1, 3), 0:3, TRUE), c(0.625, 0.25, 0.125, 0))
  # no likelihood is higher near the estimate, with every kind of row at once
  set.seed(1)
  y <- rnorm(60)
  kind <- rep(1:4, 15)
  from <- ifelse(kind == 1, y, ifelse(kind == 2, y - 0.4, ifelse(kind == 3, -Inf, floor(2 * y) / 2)))
  to <- ifelse(kind == 1, y, ifelse(kind == 2, Inf, ifelse(kind == 3, y + 0.3, floor(2 * y) / 2 + 0.5)))
  known <- distribution_of_intervals(from, to, FALSE)
  exact <- from == to
  inside <- outer(seq_along(y), seq_along(known$p), function(i, k) {
    ifelse(exact[i], known$lower[k] == from[i] & known$upper[k] == from[i],
           known$upper[k] <= to[i] & ifelse(known$lower[k] == known$upper[k], known$lower[k] > from[i], known$lower[k] >= from[i]))
  })
  # at the maximum each derivative is at most the number of rows, and equal to it where there is probability
  slope <- colSums(inside / as.vector(inside %*% known$p))
  expect_lt(max(slope), 60 * 1.001)
  expect_lt(max(abs(slope[known$p > 1e-3] - 60)), 0.06)
  # with many ends they are moved to 500 of them: the curve stays the same to a few thousandths
  set.seed(2)
  from <- rexp(3000)
  width <- runif(3000)
  many <- estimate(from, from + width, c(0.5, 1, 2))
  expect_equal(many, vapply(c(0.5, 1, 2), function(t) mean(pmin(pmax((from + width - t) / width, 0), 1)), numeric(1L)), tolerance = 0.2)
})

test_that("simulation_plot() of a censored response draws P(Y > t)", {
  set.seed(5)
  d <- data.frame(x = runif(300))
  d$y <- exp(1 + d$x) * stats::rweibull(300, 1.5)
  d$limit <- runif(300, 1, 12)
  d$time <- pmin(d$y, d$limit)
  d$seen <- d$y <= d$limit
  f <- laplace(
    laplace_model(response = right_censored_response(time = time, event = seen), distrib = weibull_distrib(), formula = list(m ~ 1 + x)),
    data = d
  )
  p <- plot(f, what = simulation_plot(nsim = 5))
  expect_identical(c(p$labels$x, p$labels$y), c("t", "P(Y > t)"))
  own <- ggplot2::layer_data(p, 2)
  # Kaplan-Meier, multiplied over the events
  u <- sort(d$time[d$seen])
  steps <- cumprod(1 - 1 / vapply(u, function(v) sum(d$time >= v), numeric(1L)))
  expect_equal(own$y, c(1, steps)[findInterval(own$x, u) + 1L], tolerance = 1e-5)
  # the simulated responses are not censored
  set.seed(1)
  p <- plot(f, what = simulation_plot(nsim = 1))
  set.seed(1)
  drawn <- simulate(f, nsim = 1)[[1L]]
  s <- ggplot2::layer_data(p, 1)
  expect_equal(s$y, vapply(s$x, function(t) mean(drawn > t), numeric(1L)))
  apart <- plot(f, what = simulation_plot(nsim = 5, difference = TRUE))
  expect_identical(apart$labels$y, "P(Y > t) - simulated mean")
  expect_equal(sum(ggplot2::layer_data(apart, 1)$y), 0, tolerance = 1e-8)
  # limits on the left: the curve starts at the lowest value that is seen
  d$time <- pmax(d$y, 2)
  d$seen <- d$y > 2
  f <- laplace(
    laplace_model(response = left_censored_response(time = time, event = seen), distrib = weibull_distrib(), formula = list(m ~ 1 + x)),
    data = d
  )
  own <- ggplot2::layer_data(plot(f, what = simulation_plot(nsim = 2)), 2)
  expect_gte(min(own$x), 1.9)
  expect_equal(own$y[1L], mean(d$seen), tolerance = 0.02)
  # counts, known two by two
  d$z <- rpois(300, 4)
  d$from <- d$z - d$z %% 2
  d$to <- d$from + 1
  f <- laplace(
    laplace_model(response = interval_censored_response(lower = from, upper = to), distrib = poisson_distrib(), formula = list(mu ~ 1)),
    data = d
  )
  own <- ggplot2::layer_data(plot(f, what = simulation_plot(nsim = 2)), 2)
  odd <- own$x %% 2 == 1
  expect_equal(own$y[odd], vapply(own$x[odd], function(t) mean(d$z > t), numeric(1L)), tolerance = 1e-5)
})

test_that("the density of a response reaches its smallest and its largest value", {
  # values spread evenly between 0 and 1 have density 1, also at the ends
  even <- (seq_len(1000) - 0.5) / 1000
  expect_equal(density_between(even, c(0, 1), FALSE, c(0, 1)), rep(1, 512L), tolerance = 0.01)
  expect_lt(density_between(even, c(-Inf, Inf), FALSE, c(0, 1))[1L], 0.6)
  # without limits it is the one of stats::density()
  set.seed(1)
  v <- rnorm(200)
  expect_equal(density_between(v, c(-Inf, Inf), FALSE, c(-2, 2)), stats::density(v, from = -2, to = 2, n = 512L)$y)
  # an angle has the same density at both ends
  v <- ((rnorm(500, 3) + pi) %% (2 * pi)) - pi
  y <- density_between(v, c(-pi, pi), TRUE, c(-pi, pi))
  expect_equal(y[1L], y[512L], tolerance = 1e-3)
  # the limits of a truncated distrib
  d <- data.frame(y = 1 + stats::qnorm(stats::pnorm(0.5) + (1 - stats::pnorm(0.5)) * even))
  f <- laplace(
    laplace_model(response = y, distrib = truncated_distrib(distrib = gaussian1_distrib(), lower = 1.5), formula = list(mu ~ 1)), data = d
  )
  own <- ggplot2::layer_data(plot(f, what = simulation_plot(nsim = 1)), 2)
  expect_gt(own$y[1L], 0.8 * stats::dnorm(0.5) / (1 - stats::pnorm(0.5)))
})

test_that("response_plot() of ordered categories has a panel for each category but the last", {
  d <- MASS::housing[rep(1:72, MASS::housing$Freq), ]
  f <- laplace(laplace_model(response = Sat, distrib = ordinal_distrib(), formula = list(mu ~ 1 + Infl)), data = d)
  p <- plot(f, what = response_plot())
  expect_identical(levels(p$data$panel), c("Sat > Low", "Sat > Medium"))
  # Infl has three levels, so three groups, in the order of their probabilities
  above <- function(k) vapply(split(as.integer(d$Sat) > k, d$Infl), mean, numeric(1L), USE.NAMES = FALSE)
  expect_equal(p$data$observed, c(above(1), above(2)))
  fitted <- as.matrix(fitted(f, what = category_values()))[match(levels(d$Infl), d$Infl), ]
  expect_equal(p$data$x, unname(c(fitted[, 2] + fitted[, 3], fitted[, 3])))
  # the simulated proportions are around the fitted probabilities
  shades <- ggplot2::layer_data(p, 1)
  middle <- vapply(split(shades, list(shades$xmin, shades$PANEL), drop = TRUE), function(s) weighted.mean((s$ymin + s$ymax) / 2, s$alpha), numeric(1L))
  expect_equal(unname(middle), 2 * asin(sqrt(p$data$x)), tolerance = 0.03)
  # the residuals against the mean of the numbers of the categories
  p <- plot(f, what = residual_fitted_plot())
  expect_identical(p$labels$x, "fitted mean category")
  expect_equal(p$data$fitted, as.vector(as.matrix(fitted(f, what = category_values())) %*% 1:3))
  expect_length(plot(f)$patches$plots, 2L)
  # it is not in the figure of the diagnostics
  expect_null(plot(f)$patches$annotation$caption)
})

test_that("the residuals of several responses are lines in one band, and those that leave it are named", {
  skip_without_library()
  own <- names(iris)[1:4]
  fit <- function(formula) {
    laplace(
      laplace_model(
        response = c(Sepal.Length, Sepal.Width, Petal.Length, Petal.Width), distrib = mvgaussian1_distrib(), formula = list(formula)
      ),
      data = iris
    )
  }
  right <- fit(mu ~ 1 + Species)
  p <- plot(right)
  expect_equal(plot(right, what = residual_plot())$data, p$data)
  r <- residuals(right)
  expect_identical(unique(p$data$line), c(own, "joint"))
  for (k in 1:5) expect_equal(p$data$residual[p$data$line == c(own, "joint")[k]], sort(r[[k]]) - stats::qnorm(ppoints(150, a = 0.5)))
  # the right model has no response outside the band, the one without Species the two that have groups
  named <- function(p) p$scales$get_scales("colour")$breaks
  expect_identical(named(p), "joint")
  expect_identical(sort(named(plot(fit(mu ~ 1)))), c("Petal.Length", "Petal.Width", "joint"))
  turned <- plot(right, what = residual_plot(difference = FALSE))
  expect_equal(turned$data$residual, p$data$residual + p$data$expected)
  for (what in list(residual_fitted_plot(), autocorrelation_plot(), residual_plot(against = "Species"), response_plot())) {
    expect_error(plot(right, what = what), "draws one response", class = "laplace_error_not_available")
  }
  # one panel of densities for each response
  p <- plot(right, what = simulation_plot(nsim = 5))
  expect_identical(vapply(1:4, function(j) p[[j]]$labels$x, ""), own)
  expect_equal(ggplot2::layer_data(p[[3]], 2L)$y, density_between(iris$Petal.Length, c(-Inf, Inf), FALSE, range(p[[3]]$data$x)))
  # samples from the right distribution leave the band as often as they should, also when only some ranks are drawn
  set.seed(6)
  for (n in c(60, 400)) {
    at <- ranks_of(n)
    tail <- tail_of_band(at, n, 0.9)
    lower <- qbeta(tail, at, n + 1 - at)
    upper <- qbeta(tail, at, n + 1 - at, lower.tail = FALSE)
    expect_equal(mean(replicate(5000, any((u <- sort(runif(n))[at]) < lower | u > upper))), 0.1, tolerance = 0.2)
  }
  state <- .Random.seed
  tail_of_band(1:10, 10, 0.9)
  expect_identical(.Random.seed, state)
})

test_that("simulation_plot() has a panel for the values with a probability of their own", {
  skip_without_library()
  set.seed(4)
  d <- data.frame(x = runif(300))
  d$y <- ifelse(runif(300) < 0.3, 3, rgamma(300, 4, 4 / exp(0.5 + d$x)))
  f <- laplace(
    laplace_model(response = y, distrib = adjusted_distrib(gamma1_distrib(), at = c(three = 3)), formula = list(mu ~ 1 + x)), data = d
  )
  p <- plot(f, what = simulation_plot())
  expect_equal(p[[1]]$data$observed, mean(d$y == 3))
  expect_identical(p[[1]]$scales$get_scales("x")$labels, "3")
  expect_identical(p[[2]]$labels$x, "y, without 3")
  expect_equal(ggplot2::layer_data(p[[2]], 2L)$y, density_between(d$y[d$y != 3], c(0, Inf), FALSE, range(p[[2]]$data$x)))
  # the simulated proportions are around the estimated probability
  shades <- ggplot2::layer_data(p[[1]], 1L)
  expect_equal(weighted.mean((shades$ymin + shades$ymax) / 2, shades$alpha), fitted(f, what = parameter_values())[["mass[three]"]][1], tolerance = 0.05)
})

test_that("response_plot() of one choice in each row compares the numbers of each category with the expected ones", {
  skip_without_library()
  set.seed(9)
  n <- 900
  d <- data.frame(x = runif(n, -1, 1))
  own <- function(eta) {
    p <- exp(eta) / rowSums(exp(eta))
    d[c("bus", "car", "bike")] <- t(apply(p, 1L, function(p) stats::rmultinom(1, 1, p)))
    laplace(laplace_model(response = c(bus, car, bike), distrib = multinomial_distrib(), formula = list(mu ~ 1 + x)), data = d)
  }
  f <- own(cbind(0, 0.5 + d$x, -0.5 - d$x))
  p <- plot(f)
  expect_equal(plot(f, what = response_plot())$data, p$data)
  expect_null(p$scales$get_scales("colour"))
  # the third group of the second category, by hand
  probability <- fitted(f, what = category_values())[[2L]]
  rows <- order(probability)[181:270]
  chosen <- columns_of_rows(f)$car[rows]
  by_hand <- (sum(chosen) - sum(probability[rows])) / sqrt(sum(probability[rows] * (1 - probability[rows])))
  expect_equal(p$data$difference[p$data$category == "car" & p$data$group == 3], by_hand)
  # a curve that the model does not have
  p <- plot(own(cbind(0, 0, 4 * d$x^2 - 1)))
  expect_true("bike" %in% p$scales$get_scales("colour")$breaks)
  # without explanatory variables there is one group, and the model gives its numbers
  f <- laplace(laplace_model(response = c(a, b), distrib = multinomial_distrib(), formula = list(mu ~ 1)), data = data.frame(a = rep(0:1, 30), b = rep(1:0, 30)))
  expect_equal(plot(f)$data$difference, c(0, 0), tolerance = 1e-5)
})

test_that("the axis of a curve names the parameter on the scale of its link", {
  set.seed(1)
  e <- data.frame(x = runif(200), k = runif(200), y = rnorm(200), o = factor(rep(1:3, length.out = 200), ordered = TRUE))
  e[c("a", "b")] <- t(stats::rmultinom(200, 5, c(1, 2)))
  axis_of <- function(name, ...) {
    p <- plot(laplace(model = laplace_model(...), data = e), what = curve_plot(term = name))
    expect_identical(p$labels$title, name)
    p$labels$y
  }
  two <- list(mu ~ 1 + s(x), sigma ~ 1 + s(x))
  expect_identical(axis_of("mu:s(x)", response = y, distrib = gaussian1_distrib(), formula = two), "effect on mu")
  expect_identical(axis_of("sigma:s(x)", response = y, distrib = gaussian1_distrib(), formula = two), "effect on log(sigma)")
  expect_identical(
    axis_of("mu:s(x)", response = o, distrib = ordinal_distrib(), formula = list(mu ~ 1 + s(x))), "effect on logit(P(Y <= k))"
  )
  expect_identical(
    axis_of("mu[a]:s(x)", response = c(a, b), distrib = multinomial_distrib(), formula = list(mu ~ 1 + s(x))), "effect on log ratio to b"
  )
})

test_that("the curves of the groups are together or in panels, each where its group has values", {
  set.seed(2)
  e <- data.frame(x = c(runif(80), runif(80, 0.4, 1)), g = gl(2, 80, labels = c("a", "b")), y = rnorm(160))
  f <- laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + g + s(x, by = g))), data = e)
  p <- plot(f, what = curve_plot())
  expect_s3_class(p$facet, "FacetNull")
  expect_length(unique(ggplot2::layer_data(p, 3L)$colour), 2L)
  for (own in levels(e$g)) {
    drawn <- p$data$x[p$data$g == own]
    expect_true(min(drawn) >= min(e$x[e$g == own]) && max(drawn) <= max(e$x[e$g == own]))
  }
  # the values of the curve are those of term_curve()
  numbers <- term_curve(f)
  expect_equal(p$data$estimate, numbers$estimate[match(paste(p$data$g, p$data$x), paste(numbers$g, numbers$x))])
  apart <- plot(f, what = curve_plot(separate_panels = TRUE))
  expect_s3_class(apart$facet, "FacetWrap")
  expect_equal(apart$data, p$data)
  expect_error(curve_plot(separate_panels = NA), class = "laplace_error")
})

test_that("a square root axis has at least three values", {
  expect_identical(square_root_breaks(c(0, 100)), c(0, 1, 2, 5, 10, 20, 50, 100))
  expect_gte(sum(square_root_breaks(c(2.7, 7.4)) >= 2.7), 3L)
})

test_that("response_plot() draws what is known of a censored response", {
  set.seed(7)
  d <- data.frame(x = runif(200))
  d$y <- 1 + d$x + rnorm(200)
  d$low <- ifelse(d$y > 2.5, 2.5, ifelse(d$y < 0.5, -Inf, d$y - (d$x > 0.5) * 0.2))
  d$high <- ifelse(d$y > 2.5, Inf, ifelse(d$y < 0.5, 0.5, d$y + (d$x > 0.5) * 0.3))
  f <- laplace(
    laplace_model(response = interval_censored_response(lower = low, upper = high), distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x)),
    data = d
  )
  p <- plot(f, what = response_plot())
  expect_identical(c(p$labels$x, p$labels$y), c("fitted median", "Y"))
  median <- fitted(f, what = quantile_values(probabilities = 0.5))[[1L]]
  both <- is.finite(d$low) & is.finite(d$high)
  segments <- ggplot2::layer_data(p, 2)
  own <- both & d$low < d$high
  expect_equal(segments[c("x", "y", "yend")], data.frame(x = median[own], y = d$low[own], yend = d$high[own]), ignore_attr = TRUE)
  points <- ggplot2::layer_data(p, 3)
  # an exact value, a triangle up at the limit on the right, a triangle down at the limit on the left
  expect_equal(points$shape, ifelse(both, 16, ifelse(is.infinite(d$high), 2, 6))[!own])
  expect_equal(points$y, ifelse(is.finite(d$low), d$low, d$high)[!own])
  expect_equal(unique(ggplot2::layer_data(plot(f, what = response_plot(swap_axes = TRUE)), 3)$shape), unique(c(16, 62, 60)[match(points$shape, c(16, 2, 6))]))
  d$time <- pmin(d$y, 2)
  d$seen <- d$y <= 2
  f <- laplace(
    laplace_model(response = right_censored_response(time = time, event = seen), distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x)),
    data = d
  )
  p <- plot(f, what = response_plot())
  expect_identical(p$labels$y, "time")
  expect_equal(ggplot2::layer_data(p, 2)$shape, ifelse(d$seen, 16, 2))
  # every graph of the diagnostics is there
  expect_null(plot(f)$patches$annotation$caption)
})

test_that("a response with `entry` and `exit` is simulated between them", {
  set.seed(6)
  d <- data.frame(x = runif(600), g = gl(30, 20))
  d$y <- exp(1 + d$x) * stats::rweibull(600, 1.5)
  d$from <- runif(600, 0, 3)
  d$to <- d$from + 4
  d <- d[d$y > d$from & d$y <= d$to, ]
  fit <- function(equation) {
    laplace(laplace_model(response = exact_response(y = y, entry = from, exit = to), distrib = weibull_distrib(), formula = list(equation)), data = d)
  }
  f <- fit(m ~ 1 + x)
  drawn <- draws_of(f)(20)
  expect_false(anyNA(drawn))
  expect_true(all(drawn > d$from & drawn <= d$to))
  # the distribution of the distrib between the two, from its values at the fit
  m <- predict(f, what = parameter_values(names = "m"))[[1L]]
  k <- predict(f, what = parameter_values(names = "sigma"))[[1L]]
  P <- function(q) stats::pweibull(q, shape = k, scale = m)
  middle <- (d$from + d$to) / 2
  expect_equal(mean(drawn <= middle), mean((P(middle) - P(d$from)) / (P(d$to) - P(d$from))), tolerance = 0.02)
  expect_s3_class(plot(f, what = simulation_plot(nsim = 2)), "ggplot")
  expect_error(plot(fit(m ~ 1 + x + random(1 | g)), what = simulation_plot()), "random effects")
})

test_that("several responses have a graph, with zeros in the matrix or in its inverse", {
  e <- stats::setNames(iris[1:3], c("a", "b", "c"))
  edges <- list(c("a", "b"), c("b", "c"), c("a", "c"))
  fit <- function(distrib) laplace(laplace_model(response = c(a, b, c), distrib = distrib, formula = list(mu ~ 1)), data = e, compile = FALSE)
  value <- function(f) as.numeric(logLik(f))
  graph <- function(edges) graph_matrix(edges = edges, zeros_in_inverse = TRUE)
  # what the library of this computer does not have is made by compile_distrib()
  if_compiled <- function(distrib) tryCatch(fit(distrib), laplace_error_not_compiled = function(e) NULL)
  if (is.null(if_compiled(mvgaussian1_distrib(correlation = graph(edges)))) || is.null(if_compiled(mvgaussian1_distrib(covariance = diagonal_matrix())))) {
    skip("the library of laws does not have these")
  }
  free <- fit(mvgaussian1_distrib())
  expect_equal(value(fit(mvgaussian1_distrib(correlation = graph(edges)))), value(free), tolerance = 1e-9)
  # the maximum of a chain has the correlations of the data for its pairs, and their product for the other
  f <- fit(mvgaussian1_distrib(correlation = graph(edges[1:2])))
  s <- stats::cor(e)
  r <- c("cor[a, b]" = s[1, 2], "cor[a, c]" = s[1, 2] * s[2, 3], "cor[b, c]" = s[2, 3])
  expect_equal(unlist(fitted(f, what = correlation_values())[1L, ]), r, tolerance = 1e-5)
  n <- nrow(e)
  expect_equal(value(f), value(fit(mvgaussian1_distrib(covariance = diagonal_matrix()))) - n / 2 * sum(log(1 - s[cbind(1:2, 2:3)]^2)), tolerance = 1e-8)
  expect_length(grep("^ +cor\\[", summary(f)@lines), 3L)
  margins <- list(gaussian1_distrib(), gaussian1_distrib(), gaussian1_distrib())
  for (law in list(mvstudent_t1_distrib, function(correlation) gaussian_copula(margins = margins, correlation = correlation))) {
    every <- if_compiled(law(correlation = graph(edges)))
    same <- if_compiled(law(correlation = graph_matrix(edges = edges)))
    if (!is.null(every) && !is.null(same)) expect_equal(value(every), value(same), tolerance = 1e-7)
  }
})

test_that("simulated series of `gas()` and of hidden states depend on their own past as the observed ones do", {
  skip_without_library()
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  set.seed(21)
  n <- 600L
  d <- data.frame(t = seq_len(n), state = cumsum(stats::runif(n) < 0.1) %% 2)
  d$y <- as.numeric(stats::arima.sim(list(ar = 0.8), n))
  d$count <- stats::rpois(n, c(2, 8)[d$state + 1])
  lag_one <- function(v) stats::cor(v[-1L], v[-n])
  models <- list(
    y = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + gas(time = t))),
    count = laplace_model(
      response = count, distrib = hidden_markov_distrib(distrib = poisson_distrib(), states = 2, time = t), formula = list(mu ~ 1)
    )
  )
  for (response in names(models)) {
    f <- laplace(model = models[[response]], data = d)
    drawn <- simulate(f, nsim = 200, seed = 1)
    expect_equal(mean(vapply(drawn, lag_one, 1)), lag_one(d[[response]]), tolerance = 0.12)
    expect_lt(abs(mean(unlist(drawn)) - mean(d[[response]])), 0.15 * stats::sd(d[[response]]))
    p <- plot(f, what = simulation_plot(nsim = 20))
    expect_s3_class(p, "ggplot")
    # the same description gives the same draws
    all_of <- coef(f, all = TRUE)
    expect_equal(simulate(models[[response]], nsim = 2, seed = 3, data = d, coefficients = all_of)[1:2], simulate(f, nsim = 2, seed = 3)[1:2], tolerance = 1e-10)
  }
})

test_that("the rows of a level with one component have residuals given the earlier rows of the level", {
  skip_without_library()
  set.seed(22)
  d <- data.frame(g = gl(150, 8))
  d$y <- stats::rpois(nrow(d), c(2, 7)[stats::rbinom(150, 1, 0.4) + 1][d$g])
  f <- laplace(
    model = laplace_model(response = y, distrib = mixture_distrib(distrib = poisson_distrib(), components = 2, by = g), formula = list(mu ~ 1)),
    data = d
  )
  r <- residuals(f, type = quantile_residuals(seed = 1))$residual
  expect_length(r, nrow(d))
  expect_lt(abs(stats::sd(r) - 1), 0.07)
  # given the earlier rows there is no dependence left inside a level
  first <- matrix(r, 8L)
  expect_lt(abs(stats::cor(as.vector(first[-8L, ]), as.vector(first[-1L, ]))), 0.1)
  expect_equal(nrow(residuals(f, type = pearson_residuals())), nrow(d))
})
