# Fits of the true library against `lm()`, `glm()` and closed forms.

skip_without_library <- function() skip_if(is.null(getOption("laplace.library")), "the compiled library is not given")

set.seed(20261227)
n <- 200L
x <- rnorm(n)
z <- runif(n)
d <- data.frame(
  x = x, z = z, sex = factor(rep(c("F", "M"), n / 2)), id = factor(rep(1:20, each = 10)),
  y = 1 + 0.5 * x + rep(rnorm(20, sd = 0.8), each = 10) + rnorm(n, sd = 0.6),
  count = rpois(n, exp(0.3 + 0.4 * x)), yes = rbinom(n, 1, plogis(-0.2 + 0.7 * x)), size = rgamma(n, 3, 3 / exp(0.5 + 0.3 * x))
)
d$wave <- d$y + sin(2 * pi * z)
mean_names <- c("mu:(Intercept)", "mu:x", "mu:sexM")
expect_same_as <- function(f, g, tolerance = 1e-6) {
  expect_identical(convergence(f)@state, "converged")
  expect_equal(unname(coef(f)[mean_names]), unname(coef(g)), tolerance = tolerance)
  expect_equal(unname(vcov(f)[mean_names, mean_names]), unname(vcov(g)), tolerance = 100 * tolerance)
  expect_equal(as.numeric(logLik(f)), as.numeric(logLik(g)), tolerance = tolerance)
}

test_that("a linear model is that of lm(), with the variance of ml() and of reml()", {
  skip_without_library()
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + sex, sigma ~ 1))
  g <- lm(y ~ 1 + x + sex, data = d)
  rss <- sum(resid(g)^2)
  f <- laplace(model = m, data = d)
  expect_equal(unname(coef(f)), c(unname(coef(g)), log(sqrt(rss / n))), tolerance = 1e-6)
  expect_equal(unname(vcov(f)[1:3, 1:3]), unname(vcov(g)) * (n - 3) / n, tolerance = 1e-5)
  expect_equal(as.numeric(logLik(f)), as.numeric(logLik(g)), tolerance = 1e-8)
  expect_equal(c(AIC(f), BIC(f)), c(AIC(g), BIC(g)), tolerance = 1e-8)
  expect_identical(nobs(f), n)
  expect_equal(fitted(f)$mu, unname(fitted(g)), tolerance = 1e-6)
  new <- data.frame(x = c(-1, 2), sex = c("M", "F"))
  expect_equal(predict(f, newdata = new)$mu, unname(predict(g, newdata = new)), tolerance = 1e-6)
  r <- laplace(model = m, data = d, outer_criterion = reml())
  # the search over the criterion stops when it can gain less than 1e-6, that is with sigma within about 1e-4
  expect_equal(unname(coef(r)), c(unname(coef(g)), log(sqrt(rss / (n - 3)))), tolerance = 1e-4)
})

test_that("generalized linear models are those of glm()", {
  skip_without_library()
  fit <- function(response, distrib) {
    laplace(model = eval(bquote(laplace_model(response = .(response), distrib = distrib, formula = list(mu ~ 1 + x + sex)))), data = d)
  }
  expect_same_as(fit(quote(count), poisson_distrib()), glm(count ~ 1 + x + sex, family = poisson(), data = d))
  expect_same_as(fit(quote(yes), bernoulli_distrib()), glm(yes ~ 1 + x + sex, family = binomial(), data = d))
  f <- fit(quote(size), gamma1_distrib())
  g <- glm(size ~ 1 + x + sex, family = Gamma(link = "log"), data = d, control = list(epsilon = 1e-14))
  expect_equal(unname(coef(f)[mean_names]), unname(coef(g)), tolerance = 1e-5)
})

test_that("a balanced random intercept has its closed form", {
  skip_without_library()
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + random(1 | id), sigma ~ 1))
  k <- 10
  groups <- 20
  means <- as.vector(tapply(d$y, d$id, mean))
  within <- sum((d$y - means[d$id])^2) / (n - groups)
  between <- sum((means - mean(means))^2)
  for (restricted in c(FALSE, TRUE)) {
    total <- k * between / (groups - restricted)
    f <- laplace(model = m, data = d, outer_criterion = if (restricted) reml() else ml())
    expect_equal(coef(f), c("mu:(Intercept)" = mean(d$y), "sigma:(Intercept)" = log(within) / 2), tolerance = 1e-5)
    h <- summary(f)@hyperparameters
    expect_identical(h$name, "mu:random(1 | id):sigma")
    expect_equal(h$estimate, sqrt((total - within) / k), tolerance = 1e-5)
    e <- random_effects(f)
    expect_identical(e$level, levels(d$id))
    expect_equal(e$estimate, (1 - within / total) * (means - mean(means)), tolerance = 1e-5)
    if (!restricted) {
      value <- -(n * log(2 * pi) + (n - groups) * log(within) + groups * log(total) + n) / 2
      expect_equal(as.numeric(logLik(f)), value, tolerance = 1e-8)
      expect_equal(sqrt(vcov(f)[1L, 1L]), sqrt(total / n), tolerance = 1e-4)
    }
    expect_equal(predict(f, newdata = d), fitted(f), tolerance = 1e-10)
    expect_equal(predict(f, newdata = d[1L, ], effects = zero_effects())$mu, mean(d$y), tolerance = 1e-5)
    expect_error(predict(f, newdata = transform(d[1L, ], id = "99")), class = "laplace_error")
    expect_equal(
      predict(f, newdata = transform(d[1L, ], id = "99"), effects = estimated_effects(new_levels = TRUE))$mu, mean(d$y), tolerance = 1e-5
    )
  }
})

test_that("the likelihood of a smooth is that of the Gaussian law of the response, by ml() and with either direction of the column", {
  skip_without_library()
  set.seed(1)
  n <- 150
  b <- data.frame(x = stats::runif(n))
  b$y <- sin(5 * b$x) + stats::rnorm(n, sd = 0.5)
  b$r <- 1 - b$x
  of <- function(formula, by = ml()) {
    laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(formula)), data = b, outer_criterion = by)
  }
  f <- of(mu ~ 1 + s(x))
  expect_identical(attr(logLik(f), "df"), 4)
  expect_identical(names(coef(f, all = TRUE))[2:3], c("mu:s(x):unpenalized[1]", "mu:s(x):basis[1]"))
  for (by in list(ml(), reml())) {
    expect_equal(as.numeric(logLik(of(mu ~ 1 + s(r), by))), as.numeric(logLik(of(mu ~ 1 + s(x), by))), tolerance = 1e-8)
  }
  # cubic B-splines on 7 equal intervals, the penalty on the second derivatives, the curves orthogonal to the straight lines
  h <- diff(range(b$x)) / 7
  knots <- min(b$x) + h * (-3:10)
  points <- min(b$x) + h * (rep(0:6, each = 2) + c(0.5 - 1 / sqrt(12), 0.5 + 1 / sqrt(12)))
  e <- eigen(crossprod(splines::splineDesign(knots, points, derivs = 2)), symmetric = TRUE)
  lines <- cbind(1, b$x)
  z <- splines::splineDesign(knots, b$x, outer.ok = TRUE) %*% e$vectors[, 1:8] %*% diag(1 / sqrt(e$values[1:8]))
  z <- stats::lm.fit(lines, z)$residuals
  minus <- function(p) {
    root <- chol(exp(2 * p[1]) * diag(n) + exp(2 * p[2]) * tcrossprod(z))
    scaled <- function(x) backsolve(root, x, transpose = TRUE)
    sum(log(diag(root))) + sum(stats::lm.fit(scaled(lines), scaled(b$y))$residuals^2) / 2 + n / 2 * log(2 * pi)
  }
  best <- stats::optim(c(coef(f)[["sigma:(Intercept)"]], 3), minus, control = list(reltol = 1e-13, maxit = 1000))
  expect_equal(as.numeric(logLik(f)), -best$value, tolerance = 1e-7)
  expect_equal(coef(f)[["sigma:(Intercept)"]], best$par[1], tolerance = 1e-4)
  expect_false(anyNA(term_curve(of(mu ~ 1 + s(x)))$se))
})

test_that("starting values, the names of every quantity, and check_model()", {
  skip_without_library()
  m <- laplace_model(
    response = wave, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + s(z) + random(1 + x | id), sigma ~ 1)
  )
  f <- laplace(model = m, data = d)
  s <- laplace(model = m, data = d, start = c("mu:x" = 0.4, "mu:random(1 + x | id):sd[x]" = 0.3, "mu:s(z):lambda" = 2))
  expect_equal(coef(s), coef(f), tolerance = 1e-4)
  plan <- check_model(model = m, data = d)
  expect_setequal(plan@coefficients$name, names(coef(f, all = TRUE)))
  hyper <- summary(f)@hyperparameters$name
  expect_setequal(plan@hyperparameters$name, hyper)
  expect_true(all(hyper %in% coefficient_names(model = m, data = d)))
  # 3 coefficients, 9 of the smooth, one of them its straight line, 2 effects for each level
  levels <- nlevels(factor(d$id))
  expect_identical(utils::capture.output(print(plan))[-1L], c(
    "rows: 200", paste0("coefficients: ", 12 + 2 * levels, " (4 estimated with the hyperparameters)"), "  without a penalty: 3", "  of smooths: 9",
    paste0("  random effects: ", 2 * levels), "hyperparameters: 4"
  ))
  other <- laplace_model(
    response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + random(1 | id) + seg(z, npsi = 2, subformulas = list(
      psi[1] ~ 1 + random(1 | id), psi[2] ~ 1 + random(1 | id)
    ))),
    fixed = c("mu:random(1 | id):sigma" = 1)
  )
  said <- utils::capture.output(print(check_model(model = other, data = d)))
  expect_true(all(c("hyperparameters: 3 (1 held)", "break-points: 2") %in% said))
  expect_output(print(f), "random(1 + x | id)", fixed = TRUE)
})

test_that("hidden states with estimated starting probabilities have a name for every coefficient", {
  skip_without_library()
  m <- laplace_model(
    response = count, distrib = hidden_markov_distrib(distrib = poisson_distrib(), states = 2, by = id, init = estimated_init()),
    formula = list(mu ~ 1)
  )
  f <- suppressWarnings(laplace(model = m, data = d))
  expect_setequal(
    names(coef(f, all = TRUE)),
    c("mu[1]:(Intercept)", "mu[2]:(Intercept)", "transition[1, 2]:(Intercept)", "transition[2, 1]:(Intercept)", "init[1]:(Intercept)")
  )
})

test_that("update() of a fit repeats the call with other arguments", {
  skip_without_library()
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x))
  f <- laplace(model = m, data = d)
  half <- d[1:100, ]
  expect_equal(coef(update(f, data = half)), coef(laplace(model = m, data = half)))
  g <- update(f, model = update(m, formula = list(sigma ~ 1 + x)))
  expect_identical(names(coef(g)), c("mu:(Intercept)", "mu:x", "sigma:(Intercept)", "sigma:x"))
  expect_error(update(f, dat = half), "Did you mean `data`?", fixed = TRUE)
  expect_error(update(f, half), "every argument needs its name", fixed = TRUE)
})

test_that("term_curve(): the curves and the linear part add up to the equation", {
  skip_without_library()
  m <- laplace_model(
    response = bent, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + sex + s(z, by = sex) + te(x2, x3))
  )
  d$x2 <- cos(seq_len(n))
  d$x3 <- sin(3 * seq_len(n))
  d$bent <- d$y + ifelse(d$sex == "F", 2, -2) * sin(2 * pi * d$z) + 2 * sin(2 * d$x2) * d$x3^2
  f <- laplace(model = m, data = d, outer_criterion = reml())
  at <- d[c(1:7, 90:97), ]
  one <- term_curve(f, term = "mu:s(z, by = sex)", newdata = at)
  two <- term_curve(f, term = "mu:te(x2, x3)", newdata = at)
  b <- coef(f)
  sum <- b[["mu:(Intercept)"]] + b[["mu:x"]] * at$x + b[["mu:sexM"]] * (at$sex == "M") + one$estimate + two$estimate
  expect_equal(sum, predict(f, newdata = at)$mu, tolerance = 1e-10)
  expect_equal((one$upper - one$lower) / one$se, rep(2 * qnorm(0.975), nrow(at)))

  all <- term_curve(f, n = 5)
  expect_identical(names(all), c("term", "z", "sex", "x2", "x3", "estimate", "se", "lower", "upper"))
  expect_identical(as.vector(table(all$term)), c(10L, 1600L))
  expect_equal(range(all$z, na.rm = TRUE), range(d$z))
  expect_true(all(is.na(all$sex[all$term == "mu:te(x2, x3)"])))
  # the level of a curve does not depend on the direction of its variable
  d$back <- 1 - d$z
  ends <- data.frame(z = c(0.001, 0.5, 0.999), back = c(0.999, 0.5, 0.001))
  se <- lapply(c("z", "back"), function(v) {
    m <- eval(bquote(laplace_model(response = wave, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + s(.(as.name(v)))))))
    term_curve(laplace(model = m, data = d, outer_criterion = reml()), newdata = ends)$se
  })
  expect_equal(se[[1L]], se[[2L]], tolerance = 1e-3)
  g <- laplace(model = laplace_model(response = wave, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + s(z))), data = d)
  # by ml() the intercept is on the criterion, and the curve has its interval all the same
  h <- term_curve(g, n = 3)
  r <- term_curve(laplace(model = g@data$model, data = d, outer_criterion = reml()), n = 3)
  expect_equal(h$se, r$se, tolerance = 0.1)
  expect_error(term_curve(f, term = "mu:x"), "must be the name of a curve", fixed = TRUE)
  expect_error(term_curve(f, term = "mu:s(z, by = sex)", newdata = at["z"]), "`sex`", fixed = TRUE)
})

test_that("a saved fit answers as before", {
  skip_without_library()
  m <- laplace_model(response = wave, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + s(z) + random(1 | id)))
  f <- laplace(model = m, data = d, outer_criterion = reml())
  file <- tempfile(fileext = ".rds")
  on.exit(unlink(file))
  saveRDS(f, file)
  g <- readRDS(file)
  every <- function(f) capture.output(
    print(f), print(summary(f)), print(coef(f)), print(vcov(f)), print(logLik(f)), print(fitted(f)), print(random_effects(f)),
    print(term_curve(f)), print(convergence(f)), print(predict(f, newdata = d[1:5, ]))
  )
  expect_identical(every(g), every(f))
  expect_identical(vcov(g, all = TRUE), vcov(f, all = TRUE))
  # once read back it can be saved again, with the same bytes
  h <- unserialize(serialize(g, NULL))
  expect_identical(as.vector(h@handle$fitted), as.vector(f@handle$fitted))
  expect_identical(coef(h), coef(f))
  h@handle$fitted <- replace(as.vector(f@handle$fitted), 100L, as.raw(255))
  expect_error(coef(h), class = "laplace_error_invalid_file")
})

test_that("keep_data = FALSE leaves the rows out", {
  skip_without_library()
  m <- laplace_model(response = wave, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + sex + s(z, by = sex) + random(1 | id)))
  f <- laplace(model = m, data = d, outer_criterion = reml())
  g <- laplace(model = m, data = d, outer_criterion = reml(), control = laplace_control(keep_data = FALSE))
  expect_true(all(lengths(g@data$columns) <= 2L))
  expect_identical(term_curve(g), term_curve(f))
  expect_identical(random_effects(g), random_effects(f))
  expect_identical(predict(g, newdata = d[1:9, ]), predict(f, newdata = d[1:9, ]))
  expect_identical(capture.output(print(g)), capture.output(print(f)))
  expect_error(predict(g, effects = zero_effects()), "Give them as `newdata`", fixed = TRUE)
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  expect_no_error(plot(g))
})

test_that("vcov() counts what the criterion estimated", {
  skip_without_library()
  m <- laplace_model(response = wave, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + s(z) + random(1 | id)))
  for (criterion in list(ml(), reml())) {
    f <- laplace(model = m, data = d, outer_criterion = criterion)
    s <- coef(f)
    expect_identical(rownames(vcov(f)), names(s))
    every <- vcov(f, all = TRUE)
    expect_equal(every[names(s), names(s)], vcov(f))
    long <- vcov(f, long = TRUE)
    k <- length(s)
    expect_identical(names(long), c("parameter_1", "parameter_2", "covariance"))
    expect_identical(nrow(long), k * (k + 1L) %/% 2L)
    expect_identical(long$parameter_1[seq_len(k)], long$parameter_2[seq_len(k)])
    expect_identical(long$covariance, vcov(f)[as.matrix(long[1:2])])
    expect_false(anyDuplicated(long[1:2]) > 0L)
    expect_true(min(eigen(every, symmetric = TRUE)$values) > 0)
    given <- vcov(f, all = TRUE, covariance = conditional_covariance())
    expect_true(all(diag(every)[rownames(given)] >= diag(given) * (1 - 1e-10)))
  }
})

test_that("plot() draws the curves and the effects, and gives their numbers", {
  skip_without_library()
  d$x2 <- cos(seq_len(n))
  d$x3 <- sin(3 * seq_len(n))
  d$bent <- d$y + ifelse(d$sex == "F", 2, -2) * sin(2 * pi * d$z) + 2 * sin(2 * d$x2) * d$x3^2
  m <- laplace_model(
    response = bent, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + sex + s(z, by = sex) + te(x2, x3) + random(1 | id))
  )
  f <- laplace(model = m, data = d, outer_criterion = reml())
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  p <- plot(f)
  expect_s3_class(p, "patchwork")
  curves <- term_curve(f)
  expect_identical(p[[1L]]$data, curves[curves$term == "mu:s(z, by = sex)", ])
  expect_s3_class(plot(f, what = curve_plot(term = "mu:s(z, by = sex)")), "ggplot")
  e <- plot(f, what = effects_plot(), level = 0.9)$data
  e <- e[order(as.integer(row.names(e))), ]
  expect_equal(e$upper - e$estimate, qnorm(0.95) * random_effects(f)$se)
  expect_error(plot(f, what = "curves"), "`what` must be", fixed = TRUE)
  g <- laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + random(1 | id))), data = d)
  expect_error(plot(g), "effects_plot()", fixed = TRUE)
})

test_that("confint() inverts the four tests", {
  skip_without_library()
  # a mean with its closed forms: the likelihood ratio of the mean of a Gaussian with an unknown variance
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1))
  f <- laplace(model = m, data = d)
  variance <- mean((d$y - mean(d$y))^2)
  bound <- qchisq(0.95, 1)
  lr <- confint(f, parm = "mu:(Intercept)", test = lr_test())
  expect_equal(lr$upper, mean(d$y) + sqrt(variance * expm1(bound / n)), tolerance = 1e-6)
  expect_equal(lr$lower + lr$upper, 2 * mean(d$y), tolerance = 1e-6)
  score <- confint(f, parm = "mu:(Intercept)", test = score_test())
  # with the observed information of the mean and of the variance
  expect_equal(score$upper, mean(d$y) + sqrt(variance * bound / (n + bound)), tolerance = 1e-6)
  wald <- confint(f)
  expect_identical(names(wald), c("parameter", "estimate", "piece", "lower", "upper", "state"))
  expect_identical(wald$parameter, names(coef(f)))
  expect_equal(wald$upper, unname(coef(f) + qnorm(0.975) * sqrt(diag(vcov(f)))), tolerance = 1e-8)

  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + sex + random(1 | id)))
  f <- laplace(model = m, data = d, outer_criterion = reml())
  every <- confint(f, level = 0.9)
  expect_identical(every$parameter, c(names(coef(f)), "mu:random(1 | id):sigma"))
  s <- summary(f, level = 0.9)
  expect_equal(every$lower, c(s@coefficients$lower, s@hyperparameters$lower), tolerance = 1e-8)
  expect_equal(every$upper, c(s@coefficients$upper, s@hyperparameters$upper), tolerance = 1e-8)
  t <- confint(f, test = wald_test(df = satterthwaite_df()))
  expect_identical(t$parameter, c("mu:(Intercept)", "mu:x", "mu:sexM"))
  expect_true(all(t$upper > confint(f, test = wald_test(covariance = conditional_covariance()))$upper[1:3]))
  l <- laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + lasso(x, lambda = 0.1))), data = d)
  expect_identical(confint(l)$parameter, c("mu:(Intercept)", "sigma:(Intercept)"))
  expect_identical(confint(l, parm = "mu:lasso(x):x")$state, "found")
  expect_error(confint(f, parm = "mu:z"), "no estimate `mu:z`", fixed = TRUE, class = "laplace_error_unknown_name")
  expect_error(confint(f, parm = "sigma:(Intercept)", test = wald_test(df = satterthwaite_df())), "is not one of them", fixed = TRUE)
  expect_error(confint(laplace(model = m, data = d), test = wald_test(df = satterthwaite_df())), "reml()", fixed = TRUE)
  g <- laplace(model = m, data = d, control = laplace_control(keep_data = FALSE))
  expect_error(confint(g, test = lr_test()), "keep_data = FALSE", fixed = TRUE)
  expect_error(wald_test(covariance = full_covariance(), df = satterthwaite_df()), "conditional_covariance()", fixed = TRUE)
})

test_that("the link of a standard deviation, a known precision and a range with one end", {
  skip_without_library()
  set.seed(1)
  d <- data.frame(g = gl(40, 8), x = rnorm(320), z = runif(320))
  d$y <- 1 + d$x + sin(6 * d$z) + rnorm(40)[d$g] + rnorm(320)
  fitted <- function(formula) laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(formula)), data = d)
  # another link moves the interval of the standard deviation, not the fit
  f <- fitted(mu ~ 1 + x + random(1 | g))
  s <- fitted(mu ~ 1 + x + random(1 | g, distrib = gaussian1_distrib(link_sigma = softplus_link())))
  expect_equal(as.numeric(logLik(s)), as.numeric(logLik(f)), tolerance = 1e-9)
  a <- confint(f, parm = "mu:random(1 | g):sigma")
  b <- confint(s, parm = "mu:random(1 | g):sigma")
  expect_equal(b$estimate, a$estimate, tolerance = 1e-5)
  expect_lt(b$upper, a$upper - 0.01)
  expect_error(
    fitted(mu ~ 1 + random(1 | g, distrib = gaussian1_distrib(link_sigma = inverse_link()))),
    "does not go from minus infinity to infinity", fixed = TRUE
  )
  # effects with a known precision Q / sigma^2, against the density of the response written out
  Q <- diag(40) * 2 + 0.3
  dimnames(Q) <- list(levels(d$g), levels(d$g))
  k <- fitted(mu ~ 1 + x + penalized(0 + g, distrib = mvgaussian2_distrib(precision = known_matrix(matrix = Q))))
  V <- stats::model.matrix(~ 0 + g, d) %*% solve(Q, t(stats::model.matrix(~ 0 + g, d))) / summary(k)@hyperparameters$estimate
  R <- chol(V + diag(exp(2 * coef(k)[["sigma:(Intercept)"]]), 320))
  res <- backsolve(R, d$y - coef(k)[["mu:(Intercept)"]] - coef(k)[["mu:x"]] * d$x, transpose = TRUE)
  expect_equal(as.numeric(logLik(k)), -sum(log(diag(R))) - sum(res^2) / 2 - 160 * log(2 * pi), tolerance = 1e-8)
  # the end that is not given comes from the data
  low <- min(d$z)
  one <- eval(bquote(fitted(mu ~ 1 + s(z, smoother = pspline_smooth(k = 12, lower = .(low))))))
  expect_equal(coef(one), coef(fitted(mu ~ 1 + s(z, smoother = pspline_smooth(k = 12)))), tolerance = 1e-6)
})

test_that("a model with a break-point", {
  skip_without_library()
  set.seed(3)
  e <- data.frame(id = gl(15, 12), t = rep(seq(0, 1, length.out = 12), 15))
  e$`my t` <- e$t
  psi <- 0.5 + stats::rnorm(15, sd = 0.06)[e$id]
  e$y <- 1 + e$t + 3 * pmax(e$t - psi, 0) + stats::rnorm(15, sd = 0.3)[e$id] + stats::rnorm(180, sd = 0.1)
  model <- function(formula, ...) laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(formula), ...)
  m <- model(mu ~ 1 + random(1 | id) + seg(t, npsi = 1, linear = TRUE, subformulas = list(psi[1] ~ 1 + random(1 | id))))
  f <- laplace(model = m, data = e)
  b <- coef(f)
  expect_identical(names(b), c(
    "mu:(Intercept)", "mu:t", "mu:seg(t):psi[1]:(Intercept)", "mu:seg(t):gamma[1]:(Intercept)", "sigma:(Intercept)"
  ))
  # the slope written in the formula is the same model
  g <- laplace(model = model(mu ~ 1 + t + random(1 | id) + seg(t, linear = FALSE, subformulas = list(psi[1] ~ 1 + random(1 | id)))), data = e)
  expect_equal(coef(g), b, tolerance = 1e-8)
  expect_equal(as.numeric(logLik(g)), as.numeric(logLik(f)), tolerance = 1e-10)
  g <- laplace(model = update(m, fixed = c("mu:t" = 1)), data = e)
  expect_identical(coef(g)[["mu:t"]], 1)
  expect_no_match(paste(utils::capture.output(print(m)), collapse = " "), "1 + t + ", fixed = TRUE)
  expect_match(paste(utils::capture.output(print(f)), collapse = " "), "psi[1]", fixed = TRUE)
  s <- summary(f)
  expect_equal(unname(s@coefficients$estimate[1:2]), unname(b[1:2]))
  # the intervals: of the likelihood ratio for the position, whose ends lose 3.84 / 2 of log-likelihood
  i <- confint(f)
  wald <- confint(f, test = wald_test())
  expect_identical(i$parameter[1:5], names(b))
  expect_equal(wald$lower, c(s@coefficients$lower, s@hyperparameters$lower), tolerance = 1e-10)
  expect_equal(wald$upper, c(s@coefficients$upper, s@hyperparameters$upper), tolerance = 1e-10)
  expect_equal(i[-3L, ], wald[-3L, ])
  by_ratio <- confint(f, test = lr_test())
  expect_equal(by_ratio[3L, ], i[3L, ])
  expect_true(all(by_ratio$lower < i$estimate & by_ratio$upper > i$estimate, na.rm = TRUE))
  for (end in c(i$lower[3L], i$upper[3L])) {
    held <- laplace(model = update(m, fixed = c("mu:seg(t):psi[1]:(Intercept)" = end)), data = e)
    expect_equal(2 * as.numeric(logLik(f) - logLik(held)), stats::qchisq(0.95, 1), tolerance = 1e-3)
  }
  narrow <- confint(f, level = 0.9)[3L, ]
  held <- laplace(model = update(m, fixed = c("mu:seg(t):psi[1]:(Intercept)" = narrow$upper)), data = e)
  expect_equal(2 * as.numeric(logLik(f) - logLik(held)), stats::qchisq(0.9, 1), tolerance = 1e-3)
  expect_equal(confint(f, test = wald_test(covariance = conditional_covariance())), wald)
  expect_error(confint(f, test = wald_test(df = satterthwaite_df())), "is not available for a model whose break-points", fixed = TRUE)
  expect_error(profile(f, parameter = names(b)[1L]), "`confint()` gives the intervals", fixed = TRUE)
  restricted <- laplace(model = m, data = e, outer_criterion = reml())
  score <- confint(restricted, test = score_test())
  expect_identical(score$state[score$parameter == "sigma:(Intercept)"], "only a Wald interval")
  expect_true(all(is.finite(score$lower[1:2])))
  f <- laplace(model = model(mu ~ 1 + seg(`my t`, subformulas = list(psi[1] ~ 1 + random(1 | id)))), data = e)
  expect_true("mu:`my t`" %in% names(coef(f)))
})

test_that("fits that ended in another way are saved too", {
  skip_without_library()
  set.seed(3)
  e <- data.frame(id = gl(15, 12), t = rep(seq(0, 1, length.out = 12), 15))
  e$X <- matrix(stats::rnorm(180 * 4), 180)
  e$y <- 1 + e$t + 3 * pmax(e$t - 0.5, 0) + e$X[, 1] + stats::rnorm(180, sd = 0.1)
  model <- function(formula) laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(formula))
  fits <- list(
    laplace(model = model(mu ~ 1 + seg(t, subformulas = list(psi[1] ~ 1 + random(1 | id)))), data = e),
    laplace(model = model(mu ~ 1 + group_lasso(X, groups = c(1, 1, 2, 2))), data = e, sparse_criterion = cv(nfolds = 3), seed = 1),
    suppressWarnings(laplace(model = model(mu ~ 1 + s(t)), data = e, control = laplace_control(max_iterations = 1)))
  )
  expect_false(convergence(fits[[3L]])@state == "converged")
  for (f in fits) {
    g <- unserialize(serialize(f, NULL))
    expect_identical(coef(g), coef(f))
    expect_identical(convergence(g), convergence(f))
  }
})

test_that("after reml() only fits with the same free part are compared", {
  skip_without_library()
  fit <- function(formula, criterion = reml()) {
    laplace(model = laplace_model(response = wave, distrib = gaussian1_distrib(), formula = list(formula)), data = d, outer_criterion = criterion)
  }
  one <- fit(mu ~ 1 + s(z))
  expect_identical(nrow(AIC(one, fit(mu ~ 1 + s(z) + random(1 | id)))), 2L)
  for (other in list(mu ~ 1 + s(x), mu ~ 1 + s(z, smoother = bspline_smooth(k = 20)), mu ~ 1 + s(z) + s(x))) {
    expect_error(AIC(one, fit(other)), "different smooths", fixed = TRUE, class = "laplace_error_not_applicable")
  }
  expect_identical(nrow(AIC(fit(mu ~ 1 + s(z), ml()), fit(mu ~ 1 + s(x), ml()))), 2L)
})

test_that("profile() follows the likelihood", {
  skip_without_library()
  f <- laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1)), data = d)
  g <- laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + random(1 | id))), data = d)
  p <- profile(g, parameter = "mu:(Intercept)", points = 9)
  expect_equal(max(p@points$log_likelihood), as.numeric(logLik(g)), tolerance = 1e-8)
  expect_equal(p@interval, confint(g, parm = "mu:(Intercept)", test = lr_test()), tolerance = 1e-5)
  # each value is a fit with the coefficient held
  value <- p@points$value[2L]
  held <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + random(1 | id)), fixed = c("mu:(Intercept)" = value))
  expect_equal(as.numeric(logLik(laplace(model = held, data = d))), p@points$log_likelihood[2L], tolerance = 1e-7)
  expect_equal(p@points$signed_root^2 / 2, as.numeric(logLik(g)) - p@points$log_likelihood, tolerance = 1e-6)
  expect_output(print(p), "Likelihood ratio interval, level 0.95", fixed = TRUE)
  r <- laplace(model = g@model, data = d, outer_criterion = reml())
  expect_error(profile(r, parameter = "mu:(Intercept)"), "outer_criterion = ml()", fixed = TRUE, class = "laplace_error_not_applicable")
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  expect_identical(plot(p)$data, p@points)
})

test_that("prediction_plot() draws predict()", {
  skip_without_library()
  m <- laplace_model(
    response = wave, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + sex * x + s(z) + random(1 | id), sigma ~ 1 + poly(x, 2))
  )
  f <- laplace(model = m, data = d)
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  t <- plot(f, what = prediction_plot(over = "z", at = list(sex = c("F", "M"))))$data
  t <- t[t$parameter == "mu", ]
  expect_identical(nrow(t), 200L)
  expect_identical(unique(t$x), sort(d$x)[100L])
  expect_equal(t$value, predict(f, newdata = t[c("z", "sex", "x", "id")], effects = zero_effects())$mu)
  t <- plot(f, what = prediction_plot(over = "id", parameters = parameter_values(names = "mu")))$data
  expect_equal(t$value, predict(f, newdata = t[c("z", "sex", "x", "id")])$mu)
  expect_identical(nrow(t), 20L)
  t <- plot(f, what = prediction_plot(over = "sex"))$data
  expect_identical(as.character(t$sex), c("F", "M", "F", "M"))
  expect_error(plot(f, what = prediction_plot(over = "y")), "has no variable `y`", fixed = TRUE)
})

test_that("one level of a factor can be shared", {
  skip_without_library()
  set.seed(4)
  e <- data.frame(x = stats::rnorm(200), g = gl(3, 1, 200, c("A", "B", "C")))
  b <- e$g == "B"
  c <- e$g == "C"
  e$y <- stats::rnorm(200, 1 + 0.4 * b, exp(0.4 * b + 0.2 * e$x))
  # the largest value of the log-likelihood, with the same number in the two places
  largest <- function(n, mu, log_sigma) {
    nll <- function(p) -sum(stats::dnorm(e$y, mu(p), exp(log_sigma(p)), log = TRUE))
    stats::optim(rep(0, n), nll, method = "BFGS", control = list(reltol = 1e-14))
  }
  fit <- function(formula, shared, ...) {
    m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = formula, shared = list(shared), ...)
    laplace(model = m, data = e)
  }
  both <- largest(5, function(p) p[1] + p[2] * b + p[3] * c, function(p) p[4] + p[2] * b + p[5] * c)
  for (pair in list(c("mu:gB", "sigma:gB"), c("sigma:gB", "mu:gB"))) {
    f <- fit(list(mu ~ 1 + g, sigma ~ 1 + g), pair)
    expect_equal(as.numeric(logLik(f)), -both$value, tolerance = 1e-9)
    expect_equal(unname(coef(f)), both$par, tolerance = 1e-4)
    expect_identical(names(coef(f)), c("mu:(Intercept)", "mu:gB", "mu:gC", "sigma:(Intercept)", "sigma:gC"))
  }
  # a level with a number, in either order, and a level with the constant
  one <- largest(4, function(p) p[1] + p[2] * b + p[3] * c, function(p) p[4] + p[2] * e$x)
  expect_equal(as.numeric(logLik(fit(list(mu ~ 1 + g, sigma ~ 1 + x), c("mu:gB", "sigma:x")))), -one$value, tolerance = 1e-9)
  one <- largest(4, function(p) p[1] + p[2] * e$x, function(p) p[3] + p[2] * b + p[4] * c)
  expect_equal(as.numeric(logLik(fit(list(mu ~ 1 + x, sigma ~ 1 + g), c("mu:x", "sigma:gB")))), -one$value, tolerance = 1e-9)
  one <- largest(3, function(p) p[1], function(p) p[2] + p[1] * b + p[3] * c)
  expect_equal(as.numeric(logLik(fit(list(mu ~ 1, sigma ~ 1 + g), c("mu:(Intercept)", "sigma:gB")))), -one$value, tolerance = 1e-9)
  # held in both places
  f <- fit(list(mu ~ 1 + g, sigma ~ 1 + g), c("mu:gB", "sigma:gB"), fixed = c("mu:gB" = 0.4))
  one <- largest(4, function(p) p[1] + 0.4 * b + p[2] * c, function(p) p[3] + 0.4 * b + p[4] * c)
  expect_equal(as.numeric(logLik(f)), -one$value, tolerance = 1e-9)
})

test_that("penalty_path() gives the fits along the path", {
  skip_without_library()
  set.seed(5)
  e <- data.frame(z = stats::rnorm(120))
  e$X <- matrix(stats::rnorm(600), 120, dimnames = list(NULL, paste0("v", 1:5)))
  e$y <- drop(e$X[, 1:2] %*% c(1, -0.5)) + e$z + stats::rnorm(120)
  model <- function(formula, ...) laplace_model(response = y, distrib = gaussian1_distrib(), formula = formula, ...)
  f <- laplace(model = model(list(mu ~ 1 + z + lasso(X))), data = e, sparse_criterion = cv(nfolds = 5), seed = 1)
  path <- penalty_path(f)
  p <- path@points
  expect_identical(names(p), c("mu:lasso(X):lambda", "chosen", "cv", "se", "nonzero", "log_likelihood", "state"))
  expect_identical(which(p$chosen), which.min(p$cv))
  expect_true(!is.unsorted(rev(p[[1L]])) && p$nonzero[1L] == 0)
  b <- path@coefficients[path@coefficients$point == which(p$chosen), ]
  expect_equal(b$estimate, unname(coef(f)[b$name]), tolerance = 1e-6)
  # a point of the path is a fit with that strength; the two searches stop within 4e-6 of each other
  held <- laplace(model = model(list(mu ~ 1 + z + lasso(X)), fixed = c("mu:lasso(X):lambda" = p[[1L]][4L])), data = e)
  expect_equal(path@coefficients$estimate[path@coefficients$point == 4L], unname(coef(held)[b$name]), tolerance = 1e-5)
  expect_output(print(path), "chosen by cv()", fixed = TRUE)
  expect_error(penalty_path(held), "no term that chooses its penalty on a path", fixed = TRUE, class = "laplace_error_not_applicable")
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  expect_identical(nrow(plot(path)$data), 0L + nrow(path@coefficients))
  # two strengths: one moves, the other is the one that was chosen
  f <- laplace(model = model(list(mu ~ 1 + lasso(X), sigma ~ 1 + lasso(z))), data = e, sparse_criterion = cv(nfolds = 3), seed = 1)
  path <- penalty_path(f)
  t <- plot(path, along = "sigma:lasso(z):lambda")$data
  own <- path@points[["mu:lasso(X):lambda"]] == path@points[["mu:lasso(X):lambda"]][path@points$chosen]
  expect_setequal(t$at, path@points[["sigma:lasso(z):lambda"]][own])
  expect_error(plot(path, along = "lambda"), "must be one of", fixed = TRUE)
})

test_that("a distrib that cannot be used says so without the words of the library", {
  skip_without_library()
  d <- data.frame(y = exp(sin(1:20)), x = 1:20)
  m <- laplace_model(response = box_cox_response(y), distrib = gamma1_distrib(), formula = list(mu ~ 1 + x))
  e <- error_of(laplace(model = m, data = d))
  expect_identical(conditionMessage(e), paste0(
    "`laplace()`: `gamma1_distrib()` cannot be used with `box_cox_response()` or `yeo_johnson_response()` in this version of the package.\n",
    "  The transform of a response can be negative, and this distrib has no negative values. Here you can use `gaussian1_distrib()`. ",
    "`available_distribs()` lists what each distrib can be used for."
  ))
  # with a smooth and an effect of the groups, the exponent of exp of a Gaussian is near 0
  set.seed(1)
  b <- data.frame(x = stats::runif(300), g = gl(15, 20))
  b$y <- exp(2 + sin(5 * b$x) + stats::rnorm(15, sd = 0.5)[b$g] + stats::rnorm(300, sd = 0.5))
  for (by in list(ml(), reml())) {
    m <- laplace_model(response = box_cox_response(y), distrib = gaussian1_distrib(), formula = list(mu ~ s(x) + random(1 | g)))
    f <- laplace(model = m, data = b, outer_criterion = by)
    expect_identical(convergence(f)@state, "converged")
    expect_lt(abs(coef(f)[["exponent:(Intercept)"]]), 0.1)
  }
  m <- laplace_model(response = box_cox_response(y), distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x))
  expect_error(laplace(model = m, data = transform(d, y = y - 1)), "exists only for numbers above 0.\n  Use `yeo_johnson_response()`", fixed = TRUE)
  expect_identical(convergence(laplace(model = m, data = d))@reason, "The likelihood has its maximum at the estimates.")
})

test_that("effects of two equations are joined by their block alone, and laws with held parameters print", {
  skip_without_library()
  set.seed(16)
  e <- data.frame(x = runif(600), g = gl(30, 20))
  u <- rnorm(30, sd = 0.5)
  e$y <- rnorm(600, 1 + 2 * e$x + u[e$g], exp(-1 + (0.6 * u + rnorm(30, sd = 0.3))[e$g]))
  m <- laplace_model(
    response = y, distrib = gaussian1_distrib(),
    formula = list(mu ~ 1 + x + random(1 | g, block = "u"), sigma ~ 1 + random(1 | g, block = "u"))
  )
  f <- laplace(model = m, data = e)
  v <- laplace(model = update(m, blocks = joint_random(block = "u", distrib = mvgaussian1_distrib(correlation = unstructured_matrix()))), data = e)
  expect_equal(coef(f), coef(v))
  expect_equal(summary(f)@hyperparameters$estimate, summary(v)@hyperparameters$estimate)
  expect_true(all(c("mu:random(1 | g):sigma", "sigma:random(1 | g):sigma", "u:correlation") %in% confint(f)$parameter))
  held <- laplace(
    model = laplace_model(
      response = y, distrib = gaussian1_distrib(),
      formula = list(mu ~ 1 + x + random(1 | g, distrib = fixed_distrib(distrib = student_t1_distrib(), values = c(nu = 5))))
    ),
    data = e
  )
  expect_identical(summary(held)@hyperparameters$name, "mu:random(1 | g):sigma")
  e$X <- matrix(rnorm(2400), 600, dimnames = list(NULL, letters[1:4]))
  joined <- laplace(
    model = laplace_model(
      response = y, distrib = gaussian1_distrib(),
      formula = list(mu ~ 1 + penalized(X, block = "b"), sigma ~ 1 + penalized(X, block = "b")),
      blocks = joint_penalized(block = "b", distrib = mvgaussian1_distrib(correlation = unstructured_matrix()), hyper = c("sd[sigma]" = 0.2))
    ),
    data = e
  )
  h <- summary(joined)@hyperparameters
  expect_identical(h$name, c("b:sd[mu]", "b:sd[sigma]", "b:correlation"))
  expect_equal(h$estimate[2L], 0.2)
})

test_that("summary() gives the correlations of three effects two by two", {
  skip_without_library()
  set.seed(16)
  e <- data.frame(x = runif(900), g = gl(45, 20))
  u <- rnorm(45, sd = 0.5)
  v <- 0.5 * u + rnorm(45, sd = 0.4)
  w <- 0.6 * u + rnorm(45, sd = 0.3)
  e$y <- rnorm(900, 1 + 2 * e$x + u[e$g] + v[e$g] * e$x, exp(-1 + w[e$g]))
  m <- laplace_model(
    response = y, distrib = gaussian1_distrib(),
    formula = list(mu ~ 1 + x + random(1 + x | g, block = "u"), sigma ~ 1 + random(1 | g, block = "u"))
  )
  s <- summary(laplace(model = m, data = e), level = 0.9)
  at <- match("correlations of the effects of `u`", s@lines)
  shown <- utils::read.table(text = gsub(", ", ",", s@lines[at + 2:4], fixed = TRUE))
  expect_identical(shown$V1, c("mu:(Intercept),mu:x", "mu:(Intercept),sigma:(Intercept)", "mu:x,sigma:(Intercept)"))
  h <- s@hyperparameters[match(paste0("u:correlation[", 1:3, "]"), s@hyperparameters$name), ]
  r <- tanh(h$estimate)
  # the last one from the partial correlation given the first effect
  expect_equal(shown$V2, c(r[1:2], r[3] * sqrt((1 - r[1]^2) * (1 - r[2]^2)) + r[1] * r[2]), tolerance = 1e-3)
  expect_equal(shown$V3[1:2], h$se[1:2] * (1 - r[1:2]^2), tolerance = 1e-3)
  expect_equal(shown$V4[1:2], tanh(h$estimate - qnorm(0.95) * h$se)[1:2], tolerance = 1e-3)
  expect_equal(shown$V5[1:2], tanh(h$estimate + qnorm(0.95) * h$se)[1:2], tolerance = 1e-3)
})

test_that("one curve read at two variables has one smoothing parameter and a table for each variable", {
  skip_without_library()
  set.seed(1)
  d <- data.frame(x = runif(200), z = runif(200))
  d$y <- sin(6 * d$x) + rnorm(200, 0, exp(-1 + 0.5 * sin(6 * d$z)))
  m <- laplace_model(
    response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + s(x), sigma ~ 1 + s(z)),
    shared = list(c("mu:s(x)", "sigma:s(z)"))
  )
  f <- laplace(model = m, data = d)
  expect_identical(nrow(summary(f)@hyperparameters), 1L)
  at <- c(0.2, 0.7)
  first <- term_curve(f, term = "mu:s(x)", newdata = data.frame(x = at))
  second <- term_curve(f, term = "sigma:s(z)", newdata = data.frame(z = at))
  expect_equal(first$estimate, second$estimate)
  p <- predict(f, newdata = data.frame(x = at, z = at), what = parameter_values())
  expect_equal(diff(log(p$sigma)), diff(second$estimate))
  expect_equal(diff(p$mu), diff(first$estimate))
})

test_that("the effects of a group can have a multivariate Student t distribution", {
  skip_without_library()
  set.seed(2)
  g <- rep(1:30, each = 6)
  b <- matrix(rnorm(60), 30) / sqrt(rchisq(30, 5) / 5)
  d <- data.frame(id = factor(g), x = rep(0:5 / 5, 30))
  d$y <- 1 + 2 * d$x + b[g, 1] + b[g, 2] * d$x + rnorm(180, 0, 0.3)
  of <- function(...) {
    laplace_model(
      response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + random(1 + x | id, block = "u")),
      blocks = joint_random(block = "u", ...)
    )
  }
  t <- laplace(model = of(distrib = mvstudent_t1_distrib()), data = d)
  expect_true("nu" %in% sub("^.*:", "", confint(t)$parameter))
  almost <- laplace(model = of(distrib = mvstudent_t1_distrib(), hyper = c(nu = 1e8)), data = d)
  gaussian <- laplace(model = of(distrib = mvgaussian1_distrib()), data = d)
  expect_equal(as.numeric(logLik(almost)), as.numeric(logLik(gaussian)), tolerance = 1e-6)
  expect_equal(coef(almost), coef(gaussian), tolerance = 1e-5)
  # with Gaussian effects nu goes to infinity, and the fit says which estimate it is
  d$y <- 1 + 2 * d$x + rnorm(30)[g] + rnorm(180, 0, 0.3) + stats::qnorm((1:30 - 0.5) / 30)[g] * d$x
  end <- convergence(laplace(model = of(distrib = mvstudent_t1_distrib()), data = d))
  if (end@state == "boundary") expect_match(end@reason, "`u:nu`", fixed = TRUE)
})
