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
    "gaussian1 distrib", "rows: 200", paste0("coefficients: ", 12 + 2 * levels, " (4 estimated with the hyperparameters)"), "  without a penalty: 3", "  of smooths: 9",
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
  p <- plot(f, what = curve_plot())
  expect_s3_class(p, "patchwork")
  curves <- term_curve(f)
  curves <- curves[curves$term == "mu:s(z, by = sex)", ]
  # the curve of a level goes from its smallest to its largest value
  seen <- lapply(split(d$z, d$sex), range)[as.character(curves$sex)]
  curves <- curves[curves$z >= vapply(seen, min, 1) & curves$z <= vapply(seen, max, 1), ]
  expect_equal(p[[1L]]$data[c("z", "sex", "estimate", "se")], curves[c("z", "sex", "estimate", "se")], ignore_attr = TRUE)
  expect_s3_class(plot(f, what = curve_plot(term = "mu:s(z, by = sex)")), "ggplot")
  e <- plot(f, what = random_effects_plot(), level = 0.9)$data
  e <- e[order(as.integer(row.names(e))), ]
  expect_equal(e$upper - e$estimate, qnorm(0.95) * random_effects(f)$se)
  expect_error(plot(f, what = "curves"), "`what` must be", fixed = TRUE)
  g <- laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + random(1 | id))), data = d)
  expect_error(plot(g, what = curve_plot()), "random_effects_plot()", fixed = TRUE)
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
  expect_equal(i[-3L, ], wald[-3L, ], ignore_attr = TRUE)
  by_ratio <- confint(f, test = lr_test())
  expect_equal(by_ratio[3L, ], i[3L, ], ignore_attr = TRUE)
  expect_true(all(by_ratio$lower < i$estimate & by_ratio$upper > i$estimate, na.rm = TRUE))
  for (end in c(i$lower[3L], i$upper[3L])) {
    held <- laplace(model = update(m, fixed = c("mu:seg(t):psi[1]:(Intercept)" = end)), data = e)
    expect_equal(2 * as.numeric(logLik(f) - logLik(held)), stats::qchisq(0.95, 1), tolerance = 1e-3)
  }
  narrow <- confint(f, level = 0.9)[3L, ]
  held <- laplace(model = update(m, fixed = c("mu:seg(t):psi[1]:(Intercept)" = narrow$upper)), data = e)
  expect_equal(2 * as.numeric(logLik(f) - logLik(held)), stats::qchisq(0.9, 1), tolerance = 1e-3)
  expect_equal(confint(f, test = wald_test(covariance = conditional_covariance())), wald, ignore_attr = TRUE)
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
  expect_equal(p@interval, confint(g, parm = "mu:(Intercept)", test = lr_test()), tolerance = 1e-5, ignore_attr = TRUE)
  # each value is a fit with the coefficient held
  value <- p@points$value[2L]
  held <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + random(1 | id)), fixed = c("mu:(Intercept)" = value))
  expect_equal(as.numeric(logLik(laplace(model = held, data = d))), p@points$log_likelihood[2L], tolerance = 1e-7)
  expect_equal(p@points$signed_root^2 / 2, as.numeric(logLik(g)) - p@points$log_likelihood, tolerance = 1e-6)
  expect_output(print(p), "95% confidence interval, likelihood ratio", fixed = TRUE)
  r <- laplace(model = g@model, data = d, outer_criterion = reml())
  expect_error(profile(r, parameter = "mu:(Intercept)"), "outer_criterion = ml()", fixed = TRUE, class = "laplace_error_not_applicable")
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  # the curve goes through the points, and the bar is the interval
  drawn <- plot(p)
  expect_equal(stats::approx(drawn$data$x, drawn$data$y, p@points$value)$y, p@points$log_likelihood - max(p@points$log_likelihood), tolerance = 1e-2)
  bar <- ggplot2::layer_data(drawn, 2L)
  expect_equal(c(bar$x, bar$xend, bar$y), c(p@interval$lower, p@interval$upper, -stats::qchisq(p@level, 1) / 2))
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
  # the 100 values of the axis, for each sex those inside its own range
  axis <- seq(min(d$z), max(d$z), length.out = 100L)
  inside <- function(sex) sum(axis >= min(d$z[d$sex == sex]) & axis <= max(d$z[d$sex == sex]))
  expect_identical(as.vector(table(t$sex)), c(inside("F"), inside("M")))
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
  close <- laplace_control(inner_tolerance = 1e-10)
  f <- laplace(model = model(list(mu ~ 1 + z + lasso(X))), data = e, sparse_criterion = cv(nfolds = 5), seed = 1, control = close)
  path <- penalty_path(f)
  p <- path@points
  expect_identical(names(p), c("mu:lasso(X):lambda", "chosen", "cv", "se", "nonzero", "log_likelihood", "state"))
  expect_identical(which(p$chosen), which.min(p$cv))
  expect_true(!is.unsorted(rev(p[[1L]])) && p$nonzero[1L] == 0)
  b <- path@coefficients[path@coefficients$point == which(p$chosen), ]
  expect_equal(b$estimate, unname(coef(f)[b$name]), tolerance = 1e-6)
  # a point of the path is a fit with that strength
  held <- laplace(model = model(list(mu ~ 1 + z + lasso(X)), fixed = c("mu:lasso(X):lambda" = p[[1L]][4L])), data = e, control = close)
  expect_equal(path@coefficients$estimate[path@coefficients$point == 4L], unname(coef(held)[b$name]), tolerance = 1e-6)
  expect_output(print(path), "chosen by cv()", fixed = TRUE)
  expect_match(utils::capture.output(print(path)), "^  cv +[0-9.]+ \\(se [0-9.]+\\)$", all = FALSE)
  expect_error(penalty_path(held), "no term that chooses its penalty on a path", fixed = TRUE, class = "laplace_error_not_applicable")
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  expect_identical(nrow(plot(path)[[1L]]$data), 0L + nrow(path@coefficients))
  # two strengths: one moves, the other is the one that was chosen
  f <- laplace(model = model(list(mu ~ 1 + lasso(X), sigma ~ 1 + lasso(z))), data = e, sparse_criterion = cv(nfolds = 3), seed = 1)
  path <- penalty_path(f)
  t <- plot(path, along = "sigma:lasso(z):lambda")[[1L]]$data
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
  expect_true(all(c("mu:random(1 | g):sigma", "sigma:random(1 | g):sigma", "u:cor[mu:(Intercept), sigma:(Intercept)]") %in% confint(f)$parameter))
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
  expect_identical(h$name, c("b:sd[mu]", "b:sd[sigma]", "b:cor[mu, sigma]"))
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
  f <- laplace(model = m, data = e)
  s <- summary(f, level = 0.9)
  names <- paste0("u:cor[", c("mu:(Intercept), mu:x", "mu:(Intercept), sigma:(Intercept)", "mu:x, sigma:(Intercept)"), "]")
  h <- s@hyperparameters[match(names, s@hyperparameters$name), ]
  free <- ask_fit(f, "hyperparameters")$hyperparameters
  free <- free[startsWith(free$name, "correlation["), ]
  r <- tanh(free$estimate)
  # the last one from the partial correlation given the first effect
  expect_equal(h$estimate, c(r[1:2], r[3] * sqrt((1 - r[1]^2) * (1 - r[2]^2)) + r[1] * r[2]), tolerance = 1e-10)
  expect_equal(h$se[1:2], free$standard_error[1:2] * (1 - r[1:2]^2), tolerance = 1e-8)
  expect_equal(h$lower[1:2], tanh(free$estimate - qnorm(0.95) * free$standard_error)[1:2], tolerance = 1e-8)
  expect_true(all(h$lower < h$estimate & h$estimate < h$upper))
  # the degrees of freedom of each column of the effects add up to those of the block
  edf <- effective_degrees(f)
  t <- ask_fit(f, "degrees_of_freedom")$degrees_of_freedom
  own <- edf[f@names$effects$u$paths]
  expect_equal(sum(own), t$degrees_of_freedom[t$term == "u"], tolerance = 1e-6)
  expect_true(all(own > 0 & own < nlevels(factor(e$g))))
  expect_true(any(grepl("in block `u`, edf ", s@lines, fixed = TRUE)))
  expect_true(ruled("random effects of `g` (block `u`), gaussian copula") %in% s@lines)
  # the same numbers in confint(), and as starting values
  expect_equal(confint(f, parm = names, level = 0.9)[c("estimate", "lower", "upper")], h[c("estimate", "lower", "upper")], ignore_attr = TRUE)
  expect_equal(free_correlations(h$estimate), free$estimate, tolerance = 1e-8)
  again <- laplace(model = m, data = e, start = stats::setNames(h$estimate, names))
  expect_equal(as.numeric(logLik(again)), as.numeric(logLik(f)), tolerance = 1e-8)
  expect_error(laplace(model = m, data = e, start = stats::setNames(h$estimate[1L], names[1L])), class = "laplace_error_missing_statement")
  expect_error(laplace(model = m, data = e, start = stats::setNames(c(0.9, 0.9, -0.9), names)), class = "laplace_error_invalid_value")
  # a pair with the first effect has the tests and the profile of the library, the others have none
  by_ratio <- confint(f, parm = names, test = lr_test())
  expect_identical(by_ratio$state, c("found", "found", "only a Wald interval"))
  expect_equal(profile(f, parameter = names[1L], points = 5)@interval$lower, by_ratio$lower[1L], tolerance = 1e-4)
  expect_error(profile(f, parameter = names[3L]), class = "laplace_error_not_applicable")
})

test_that("convergence() names the estimates at the end of their domain, and summary() has only their values", {
  skip_without_library()
  set.seed(1)
  e <- data.frame(x = stats::runif(200), g = factor(rep(1:20, 10)))
  e$y <- e$x + stats::rnorm(200)
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + s(x) + random(1 | g)))
  f <- laplace(model = m, data = e)
  expect_identical(convergence(f)@reason, "Boundary estimates: `mu:s(x):lambda`; `mu:random(1 | g):sigma`.")
  expect_identical(convergence(f)@estimates$name, c("mu:s(x):lambda", "mu:random(1 | g):sigma"))
  # a search that ends at the limit of its steps, and coefficients that the data do not determine
  short <- suppressWarnings(laplace(model = m, data = e, control = laplace_control(max_iterations = 2)))
  expect_identical(utils::capture.output(print(convergence(short)))[1L], "converged: no, `max_iterations` reached")
  expect_identical(summary(short)@lines[4:5], c("converged: no, `max_iterations` reached", "outer criterion: ml()"))
  expect_identical(summary(f)@lines[3:6], c("observations: 200", "converged: yes", "outer criterion: ml()", ""))
})

test_that("a singular matrix of correlations is said of the matrix, and the pairs have what the library estimates", {
  skip_without_library()
  m <- laplace_model(
    response = weight, distrib = gamma1_distrib(),
    formula = list(mu ~ 1 + Diet + Time + random(1 + Time | Chick, block = "u"), phi ~ 1 + random(1 | Chick, block = "u"))
  )
  f <- laplace(model = m, data = ChickWeight)
  expect_match(convergence(f)@reason, "^Boundary estimates: correlation matrix of `u`[.]$")
  expect_identical(unlist(convergence(f)@estimates[c("name", "state")], use.names = FALSE), c("u:cor", "singular matrix"))
  h <- summary(f)@hyperparameters[4:6, ]
  expect_equal(h$estimate, ask_fit(f, "correlations")$correlations$estimate)
  expect_true(all(h$se > 0 & h$lower < h$estimate & h$estimate < h$upper))
  expect_true(ruled("random effects of `Chick` (block `u`), gaussian copula, singular correlation matrix") %in% summary(f)@lines)
  expect_identical(sum(grepl("singular", summary(f)@lines)), 1L)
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

test_that("a constant parameter of a curve is printed on its natural scale, one with a formula on that of its link", {
  skip_without_library()
  curve <- function(subformulas = NULL, links = list(scal = log_link())) {
    m <- laplace_model(response = circumference, distrib = gaussian1_distrib(), formula = list(
      mu ~ 0 + nl(fn = ~ Asym / (1 + exp((xmid - age) / scal)), params = c("Asym", "xmid", "scal"), subformulas = subformulas, links = links)
    ))
    laplace(model = m, data = transform(as.data.frame(Orange), Tree = factor(as.character(Tree))))
  }
  numbers <- function(lines, name) {
    line <- grep(paste0("^    ", name, " "), lines, value = TRUE)
    expect_length(line, 1L)
    suppressWarnings(as.numeric(strsplit(trimws(sub(paste0("^    ", name), "", line)), " +")[[1L]]))  # a p-value is `<1e-16`
  }
  f <- curve()
  known <- stats::nls(circumference ~ Asym / (1 + exp((xmid - age) / scal)), data = Orange, start = list(Asym = 190, xmid = 730, scal = 350))
  lines <- utils::capture.output(print(summary(f)))
  shown <- numbers(lines, "scal")
  expect_equal(shown[1L], stats::coef(known)[["scal"]], tolerance = 1e-3)
  # the standard error on the natural scale, and the interval of the logarithm
  eta <- c(coef(f)[["mu:nl():scal:(Intercept)"]], sqrt(diag(vcov(f)))[["mu:nl():scal:(Intercept)"]])
  expect_equal(shown[2:4], exp(eta[1L]) * c(eta[2L], exp(c(-1, 1) * stats::qnorm(0.975) * eta[2L])), tolerance = 1e-3)
  expect_equal(numbers(lines, "Asym")[1L], stats::coef(known)[["Asym"]], tolerance = 1e-3)
  expect_false(any(grepl("scal, log link", lines, fixed = TRUE)))
  expect_equal(numbers(utils::capture.output(print(f)), "scal"), shown[1L], tolerance = 1e-3)
  # the slot has the scale of coef(), and so has the title of a parameter with random effects
  expect_equal(summary(f)@coefficients$estimate, unname(coef(f)))
  g <- utils::capture.output(print(summary(curve(list(Asym ~ 1 + random(1 | Tree))))))
  expect_true("    Asym, identity link" %in% g)
  expect_length(numbers(g, "scal"), 4L)
  # a link that goes down: the ends are in order
  h <- numbers(utils::capture.output(print(summary(curve(links = list(scal = inverse_link()))))), "scal")
  expect_true(h[3L] < h[1L] && h[1L] < h[4L])
  expect_equal(h[1:2], shown[1:2], tolerance = 1e-3)
})

test_that("a penalized term shows the coefficients that are not 0 and counts the others", {
  skip_without_library()
  auto <- data.frame(mpg = mtcars$mpg)
  auto$X <- scale(as.matrix(mtcars[, c("cyl", "disp", "hp", "drat", "wt", "qsec", "vs", "am")]))
  set.seed(1)
  auto$Z <- matrix(rnorm(32 * 30), 32, dimnames = list(NULL, paste0("z", 1:30)))
  of <- function(term) {
    f <- laplace(model = laplace_model(response = mpg, distrib = gaussian1_distrib(), formula = list(term)), data = auto)
    b <- coef(f)
    b <- b[grepl("(X|Z)[a-z0-9]+$", names(b))]
    list(b = b, lines = trimws(utils::capture.output(print(summary(f)))))
  }
  shown <- function(r) sub(" .*", "", grep("^(X|Z)[a-z0-9]+ ", r$lines, value = TRUE))
  short <- function(b) sub(".*:", "", names(b)[b != 0])
  for (term in list(mu ~ 1 + lasso(X), mu ~ 1 + group_lasso(X, groups = c(1, 1, 2, 3, 1, 2, 2, 3), sigma = 0.05))) {
    r <- of(term)
    zeros <- sum(r$b == 0)
    expect_gt(zeros, 0L)
    expect_identical(shown(r), short(r$b))
    expect_true(paste(zeros, "of 8 coefficients are 0") %in% r$lines)
  }
  # nothing is counted where no coefficient is 0, and more than 20 are only counted
  r <- of(mu ~ 1 + ridge(X))
  expect_length(shown(r), 8L)
  expect_false(any(grepl("coefficients", r$lines)))
  r <- of(mu ~ 1 + ridge(Z))
  expect_length(shown(r), 0L)
  expect_true("30 coefficients, 0 of them 0" %in% r$lines)
})

test_that("the scale of a group lasso is chosen among the values given", {
  skip_without_library()
  auto <- data.frame(mpg = mtcars$mpg)
  auto$X <- scale(as.matrix(mtcars[, c("cyl", "disp", "hp", "drat", "wt", "qsec", "vs", "am")]))
  sizes <- c(1, 1, 2, 3, 1, 2, 2, 3)
  fit <- function(term, rule = cv(nfolds = 5)) {
    laplace(
      model = laplace_model(response = mpg, distrib = gaussian1_distrib(), formula = list(term)), data = auto,
      sparse_criterion = rule, seed = 1
    )
  }
  values <- c(0.5, 0.02, 0.1)
  f <- fit(mu ~ 1 + group_lasso(X, groups = sizes, sigma = values))
  path <- penalty_path(f)@points
  expect_equal(sort(unique(path[[grep("sigma", names(path))[1L]]])), sort(values))
  chosen <- summary(f)@hyperparameters$estimate
  expect_true(any(abs(chosen - values) < 1e-12))
  # the fit is the one with that value held
  held <- fit(mu ~ 1 + group_lasso(X, groups = sizes, sigma = chosen))
  shared <- grep(":X", names(coef(f)), value = TRUE)
  expect_equal(coef(f)[shared], coef(held)[shared], tolerance = 1e-6)
  expect_error(fit(mu ~ 1 + group_lasso(X, groups = sizes)), "different sizes.*sigma = c\\(", class = "laplace_error")
  expect_error(fit(mu ~ 1 + group_lasso(X, groups = sizes, sigma = values), bic()), "`sigma` of `group_lasso()`", fixed = TRUE)
  expect_error(fit(mu ~ 1 + group_lasso(X, groups = sizes, sigma = c(0.1, -1))), "greater than 0", class = "laplace_error")
})

test_that("only the numbers that need it are in scientific notation", {
  expect_identical(decimals(c(1.319021, 714167.2, -0.6897, -0.01174), 4L), c("1.31902", "714167", "-0.68970", "-0.01174"))
  expect_identical(decimals(c(2.5, 1000), 4L), c("2.5", "1000.0"))
  expect_identical(decimals(c(1.25, 3.1e-9, NA), 4L), c("1.25", "3.1e-09", "NA"))
  expect_identical(decimals(c(1e5, 2.5, 0), 4L), c("100000", "2.5", "0.0"))
  expect_identical(decimals(c(4394873.2, 1.234e-08, 0.2142, 2.5e12), 4L), c("4394873", "1.234e-08", "0.2142", "2.5e+12"))
  expect_identical(decimals(c(12345, 0.01174), 4L), c("12345.00000", "0.01174"))
})

test_that("the coefficients of a gas() are printed on their natural scale", {
  skip_without_library()
  d <- data.frame(t = 1:100, y = as.numeric(discoveries), g = rep(0:1, each = 50))
  fit <- function(term) laplace(model = laplace_model(response = y, distrib = poisson_distrib(), formula = list(term)), data = d)
  numbers <- function(lines, name) {
    line <- grep(paste0("^ +", name, " "), lines, value = TRUE, fixed = FALSE)
    suppressWarnings(as.numeric(strsplit(trimws(sub(paste0("^ +", name), "", line)), " +")[[1L]]))
  }
  # the Poisson likelihood written here, with the coefficients that are printed
  by_hand <- function(constant, kappa, xi) {
    h <- s <- numeric(100)
    for (t in 1:100) {
      if (t > 1L) {
        past <- function(of, x) sum(of[seq_along(of) < t] * x[t - seq_along(of)[seq_along(of) < t]])
        h[t] <- past(xi, h) + past(kappa, s)
      }
      s[t] <- d$y[t] - exp(constant + h[t])
    }
    sum(stats::dpois(d$y, exp(constant + h), log = TRUE))
  }
  for (q in 1:3) {
    f <- fit(eval(bquote(mu ~ 1 + gas(p = 1, q = .(q), time = t))))
    b <- coef(f)
    natural <- natural_numbers(f@data$model, fit_values(f)$coefficients)
    xi <- natural$estimate[natural$natural]
    expect_length(xi, q)
    expect_equal(by_hand(b[[1L]], b[[2L]], xi), as.numeric(logLik(f)), tolerance = 1e-9)
    lines <- utils::capture.output(print(summary(f)))
    expect_false(any(grepl("xi\\[1\\],|kappa\\[1\\],", lines)))
    for (j in seq_len(q)) expect_equal(numbers(lines, paste0("xi\\[", j, "\\]"))[1L], xi[j], tolerance = 1e-3)
    if (q == 1L) {
      expect_equal(numbers(lines, "xi\\[1\\]")[3:4], tanh(unlist(confint(f, parm = names(b)[3L])[c("lower", "upper")], use.names = FALSE)), tolerance = 1e-3)
    }
    if (q == 2L) {
      a <- tanh(b[3:4])
      by <- rbind(c((1 - a[1L]^2) * (1 - a[2L]), -a[1L] * (1 - a[2L]^2)), c(0, 1 - a[2L]^2))
      se <- sqrt(diag(by %*% as.matrix(vcov(f))[3:4, 3:4] %*% t(by)))
      expect_equal(c(numbers(lines, "xi\\[1\\]")[2L], numbers(lines, "xi\\[2\\]")[2L]), se, tolerance = 1e-3)
    }
  }
  lines <- utils::capture.output(print(summary(fit(mu ~ 1 + gas(time = t, init = estimated_init(), subformulas = list(xi[1] ~ 1 + g))))))
  expect_true(any(grepl("^ +xi\\[1\\], atanh link$", lines)))
  expect_length(numbers(lines, "init"), 6L)
})

test_that("the scale of a past level is named, and a circle of levels has none", {
  of <- function(...) {
    m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(...))
    vapply(m@equations, function(eq) eq@terms[[1L]]@values$subformulas[["xi[1]"]]@link, "")
  }
  expect_identical(of(mu ~ 1 + gas(q = 2), sigma ~ 1 + gas())[1:2], c(mu = "partial autocorrelation scale", sigma = "atanh link"))
  expect_identical(of(mu ~ 1 + gas(q_cross = c(sigma = 1)), sigma ~ 1 + gas())[1:2], c(mu = "atanh link", sigma = "atanh link"))
  expect_identical(
    of(mu ~ 1 + gas(q_cross = c(sigma = 1)), sigma ~ 1 + gas(q_cross = c(mu = 1)))[1:2], c(mu = "identity link", sigma = "identity link")
  )
})

test_that("transitions that change with an explanatory variable have no table of probabilities", {
  skip_without_library()
  d <- data.frame(t = 1:100, y = as.numeric(discoveries), z = seq(-1, 1, length.out = 100), id = gl(5, 20))
  model <- function(..., shared = NULL) {
    laplace_model(
      response = y, distrib = hidden_markov_distrib(distrib = poisson_distrib(), states = 2, time = t), formula = list(...),
      shared = shared
    )
  }
  f <- suppressWarnings(laplace(
    model = model(mu ~ 1, transition ~ 1 + z, shared = list(c("transition[1, 2]", "transition[2, 1]"))), data = d
  ))
  expect_false(any(grepl("transition probabilities", utils::capture.output(print(summary(f))))))
  expect_error(transition_probabilities(f), "newdata", class = "laplace_error_missing_argument")
  expect_error(laplace(model = model(mu ~ 1 + z + random(1 | id)), data = d), "outer_criterion = reml()", fixed = TRUE)
})

test_that("constant probabilities of states and components are printed with their errors", {
  skip_without_library()
  d <- data.frame(t = rep(1:20, 5), y = as.numeric(discoveries), id = gl(5, 20))
  f <- laplace(
    model = laplace_model(
      response = y,
      distrib = hidden_markov_distrib(distrib = poisson_distrib(), states = 2, by = id, time = t, init = estimated_init()),
      formula = list(mu ~ 1)
    ),
    data = d
  )
  lines <- utils::capture.output(print(summary(f)))
  expect_false(any(grepl("log ratio", c(lines, format_fit(f)))))
  numbers <- function(name) {
    line <- grep(paste0("  ", name, " "), lines, value = TRUE, fixed = TRUE)
    as.numeric(strsplit(trimws(sub(name, "", line, fixed = TRUE)), " +")[[1L]])
  }
  eta <- coef(f)[["transition[1, 2]:(Intercept)"]]
  se <- sqrt(as.matrix(vcov(f))["transition[1, 2]:(Intercept)", "transition[1, 2]:(Intercept)"])
  p <- stats::plogis(eta)
  expect_equal(numbers("transition[1, 2]"), c(p, se * p * (1 - p), stats::plogis(eta + c(-1, 1) * stats::qnorm(0.975) * se)), tolerance = 2e-3)
  expect_equal(numbers("transition[1, 1]")[1:2], c(1 - p, se * p * (1 - p)), tolerance = 2e-3)
  expect_equal(numbers("init[1]")[1L], stats::plogis(coef(f)[["init[1]:(Intercept)"]]), tolerance = 2e-3)
})

test_that("too many equations with formulas on the transitions: the advice leads to a model that is fitted", {
  skip_without_library()
  d <- data.frame(t = 1:100, y = as.numeric(discoveries), z = seq(-1, 1, length.out = 100))
  m <- function(distrib, ...) laplace_model(y, hidden_markov_distrib(distrib = distrib, states = 2, time = t), ...)
  message_of <- function(...) conditionMessage(expect_error(laplace(model = m(...), data = d)))
  expect_match(
    message_of(poisson_distrib(), list(mu ~ 1, transition ~ 1 + z)),
    "Give the transitions the same equation, `shared = list(c(\"transition[1, 2]\", \"transition[2, 1]\"))` in `laplace_model()`, or leave them constant.",
    fixed = TRUE
  )
  # over the limit by three
  expect_match(message_of(gaussian1_distrib(), list(mu ~ 1, transition ~ 1 + z)), "Use `transition ~ 1`.", fixed = TRUE)
  expect_no_error(laplace(model = m(poisson_distrib(), list(mu ~ 1, transition ~ 1 + z), shared = list(c("transition[1, 2]", "transition[2, 1]"))), data = d))
  expect_no_error(laplace(model = m(poisson_distrib(), list(mu ~ 1)), data = d))
})

test_that("coefficients of several past levels go to their own scale only when all are constant", {
  natural <- function(term) {
    f <- bquote(mu ~ 1 + .(term))
    # the library does not fit all of these yet, and the model alone is enough
    m <- laplace_model(response = y, distrib = poisson_distrib(), formula = list(stats::as.formula(f)))
    gas <- m@equations$mu@terms[[1L]]
    name <- unlist(lapply(c("xi[1]", "xi[2]"), function(nm) {
      paste0("mu:", gas@label, ":", nm, ":", gas@values$subformulas[[nm]]@columns)
    }))
    out <- natural_numbers(m, data.frame(name = name, estimate = seq(0.3, by = 0.2, length.out = length(name)), se = 0.1))
    list(natural = out$natural, estimate = out$estimate)
  }
  constant <- natural(quote(gas(q = 2)))
  expect_identical(constant$natural, c(TRUE, TRUE))
  expect_equal(constant$estimate, c(tanh(0.3) * (1 - tanh(0.5)), tanh(0.5)))
  expect_identical(natural(quote(gas(q = 2, subformulas = list(xi[1] ~ 1 + w)))), list(natural = rep(FALSE, 3L), estimate = c(0.3, 0.5, 0.7)))
  expect_identical(natural(quote(gas(q = 2, subformulas = list(xi[2] ~ 1 + random(1 | g))))), list(natural = c(FALSE, FALSE), estimate = c(0.3, 0.5)))
})

test_that("a copula has no matrix of its own, so summary() asks for none", {
  # no compiled library of the tests has a copula: this is the part of summary() that stopped
  m <- laplace_model(
    response = c(Sepal.Length, Sepal.Width), distrib = gaussian_copula(margins = list(gaussian1_distrib(), gaussian1_distrib())),
    formula = list(mu ~ 1)
  )
  expect_false(is_vector_distrib(m@distrib))
  expect_null(zero_loadings(m))
})

test_that("the table of nu has the ends of the interval of its link", {
  skip_without_library()
  # the laws of several responses with `nu` are not in the library of the tests: the number is the same for one response
  set.seed(8)
  d <- data.frame(y = stats::rt(400, df = 4))
  f <- laplace(model = laplace_model(y, student_t1_distrib(), list(mu ~ 1)), data = d)
  lines <- format_pair_table(shape_block(f, "nu", "nu", log_link(), 0.95, full_covariance()), TRUE)
  expect_identical(lines[1L], "nu")
  written <- as.numeric(strsplit(trimws(sub("^ +nu", "", lines[3L])), " +")[[1L]])
  ends <- confint(f, parm = "nu:(Intercept)")
  eta <- coef(f)[["nu:(Intercept)"]]
  se <- sqrt(as.matrix(vcov(f))["nu:(Intercept)", "nu:(Intercept)"])
  expect_equal(written, exp(c(eta, eta + log(se), ends$lower, ends$upper)), tolerance = 2e-3)
  # print() has the estimate alone
  lines <- format_pair_table(shape_block(f, "nu", "nu", log_link(), NULL, NULL), FALSE)
  expect_identical(lines, c("nu", paste0("  nu  ", format(exp(eta), digits = 4L))))
})

test_that("effects that are not normal are joined by a Gaussian copula", {
  skip_without_library()
  set.seed(21)
  d <- data.frame(x = stats::runif(1200, -1, 1), g = gl(60, 20))
  z <- matrix(stats::rnorm(120), 60)
  z[, 2L] <- 0.6 * z[, 1L] + 0.8 * z[, 2L]
  u <- 0.6 * stats::qt(stats::pnorm(z[, 1L]), df = 5)
  d$y <- 1 + 2 * d$x + u[d$g] + 0.5 * z[d$g, 2L] * d$x + stats::rnorm(1200, sd = 0.4)
  model <- function(first, second) {
    laplace_model(
      response = y, distrib = gaussian1_distrib(),
      formula = list(mu ~ 1 + x + random(1 | g, block = "u", distrib = first) + random(0 + x | g, block = "u", distrib = second)),
      blocks = list(joint_random(block = "u", distrib = gaussian_copula()))
    )
  }
  t5 <- fixed_distrib(distrib = student_t1_distrib(), values = c(nu = 5))
  f <- laplace(model = model(t5, gaussian1_distrib()), data = d)
  expect_identical(convergence(f)@state, "converged")
  cor <- "u:cor[mu:(Intercept), mu:x]"
  h <- summary(f)@hyperparameters
  expect_true(cor %in% h$name)
  k <- match(cor, h$name)
  expect_true(h$lower[k] < 0.6 && 0.6 < h$upper[k])
  both <- laplace(model = model(t5, t5), data = d)
  expect_true(cor %in% summary(both)@hyperparameters$name)
  # with many degrees of freedom the Student t effects are normal
  large <- fixed_distrib(distrib = student_t1_distrib(), values = c(nu = 1e6))
  limit <- laplace(model = model(large, large), data = d)
  normal <- laplace(model = model(gaussian1_distrib(), gaussian1_distrib()), data = d)
  expect_equal(as.numeric(logLik(limit)), as.numeric(logLik(normal)), tolerance = 1e-5)
  expect_equal(summary(limit)@hyperparameters$estimate, summary(normal)@hyperparameters$estimate, tolerance = 1e-3)
})

test_that("the average over Student t effects is infinite with a log link and finite with the identity", {
  skip_without_library()
  set.seed(22)
  d <- data.frame(g = gl(60, 15))
  u <- 0.4 * stats::rt(60, df = 5)
  d$k <- stats::rpois(900, exp(1 + u[d$g]))
  d$y <- 1 + u[d$g] + stats::rnorm(900, sd = 0.4)
  t5 <- fixed_distrib(distrib = student_t1_distrib(), values = c(nu = 5))
  f <- laplace(
    model = laplace_model(response = k, distrib = poisson_distrib(), formula = list(mu ~ 1 + random(1 | g, distrib = t5))), data = d
  )
  expect_warning(
    p <- predict(f, newdata = d[1L, ], effects = averaged_effects(), what = list(parameter_values(), moment_values(names = "variance"), quantile_values(probabilities = 0.5))),
    "is infinite or does not exist for `mu` (1 row)", fixed = TRUE, class = "laplace_warning_infinite_average"
  )
  expect_identical(p$mu, Inf)
  expect_identical(p$variance, NaN)
  expect_true(is.finite(p[["quantile(0.5)"]]))
  h <- laplace(
    model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + random(1 | g, distrib = t5))), data = d
  )
  expect_silent(p <- predict(h, newdata = d[1L, ], effects = averaged_effects()))
  expect_equal(p$mu, coef(h)[["mu:(Intercept)"]], tolerance = 0.05)
  expect_false(anyNA(simulate(h, nsim = 2, seed = 1, effects = simulated_effects())))
})

test_that("a Student t copula joins random effects: the Gaussian one for a large `nu`, and `nu` from the data", {
  skip_without_library()
  set.seed(3)
  a <- stats::rnorm(200)
  scores <- cbind(a, 0.6 * a + 0.8 * stats::rnorm(200)) * sqrt(4 / stats::rchisq(200, 4))
  u <- stats::qnorm(stats::pt(scores, 4))
  d <- data.frame(g = gl(200, 20), x = stats::rnorm(4000))
  d$y <- 1 + d$x + u[d$g, 1L] + 0.5 * u[d$g, 2L] * d$x + stats::rnorm(4000, sd = 0.5)
  joined <- function(distrib, hyper = NULL) {
    laplace(
      model = laplace_model(
        response = y, distrib = gaussian1_distrib(),
        formula = list(mu ~ 1 + x + random(1 | g, block = "u") + random(0 + x | g, block = "u")),
        blocks = joint_random(block = "u", distrib = distrib, hyper = hyper)
      ),
      data = d
    )
  }
  gaussian <- joined(gaussian_copula())
  expect_equal(as.numeric(logLik(joined(student_t_copula(), c(nu = 1e8)))), as.numeric(logLik(gaussian)), tolerance = 1e-7)
  f <- joined(student_t_copula())
  t <- ask_fit(f, "hyperparameters")$hyperparameters
  expect_lt(abs(log(t$estimate[t$name == "nu"] / 4)), 2 * t$standard_error[t$name == "nu"] / t$estimate[t$name == "nu"])
  expect_equal(attr(logLik(f), "df"), attr(logLik(gaussian), "df") + 1)
  expect_lt(AIC(f), AIC(gaussian))
  # the note is in the events of convergence() and in no print
  note <- "With fewer than 40, `nu` of `student_t_copula()` can be estimated much too large"
  expect_match(convergence(f)@events$text, note, fixed = TRUE, all = FALSE)
  expect_false(any(grepl("fewer than", utils::capture.output(print(f), print(summary(f)), print(convergence(f))))))
  expect_error(anova(gaussian, f), "block `u` of the larger one cannot be compared: when the effects of the two models differ", fixed = TRUE)
})

test_that("the example of joint_random()", {
  skip_without_library()
  t4 <- fixed_distrib(distrib = student_t1_distrib(), values = c(nu = 4))
  m <- laplace_model(
    response = weight, distrib = gamma1_distrib(),
    formula = list(
      mu ~ 1 + Time + random(1 | Chick, block = "u", distrib = gaussian1_distrib()) + random(0 + Time | Chick, block = "u", distrib = t4)
    ),
    blocks = list(joint_random(block = "u", distrib = gaussian_copula()))
  )
  f <- laplace(model = m, data = ChickWeight)
  expect_identical(convergence(f)@state, "converged")
  expect_identical(
    summary(f)@hyperparameters$name,
    c("mu:random(1 | Chick):sigma", "mu:random(0 + Time | Chick):sigma", "u:cor[mu:(Intercept), mu:Time]")
  )
  # the separate effects are the copula with correlation 0
  apart <- laplace(
    model = laplace_model(
      response = weight, distrib = gamma1_distrib(), formula = list(mu ~ 1 + Time + random(1 | Chick) + random(0 + Time | Chick, distrib = t4))
    ),
    data = ChickWeight
  )
  gain <- as.numeric(logLik(f)) - as.numeric(logLik(apart))
  expect_gt(gain, 0)
  expect_lt(gain, 5)
})

test_that("a copula of effects with zeros in its correlations", {
  skip_without_library()
  set.seed(23)
  d <- data.frame(x = stats::runif(1600, -1, 1), g = gl(80, 20))
  z <- matrix(stats::rnorm(240), 80)
  z[, 2L] <- 0.6 * z[, 1L] + 0.8 * z[, 2L]
  d$y <- stats::rnorm(1600, 1 + 2 * d$x + 0.6 * z[d$g, 1L] + 0.5 * z[d$g, 2L] * d$x, exp(-1 + 0.4 * z[d$g, 3L]))
  fit <- function(edges, distrib = gaussian1_distrib()) {
    m <- laplace_model(
      response = y, distrib = gaussian1_distrib(),
      formula = list(mu ~ 1 + x + random(1 + x | g, block = "u", distrib = distrib), sigma ~ 1 + random(1 | g, block = "u")),
      blocks = list(joint_random(block = "u", distrib = gaussian_copula(
        correlation = if (is.null(edges)) unstructured_matrix() else graph_matrix(edges = edges)
      )))
    )
    laplace(model = m, data = d)
  }
  pairs <- list(c("mu:(Intercept)", "mu:x"), c("sigma:(Intercept)", "mu:(Intercept)"), c("mu:x", "sigma:(Intercept)"))
  cor <- c("u:cor[mu:(Intercept), mu:x]", "u:cor[mu:(Intercept), sigma:(Intercept)]", "u:cor[mu:x, sigma:(Intercept)]")
  values <- function(f) {
    h <- summary(f)@hyperparameters
    h <- h[grepl(":cor[", h$name, fixed = TRUE), ]
    stats::setNames(h$estimate, h$name)
  }
  free <- fit(NULL)
  every <- fit(pairs)
  expect_equal(as.numeric(logLik(every)), as.numeric(logLik(free)), tolerance = 1e-8)
  expect_equal(values(every), values(free)[cor], tolerance = 1e-3)
  one <- fit(pairs[1L])
  expect_identical(names(values(one)), cor[1L])
  expect_lt(as.numeric(logLik(one)), as.numeric(logLik(free)) + 1e-6)
  two <- values(fit(pairs[2:1]))
  expect_identical(names(two), cor[1:2])
  # each pair of the graph has its own estimate, also when the pair before it has no edge
  for (use in list(1:2, c(1L, 3L), 2:3)) {
    f <- fit(pairs[use])
    t <- ask_fit(f, "correlations")$correlations
    t <- t[t$state != "held", ]
    expect_equal(unname(values(f)), t$estimate, tolerance = 1e-12)
    expect_identical(names(values(f)), sprintf("u:cor[%s, %s]", t$first, t$second))
    i <- confint(f, parm = cor[use])
    expect_equal(i$estimate, t$estimate, tolerance = 1e-12)
  }
  expect_error(fit(list(c("mu:(Intercept)", "x"))), "there is no `x` here", fixed = TRUE)
})

test_that("the exponential of an effect has a gamma distrib", {
  skip_without_library()
  set.seed(24)
  d <- data.frame(x = stats::runif(600), g = gl(60, 10))
  d$y <- stats::rpois(600, exp(0.5 + d$x) * stats::rgamma(60, shape = 1 / 0.4, scale = 0.4)[d$g])
  gamma <- transformed_distrib(distrib = fixed_distrib(distrib = gamma1_distrib(), values = c(mu = 1)), transformer = log_transform())
  f <- laplace(
    model = laplace_model(response = y, distrib = poisson_distrib(), formula = list(mu ~ 1 + x + random(1 | g, distrib = gamma))), data = d
  )
  expect_identical(convergence(f)@state, "converged")
  h <- summary(f)@hyperparameters
  expect_identical(h$name, "mu:random(1 | g):phi")
  expect_true(h$lower < 0.4 && 0.4 < h$upper)
  # the mode of the effect, given the counts, has a closed form
  b <- coef(f)
  mean <- as.numeric(tapply(exp(b[["mu:(Intercept)"]] + b[["mu:x"]] * d$x), d$g, sum))
  counts <- as.numeric(tapply(d$y, d$g, sum))
  expect_equal(exp(random_effects(f)$estimate), (counts + 1 / h$estimate) / (mean + 1 / h$estimate), tolerance = 1e-5)
  held <- fixed_distrib(distrib = gamma, values = c(phi = h$estimate))
  expect_equal(as.numeric(logLik(laplace(model = update(f@model, formula = list(mu ~ 1 + x + random(1 | g, distrib = held))), data = d))), as.numeric(logLik(f)))
})

test_that("an effect can be positive, with its mean estimated", {
  skip_without_library()
  set.seed(5)
  d <- data.frame(x = stats::runif(1500), g = gl(100, 15))
  d$y <- stats::rnorm(1500, 1 + d$x * stats::rgamma(100, shape = 2, scale = 1)[d$g], 0.3)
  fit <- function(distrib) {
    laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + random(0 + x | g, distrib = distrib))), data = d)
  }
  f <- fit(gamma1_distrib())
  expect_identical(convergence(f)@state, "converged")
  h <- summary(f)@hyperparameters
  expect_identical(h$name, c("mu:random(0 + x | g):mu", "mu:random(0 + x | g):phi"))
  expect_true(all(h$lower < c(2, 0.5) & c(2, 0.5) < h$upper))
  expect_true(all(random_effects(f)$estimate > 0))
  # with the mean fixed at its estimate it is the same model
  held <- fit(fixed_distrib(distrib = gamma1_distrib(), values = c(mu = h$estimate[1L])))
  expect_equal(as.numeric(logLik(held)), as.numeric(logLik(f)), tolerance = 1e-7)
  expect_equal(attr(logLik(f), "df"), attr(logLik(held), "df") + 1)
  for (distrib in list(weibull_distrib(), lognormal1_distrib())) expect_true(all(random_effects(fit(distrib))$estimate > 0))
  # one parameter only, and the gamma distrib with phi = 1
  expect_equal(
    as.numeric(logLik(fit(exponential_distrib()))), as.numeric(logLik(fit(fixed_distrib(distrib = gamma1_distrib(), values = c(phi = 1))))),
    tolerance = 1e-8
  )
  # the logarithm of the effect: its mean and the coefficient of `x` cannot be told apart
  gamma <- transformed_distrib(distrib = gamma1_distrib(), transformer = log_transform())
  expect_error(
    laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + random(0 + x | g, distrib = gamma))), data = d),
    "with `fixed_distrib()`", fixed = TRUE, class = "laplace_error"
  )
  expect_identical(nrow(summary(fit(gamma))@hyperparameters), 2L)
  # effects whose distribution has its long tail on the other side: the gamma distrib goes to a Gaussian one
  set.seed(1)
  d <- data.frame(g = gl(60, 10))
  u <- -stats::rgamma(60, 4, 4)
  d$y <- stats::rnorm(600, 1 + u[d$g], 1)
  f <- laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + random(1 | g, distrib = gamma1_distrib()))), data = d)
  events <- convergence(f)@events
  expect_match(events$text[events$name == "mean_without_estimate"], "^`mu:random\\(1 \\| g\\):phi` goes to 0 and `mu` has no finite estimate: these data")
})

test_that("random effects with another covariance matrix are compared", {
  skip_without_library()
  set.seed(6)
  d <- data.frame(x = stats::rnorm(800), g = gl(80, 10))
  d$y <- stats::rnorm(800, 1 + d$x + stats::rnorm(80)[d$g] + 0.5 * stats::rnorm(80)[d$g] * d$x)
  fit <- function(...) laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(...)), data = d)
  one <- fit(mu ~ 1 + x + random(1 | g))
  apart <- fit(mu ~ 1 + x + random(1 + x | g, correlated = FALSE))
  both <- fit(mu ~ 1 + x + random(1 + x | g))
  v <- as.numeric(logLik(both)) - as.numeric(logLik(one))
  a <- anova(one, both)
  expect_equal(a$p[2L], mean(stats::pchisq(2 * v, 1:2, lower.tail = FALSE)), tolerance = 1e-8)
  a <- anova(apart, both)
  expect_equal(a$p[2L], stats::pchisq(2 * (as.numeric(logLik(both)) - as.numeric(logLik(apart))), 1, lower.tail = FALSE), tolerance = 1e-6)
  # the same model in two terms
  expect_warning(a <- anova(apart, fit(mu ~ 1 + x + random(1 | g) + random(0 + x | g))), "estimate the same numbers", class = "laplace_warning_no_test")
  expect_identical(a$p[2L], NA_real_)
})

test_that("the effects of a term have a graph, with zeros in the matrix or in its inverse", {
  skip_without_library()
  set.seed(23)
  d <- data.frame(x = stats::runif(1600, -1, 1), z = stats::runif(1600, -1, 1), g = gl(80, 20))
  u <- matrix(stats::rnorm(240), 80)
  u[, 2L] <- 0.6 * u[, 1L] + 0.8 * u[, 2L]
  u[, 3L] <- 0.7 * u[, 2L] + sqrt(1 - 0.49) * u[, 3L]
  d$y <- stats::rnorm(1600, 1 + 2 * d$x + 0.6 * u[d$g, 1L] + 0.5 * u[d$g, 2L] * d$x + 0.4 * u[d$g, 3L] * d$z, 0.4)
  d$w <- factor(rep(c("a", "b"), each = 40L))[d$g]
  fit <- function(edges, inverse = TRUE, law = mvgaussian1_distrib, subformulas = NULL, hyper = NULL) {
    correlation <- if (is.null(edges)) unstructured_matrix() else graph_matrix(edges = edges, zeros_in_inverse = inverse)
    m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(
      mu ~ 1 + x + z + random(1 + x + z | g, distrib = law(correlation = correlation), subformulas = subformulas, hyper = hyper)
    ))
    laplace(model = m, data = d)
  }
  edges <- list(c("(Intercept)", "x"), c("x", "z"), c("(Intercept)", "z"))
  value <- function(f) as.numeric(logLik(f))
  rows <- function(f) {
    h <- summary(f)@lines
    h <- trimws(grep("^ +cor\\[", h, value = TRUE))
    stats::setNames(as.numeric(sub("^cor\\[[^]]*\\] +([^ ]+).*$", "\\1", h)), sub("\\].*$", "]", h))
  }
  free <- fit(NULL)
  expect_equal(value(fit(edges)), value(free), tolerance = 1e-9)
  expect_equal(value(fit(edges, inverse = FALSE)), value(free), tolerance = 1e-9)
  expect_named(rows(fit(edges[1:2], inverse = FALSE)), c("cor[(Intercept), x]", "cor[x, z]"))
  # in a chain the correlation of the ends is the product of the other two
  chain <- fit(edges[1:2])
  r <- rows(chain)
  expect_named(r, c("cor[(Intercept), x]", "cor[(Intercept), z]", "cor[x, z]"))
  expect_equal(r[[2L]], r[[1L]] * r[[3L]], tolerance = 1e-3)
  expect_lt(value(chain), value(free))
  path <- "mu:random(1 + x + z | g):precision_correlation[x, z] (Cholesky scale)"
  expect_identical(confint(chain, parm = path)$parameter, path)
  t <- fit(edges[1:2], law = mvstudent_t1_distrib)
  expect_equal(value(t), value(chain), tolerance = 1e-3)
  expect_named(rows(t), names(r))
  expect_error(fit(list(c("x", "q"))), "there is no `q` here", fixed = TRUE)
  expect_error(fit(edges[1L], hyper = c("precision_correlation[(Intercept), x]" = 0.2)), "is one of the numbers of a matrix", fixed = TRUE)
  # with an equation the correlations are those of each level
  f <- fit(edges[1:2], subformulas = list(precision_correlation[x, z] ~ 1 + w))
  expect_gte(value(f), value(chain) - 1e-6)
  v <- hyperparameter_values(f, newdata = data.frame(w = c("a", "b")))
  v <- v[grepl(":cor[", v$name, fixed = TRUE), ]
  expect_identical(nrow(v), 6L)
  for (level in c("a", "b")) {
    e <- v$estimate[v$w == level]
    expect_equal(e[2L], e[1L] * e[3L], tolerance = 1e-8)
  }
  # one pair alone has an equation too
  one <- fit(edges[1L], subformulas = list(precision_correlation ~ 1 + w))
  expect_gte(value(one), value(fit(edges[1L])) - 1e-6)
})

test_that("a block has zeros in the inverse in a joint law and in a Gaussian copula of Gaussian effects", {
  skip_without_library()
  set.seed(23)
  d <- data.frame(x = stats::runif(1600, -1, 1), g = gl(80, 20))
  z <- matrix(stats::rnorm(240), 80)
  z[, 2L] <- 0.6 * z[, 1L] + 0.8 * z[, 2L]
  z[, 3L] <- 0.7 * z[, 2L] + sqrt(1 - 0.49) * z[, 3L]
  d$y <- stats::rnorm(1600, 1 + 2 * d$x + 0.6 * z[d$g, 1L] + 0.5 * z[d$g, 2L] * d$x, exp(-1 + 0.4 * z[d$g, 3L]))
  chain <- graph_matrix(edges = list(c("mu:(Intercept)", "mu:x"), c("mu:x", "sigma:(Intercept)")), zeros_in_inverse = TRUE)
  fit <- function(distrib) {
    m <- laplace_model(
      response = y, distrib = gaussian1_distrib(),
      formula = list(mu ~ 1 + x + random(1 + x | g, block = "u"), sigma ~ 1 + random(1 | g, block = "u")),
      blocks = list(joint_random(block = "u", distrib = distrib))
    )
    laplace(model = m, data = d)
  }
  joint <- fit(mvgaussian1_distrib(correlation = chain))
  copula <- fit(gaussian_copula(correlation = chain))
  expect_equal(as.numeric(logLik(joint)), as.numeric(logLik(copula)), tolerance = 1e-10)
  r <- ask_fit(joint, "correlations")$correlations$estimate
  expect_equal(r[2L], r[1L] * r[3L], tolerance = 1e-10)
  for (f in list(joint, copula)) expect_length(grep("^ +cor\\[mu", summary(f)@lines), 3L)
  expect_error(fit(student_t_copula(correlation = chain)), "only if it is `gaussian_copula()`", fixed = TRUE)
})

test_that("the second parameter of scad() and mcp() can be chosen among several values", {
  skip_without_library()
  cars <- list(mpg = mtcars$mpg, X = as.matrix(mtcars[, -1L]))
  fit <- function(term) {
    laplace(model = laplace_model(response = mpg, distrib = gaussian1_distrib(), formula = list(stats::as.formula(paste("mu ~ 1 +", term)))), data = cars)
  }
  for (own in list(c("scad", "a", 2, 3.7), c("mcp", "gamma", 1, 3))) {
    term <- sprintf("%s(X)", own[1L])
    lower <- as.numeric(own[3L])
    usual <- as.numeric(own[4L])
    held <- fit(term)
    both <- fit(sprintf("%s(X, %s = NULL)", own[1L], own[2L]))
    points <- penalty_path(both)@points
    shape <- sprintf("mu:%s:%s", term, own[2L])
    expect_equal(sort(unique(points[[shape]])), lower + (usual - lower) * 2^(-2:2))
    expect_equal(nrow(points), 125L)
    # at the usual value the path is that of the model which holds it
    at_usual <- points[abs(points[[shape]] - usual) < 1e-12, ]
    expect_equal(at_usual$bic[1:10], penalty_path(held)@points$bic[1:10], tolerance = 1e-6)
    expect_lte(min(points$bic, na.rm = TRUE), min(penalty_path(held)@points$bic, na.rm = TRUE) + 1e-6)
    expect_equal(points$bic[points$chosen], min(points$bic, na.rm = TRUE))
    # the number of values is enough to ask for them
    expect_equal(sort(unique(penalty_path(fit(sprintf("%s(X, n_%s = 3)", own[1L], own[2L])))@points[[shape]])), lower + (usual - lower) * 4^(-1:1))
  }
})
