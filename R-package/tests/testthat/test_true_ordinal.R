# Ordinal responses, counts over categories and exp of a Gaussian law, whose forms are in a library of laws beside the compiled one.
laws <- file.path(dirname(getOption("laplace.library", "")), "laplace_laws.dll")
# not every library of laws has every law
fitted_or_skip <- function(...) tryCatch(laplace(..., compile = FALSE), laplace_error_not_compiled = function(e) skip("the library of laws does not have this one"))
skip_if(is.null(getOption("laplace.library")) || !file.exists(laws), "the compiled library or its laws are not given")

test_that("load_distribs() refuses what is no file, and loads a file twice without harm", {
  expect_error(load_distribs(), class = "laplace_error_invalid_value")
  expect_error(load_distribs(file = "none.dll"), "there is no file `none.dll`", fixed = TRUE, class = "laplace_error_library_not_found")
  expect_identical(load_distribs(file = laws), normalizePath(laws))
  load_distribs(file = laws)
  start_library()
  known <- available_distribs()
  expect_match(known$compiled[known$distrib == "ordinal"], "plain")
  # a file that is not a library is refused once, and the next fit goes on
  wrong <- tempfile(fileext = ".dll")
  writeLines("no library", wrong)
  expect_error(load_distribs(file = wrong), class = "laplace_error_library_not_loaded")
  expect_no_error(start_library())
})

set.seed(4)
e <- data.frame(x = stats::runif(400, -2, 2), sex = factor(sample(c("F", "M"), 400, TRUE)), g = gl(20, 20))
e$z <- stats::rlogis(400, 0.5 * e$x + 0.7 * (e$sex == "M") + stats::rnorm(20, sd = 0.6)[e$g])
e$pain <- cut(e$z, c(-Inf, -1, 0.5, 2, Inf), labels = c("none", "mild", "strong", "severe"), ordered_result = TRUE)
model <- function(formula, ...) laplace_model(response = pain, distrib = ordinal_distrib(...), formula = list(formula))

test_that("proportional odds", {
  load_distribs(file = laws)
  m <- model(mu ~ 1 + x + sex)
  f <- laplace(model = m, data = e)
  names <- c("mu[1]:(Intercept)", "mu[2]:(Intercept)", "mu[3]:(Intercept)", "mu:x", "mu:sexM")
  expect_identical(names(coef(f)), names)
  expect_identical(coefficient_names(model = m, data = e), c("mu", names))
  p <- fitted(f)
  expect_identical(names(p), c("mu[1]", "mu[2]", "mu[3]"))
  eta <- outer(coef(f)[4L] * e$x + coef(f)[5L] * (e$sex == "M"), coef(f)[1:3], "+")
  expect_equal(as.matrix(p), stats::plogis(eta), ignore_attr = TRUE, tolerance = 1e-10)
  own <- cbind(0, as.matrix(p), 1)
  k <- as.integer(e$pain)
  expect_equal(as.numeric(logLik(f)), sum(log(own[cbind(seq_along(k), k + 1L)] - own[cbind(seq_along(k), k)])), tolerance = 1e-10)
  expect_identical(names(predict(f, newdata = e[1:2, ], what = parameter_values(names = "mu", link_scale = TRUE))), paste0("link(mu[", 1:3, "])"))
  expect_identical(names(predict(f, newdata = e[1:2, ], what = parameter_values(names = "mu[2]"))), "mu[2]")
  expect_equal(predict(f, newdata = e[1:9, ]), p[1:9, ], tolerance = 1e-12)
  q <- predict(f, newdata = e[1:9, ], what = category_values(), interval = confidence_interval())
  expect_identical(names(q)[c(1L, 2L, 5L)], c("probability[none]", "probability[none].se", "probability[mild]"))
  expect_equal(as.matrix(q[seq(1, 13, 4)]), t(apply(cbind(0, p[1:9, ], 1), 1, diff)), ignore_attr = TRUE, tolerance = 1e-10)
  expect_true(all(q[["probability[mild].lower"]] > 0 & q[["probability[mild].upper"]] < 1))
  # the first category has the interval of mu[1]
  one <- predict(f, newdata = e[1:9, ], what = parameter_values(names = "mu[1]"), interval = confidence_interval())
  expect_equal(unname(as.matrix(q[1:4])), unname(as.matrix(one)), tolerance = 1e-8)
  expect_match(paste(utils::capture.output(print(f)), collapse = "\n"), "(Intercept)\n    k = none", fixed = TRUE)
  expect_identical(rownames(vcov(f)), names)
  expect_s3_class(plot(f, what = prediction_plot(over = "x")), "ggplot")
  if (requireNamespace("MASS", quietly = TRUE)) {
    r <- MASS::polr(pain ~ x + sex, data = e, Hess = TRUE)
    expect_equal(unname(coef(f)), unname(c(r$zeta, -r$coefficients)), tolerance = 1e-4)
    expect_equal(summary(f)@coefficients$se, unname(sqrt(diag(stats::vcov(r)))[c(3:5, 1:2)]), tolerance = 1e-3)
  }
  g <- laplace(model = model(mu ~ 1 + x + sex, reverse = TRUE), data = e)
  expect_equal(coef(g), -coef(f), tolerance = 1e-6)
  expect_identical(coef(unserialize(serialize(f, NULL))), coef(f))
})

test_that("coefficients of each comparison, effects of groups and the other comparisons", {
  load_distribs(file = laws)
  f <- laplace(model = model(mu ~ 1 + x + sex, parallel = ~x), data = e)
  expect_identical(names(coef(f)), c(paste0("mu[", 1:3, "]:(Intercept)"), "mu:x", paste0("mu[", 1:3, "]:sexM")))
  g <- laplace(model = model(mu ~ 1 + x + sex, parallel = FALSE), data = e)
  expect_gt(as.numeric(logLik(g)), as.numeric(logLik(f)))
  for (type in list(adjacent_ordlink(link = probit_link()), continuation_ordlink(link = cloglog_link()))) {
    expect_identical(convergence(laplace(model = model(mu ~ 1 + x, ordlink = type), data = e))@state, "converged")
  }
  # a continuation ratio is a binary regression on the rows that reach each category
  f <- laplace(model = model(mu ~ 1 + x, ordlink = continuation_ordlink(), parallel = FALSE), data = e)
  for (k in 1:3) {
    b <- stats::glm((as.integer(pain) == k) ~ x, family = stats::binomial(), data = e[as.integer(e$pain) >= k, ])
    expect_equal(unname(coef(f)[paste0("mu[", k, "]:", c("(Intercept)", "x"))]), unname(stats::coef(b)), tolerance = 1e-5)
  }
  f <- laplace(model = model(mu ~ 1 + x + sex + random(1 | g)), data = e)
  expect_identical(nrow(random_effects(f)), 20L)
  if (requireNamespace("ordinal", quietly = TRUE)) {
    h <- ordinal::clmm(pain ~ x + sex + (1 | g), data = e)
    expect_equal(as.numeric(logLik(f)), as.numeric(logLik(h)), tolerance = 1e-5)
  }
})

test_that("simulated responses, means and residuals of an ordered response", {
  load_distribs(file = laws)
  f <- laplace(model = model(mu ~ 1 + x), data = e)
  p <- as.matrix(fitted(f, what = category_values()))
  expect_equal(unname(as.matrix(fitted(f, what = moment_values()))), unname(p), tolerance = 1e-12)
  s <- simulate(f, nsim = 200, seed = 1)
  expect_identical(c(nrow(s), names(s)[c(1, 200)], levels(s$sim_1)), c("400", "sim_1", "sim_200", levels(e$pain)))
  expect_true(is.ordered(s$sim_1))
  shares <- table(unlist(lapply(s, as.integer))) / (400 * 200)
  expect_lt(max(abs(shares - colMeans(p))), 0.01)
  expect_identical(dim(simulate(f, newdata = data.frame(x = 0))), c(1L, 1L))
  own <- outer(as.integer(e$pain), 1:4, "==") - p
  expect_equal(unname(as.matrix(residuals(f, type = response_residuals()))), unname(own), tolerance = 1e-12)
  # a quantile residual lies between the cumulative probabilities of the categories below and up to the observed one
  k <- as.integer(e$pain)
  upto <- cbind(0, t(apply(p, 1L, cumsum)))
  r <- residuals(f, type = quantile_residuals(seed = 1))
  expect_identical(c(names(r), nrow(r)), c("residual", "400"))
  expect_true(all(is.finite(r$residual)))
  u <- stats::pnorm(r$residual)
  expect_true(all(u >= upto[cbind(1:400, k)] - 1e-12 & u <= upto[cbind(1:400, k + 1L)] + 1e-12))
  expect_gt(stats::ks.test(u, "punif")$p.value, 0.001)
  # a seed gives the same draws and leaves the generator of the session alone
  set.seed(5)
  first <- stats::runif(1)
  set.seed(5)
  expect_identical(residuals(f, type = quantile_residuals(seed = 1)), r)
  expect_identical(stats::runif(1), first)
  set.seed(5)
  other <- residuals(f)
  expect_false(identical(other, r))
  set.seed(5)
  expect_identical(residuals(f), other)
})

test_that("the curve of an ordinal model has mean zero, beside its intercepts", {
  load_distribs(file = laws)
  f <- laplace(model = model(mu ~ 1 + s(x)), data = e)
  expect_equal(mean(term_curve(f, newdata = e)$estimate), 0, tolerance = 1e-8)
})

test_that("exp of a Gaussian law is the Gaussian law of the logarithm", {
  load_distribs(file = laws)
  e$w <- exp(e$z)
  f <- fitted_or_skip(
    model = laplace_model(
      response = w, distrib = transformed_distrib(distrib = gaussian1_distrib(), transformer = exp_transform()),
      formula = list(mu ~ 1 + x + random(1 | g))
    ), data = e
  )
  h <- laplace(model = laplace_model(response = z, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + random(1 | g))), data = e)
  expect_equal(coef(f), coef(h), tolerance = 1e-6)
  expect_equal(as.numeric(logLik(f)), as.numeric(logLik(h)) - sum(e$z), tolerance = 1e-8)
})

test_that("counts over categories", {
  load_distribs(file = laws)
  e$income <- e$x
  e$n <- rep(1:4, 100)
  p <- cbind(exp(0.3 + 0.8 * e$income), exp(-0.4 + 0.5 * (e$sex == "M")), 1)
  counts <- t(vapply(seq_len(nrow(e)), function(i) stats::rmultinom(1, e$n[i], p[i, ])[, 1], numeric(3)))
  e[c("car", "bus", "train")] <- counts
  model <- function(...) {
    laplace_model(response = c(car, bus, train), distrib = multinomial_distrib(reference = train), formula = list(...))
  }
  f <- laplace(model = model(mu[car] ~ 1 + income, mu[bus] ~ 1 + income + sex), data = e)
  expect_identical(names(coef(f)), c("mu[car]:(Intercept)", "mu[car]:income", "mu[bus]:(Intercept)", "mu[bus]:income", "mu[bus]:sexM"))
  q <- fitted(f)
  expect_identical(names(q), c("mu[car]", "mu[bus]"))
  every <- fitted(f, what = category_values())
  expect_identical(names(every), sprintf("probability[%s]", c("car", "bus", "train")))
  expect_equal(rowSums(every), rep(1, nrow(e)), tolerance = 1e-12, ignore_attr = TRUE)
  both <- predict(f, what = list(parameter_values(names = "mu[car]"), category_values()), interval = confidence_interval())
  expect_equal(both[["mu[car].lower"]], both[["probability[car].lower"]], tolerance = 1e-8)
  expect_equal(
    as.numeric(logLik(f)), sum(vapply(seq_len(nrow(e)), function(i) {
      stats::dmultinom(counts[i, ], prob = c(q[i, 1], q[i, 2], 1 - q[i, 1] - q[i, 2]), log = TRUE)
    }, 0)), tolerance = 1e-10
  )
  # draws have the trials of each row, or those of the new rows
  s <- simulate(f, nsim = 2, seed = 1)
  expect_equal(rowSums(s[1:3]), e$n, ignore_attr = TRUE)
  expect_equal(sum(simulate(f, newdata = data.frame(income = 0, sex = "M", car = 9, bus = 0, train = 1), seed = 1)), 10)
  expect_error(simulate(f, newdata = data.frame(income = 0, sex = "M")), "does not say the number of trials", class = "laplace_error")
  # each category is a binomial by itself
  r <- residuals(f, type = quantile_residuals(seed = 1))
  expect_identical(names(r), c("residual(car)", "residual(bus)", "residual(train)", "joint"))
  for (k in 1:3) {
    u <- stats::pnorm(r[[k]])
    expect_true(all(u >= stats::pbinom(counts[, k] - 1, e$n, every[[k]]) - 1e-9 & u <= stats::pbinom(counts[, k], e$n, every[[k]]) + 1e-9))
  }
  expect_gt(stats::ks.test(r$joint, "pnorm")$p.value, 0.001)
  expect_identical(residuals(f, type = quantile_residuals(seed = 1)), r)
  if (requireNamespace("nnet", quietly = TRUE)) {
    f <- laplace(model = model(mu[car] ~ 1 + income, mu[bus] ~ 1 + income), data = e)
    r <- nnet::multinom(cbind(train, car, bus) ~ income, data = e, trace = FALSE, reltol = 1e-14, maxit = 500)
    expect_equal(unname(coef(f)), as.vector(t(stats::coef(r))), tolerance = 1e-5)
    expect_equal(summary(f)@coefficients$se, as.vector(t(summary(r)$standard.errors)), tolerance = 1e-4)
  }
  f <- laplace(model = model(mu[car] ~ 1 + income + random(1 | g), mu[bus] ~ 1), data = e)
  expect_identical(unique(random_effects(f)$parameter), "mu[car]")
})

test_that("two responses with one standard deviation, and a variance at 0 with its name", {
  load_distribs(file = laws)
  set.seed(3)
  d <- data.frame(x = rnorm(400), g = gl(40, 10))
  d$a <- 1 + d$x + rnorm(40, sd = 0.5)[d$g] + rnorm(400, sd = 0.7)
  d$b <- 0.5 * d$x + rnorm(400, sd = 0.7)
  two <- function(formula) {
    laplace_model(response = c(a, b), distrib = mvgaussian1_distrib(covariance = scaled_identity_matrix()), formula = formula)
  }
  f <- fitted_or_skip(model = two(list(mu ~ 1 + x)), data = d)
  long <- data.frame(y = c(d$a, d$b), x = d$x, k = gl(2, 400))
  expect_equal(as.numeric(logLik(f)), as.numeric(logLik(stats::lm(y ~ k * x, data = long))), tolerance = 1e-9)
  r <- laplace(model = two(list(mu ~ 1 + x + random(1 | g))), data = d)
  expect_identical(convergence(r)@state, "boundary")
  expect_match(convergence(r)@reason, "`mu[b]:random(1 | g):sigma`", fixed = TRUE)
})

test_that("comparisons with equations of their own are printed once each", {
  load_distribs(file = laws)
  of <- function(...) {
    m <- laplace_model(response = pain, distrib = ordinal_distrib(parallel = FALSE), formula = list(...))
    f <- fitted_or_skip(model = m, data = e)
    lines <- utils::capture.output(print(summary(f)))
    expect_true(any(nzchar(utils::capture.output(print(f)))))
    list(titles = sub(", .* of", "", grep("^--- mu", lines, value = TRUE)), constants = sum(grepl("^ +\\(Intercept\\) +-?[0-9]|^ +k = [a-z]+ +-?[0-9]", lines)))
  }
  expect_identical(of(mu[1] ~ 1 + x, mu[2] ~ 1, mu[3] ~ 1 + sex), list(titles = paste0("--- mu[", 1:3, "] P(Y <= ", c("none", "mild", "strong"), ")"), constants = 3L))
  expect_identical(of(mu ~ 1, mu[2] ~ 1 + x), list(titles = c("--- mu P(Y <= k)", "--- mu[2] P(Y <= mild)"), constants = 3L))
})

test_that("a comparison is written with the names of the categories", {
  names <- c("Low", "Medium", "4")
  expect_identical(with_category_names("logit link of P(Y > 1)", names), "logit link of P(Y > Low)")
  expect_identical(with_category_names("probit link of P(Y = 3 | Y = 2 or 3)", names), "probit link of P(Y = 4 | Y = Medium or 4)")
  expect_identical(with_category_names("logit link", names), "logit link")
})
