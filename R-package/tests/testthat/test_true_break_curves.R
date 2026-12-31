# Break-points by subject, the group lasso and a transformed law, with the compiled library.
skip_if(is.null(getOption("laplace.library")), "the compiled library is not given")

test_that("the curve of a term with break-points, on average and for a subject", {
  set.seed(3)
  e <- data.frame(id = gl(15, 12), t = rep(seq(0, 1, length.out = 12), 15), dose = rep(rep(0:1, each = 12), length.out = 180))
  psi <- 0.5 + stats::rnorm(15, sd = 0.06)[e$id]
  e$y <- 1 + e$t + 3 * pmax(e$t - psi, 0) + stats::rnorm(15, sd = 0.3)[e$id] + stats::rnorm(180, sd = 0.1)
  model <- function(formula) laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(formula))
  f <- laplace(model = model(mu ~ 1 + random(1 | id) + seg(t, subformulas = list(psi[1] ~ 1 + random(1 | id)))), data = e)
  b <- coef(f)
  added <- function(t, u = 0) b[["mu:t"]] * t + b[["mu:seg(t):gamma[1]:(Intercept)"]] * pmax(t - b[["mu:seg(t):psi[1]:(Intercept)"]] - u, 0)
  average <- expect_no_warning(term_curve(f))
  expect_identical(names(average), c("term", "t", "estimate", "se", "lower", "upper"))
  expect_equal(average$estimate, added(average$t), tolerance = 1e-8)
  u <- random_effects(f)
  u <- u[u$level == "3" & u$parameter != "mu", "estimate"]
  own <- expect_no_warning(term_curve(f, newdata = data.frame(id = factor("3"), t = c(0.2, 0.9))))
  expect_equal(own$estimate, added(own$t, u), tolerance = 1e-8)
  expect_true(all(own$se > 0 & own$lower < own$estimate & own$estimate < own$upper))
  # the slope before the break-points and the change after them, by the delta method
  one <- term_curve(f, newdata = data.frame(t = 0.9))
  part <- c("mu:t", "mu:seg(t):gamma[1]:(Intercept)", "mu:seg(t):psi[1]:(Intercept)")
  by <- c(0.9, 0.9 - b[[part[3L]]], -b[[part[2L]]])
  expect_equal(one$se, sqrt(drop(by %*% vcov(f)[part, part] %*% by)), tolerance = 1e-6)
  # the break-points alone have an interval, by the delta method
  g <- laplace(model = model(mu ~ 1 + t + random(1 | id) + seg(t, linear = FALSE, subformulas = list(psi[1] ~ 1 + random(1 | id)))), data = e)
  alone <- expect_no_warning(term_curve(g, newdata = data.frame(t = 0.9)))
  part <- grep("psi|gamma", names(coef(g)), value = TRUE)
  slope <- c(-coef(g)[[part[2L]]], 0.9 - coef(g)[[part[1L]]])
  expect_equal(alone$se, sqrt(drop(slope %*% vcov(g)[part, part] %*% slope)), tolerance = 1e-6)
  new <- data.frame(id = "new", t = c(0.2, 0.9))
  expect_error(predict(f, newdata = new), "`effects = estimated_effects(new_levels = TRUE)`", fixed = TRUE)
  expect_equal(
    predict(f, newdata = new, effects = estimated_effects(new_levels = TRUE))$mu, b[["mu:(Intercept)"]] + added(new$t), tolerance = 1e-8
  )
  expect_s3_class(suppressWarnings(plot(f, what = curve_plot())), "ggplot")
  expect_true(is.finite(AIC(f)))
  v <- vcov(f)
  expect_identical(rownames(v), names(b))
  expect_equal(unname(sqrt(diag(v))), summary(f)@coefficients$se, tolerance = 1e-10)
  expect_error(vcov(f, all = TRUE), class = "laplace_error")
  # a position that depends on another variable needs its values
  f <- laplace(model = model(mu ~ 1 + seg(t, subformulas = list(psi[1] ~ 1 + dose + random(1 | id)))), data = e)
  expect_error(term_curve(f), "depend on `dose`", fixed = TRUE, class = "laplace_error_missing_argument")
  two <- suppressWarnings(term_curve(f, newdata = data.frame(t = 0.9, dose = 0:1)))
  slope <- coef(f)[["mu:seg(t):gamma[1]:(Intercept)"]]
  expect_equal(diff(two$estimate), -slope * coef(f)[["mu:seg(t):psi[1]:dose"]], tolerance = 1e-8)
})

test_that("standard errors after a group lasso, and the degrees of freedom", {
  set.seed(1)
  e <- data.frame(y = stats::rnorm(120))
  e$X <- matrix(stats::rnorm(480), 120)
  e$y <- e$y + e$X[, 1]
  f <- laplace(
    model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + group_lasso(X, groups = c(1, 1, 2, 2)))),
    data = e, sparse_criterion = cv(nfolds = 3), seed = 1
  )
  s <- summary(f)@coefficients
  on <- grepl("group_lasso", s$name) & s$estimate != 0
  expect_true(any(on) && all(is.finite(s$se[on])))
  expect_true(is.finite(attr(logLik(f), "df")))
})

test_that("the intervals of the average positions can be left to confint()", {
  set.seed(4)
  e <- data.frame(id = gl(10, 8), t = rep(seq(0, 1, length.out = 8), 10))
  e$y <- 1 + 3 * pmax(e$t - (0.5 + stats::rnorm(10, sd = 0.06)[e$id]), 0) + stats::rnorm(80, sd = 0.1)
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + seg(t, subformulas = list(psi[1] ~ 1 + random(1 | id)))))
  with <- laplace(model = m, data = e)
  without <- laplace(model = m, data = e, control = laplace_control(break_point_intervals = FALSE))
  expect_equal(coef(without), coef(with), tolerance = 1e-8)
  expect_lt(convergence(without)@seconds, convergence(with)@seconds)
  psi <- "mu:seg(t):psi[1]:(Intercept)"
  expect_equal(confint(without, parm = psi), confint(with, parm = psi), tolerance = 1e-6)
  expect_no_error(summary(without))
})

test_that("the curve of a term with break-points does not read the other columns of its equation", {
  skip_without_library()
  set.seed(5)
  d <- data.frame(age = stats::runif(240, 20, 70), x = stats::rnorm(240), g = gl(3, 1, 240, labels = c("a", "b", "c")))
  d$y <- 2 + 0.1 * d$age - 0.25 * pmax(d$age - 45, 0) + d$x + as.integer(d$g) + stats::rnorm(240, 0, 0.6)
  at <- c(30, 40, 60)
  # the last one has a column that follows from the others
  for (rest in c("1 + x", "1 + g", "0 + g", "1 + g + s(x)", "1 + x * g + poly(x, 3)")) {
    form <- stats::as.formula(paste("mu ~", rest, "+ seg(age)"))
    f <- laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(form)), data = d)
    curve <- term_curve(f, term = "mu:seg(age)", newdata = data.frame(age = at))
    k <- coef(f)
    past <- pmax(at - k[["mu:seg(age):psi[1]:(Intercept)"]], 0)
    expect_equal(curve$estimate, k[["mu:age"]] * at + k[["mu:seg(age):gamma[1]:(Intercept)"]] * past, tolerance = 1e-8)
    # before the break-point the error is that of the slope
    expect_equal(curve$se[1L], 30 * sqrt(vcov(f)["mu:age", "mu:age"]), tolerance = 1e-8)
  }
})
