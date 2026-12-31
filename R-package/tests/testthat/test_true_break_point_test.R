break_data <- function() {
  set.seed(2)
  n <- 200
  d <- data.frame(x = stats::runif(n, 0, 10), z = stats::rnorm(n), g = gl(20, 10))
  d$y <- 1 + 0.5 * d$x - 1.2 * pmax(d$x - 4, 0) + 0.3 * d$z + stats::rnorm(n, sd = 0.7)
  d$w <- ifelse(d$x > 6, 1.5, 0) + stats::rnorm(n, sd = 1.5)
  d
}
of_y <- function(formula, d) laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(formula)), data = d)
of_w <- function(formula, d) laplace(model = laplace_model(response = w, distrib = gaussian1_distrib(), formula = list(formula)), data = d)

test_that("break_point_test() of a slope is the largest score statistic, one row for each number of break-points", {
  skip_without_library()
  d <- break_data()
  t <- break_point_test(object = of_y(mu ~ 1 + z + seg(x, npsi = 2), d))
  expect_identical(t$npsi_null, 0:1)
  expect_identical(t$test, rep("davies_test", 2))
  score <- function(c) {
    e <- stats::resid(stats::lm(y ~ z + x, data = d))
    r <- stats::resid(stats::lm(pmax(x - c, 0) ~ z + x, data = d))
    sum(r * e)^2 / sum(r^2) / mean(e^2)
  }
  expect_equal(t$statistic[1], score(t$psi[1]), tolerance = 1e-6)
  places <- seq(stats::quantile(d$x, 0.05), stats::quantile(d$x, 0.95), length.out = 200)
  expect_gt(t$statistic[1], max(vapply(places, score, 0)) - 0.1)
  expect_true(t$p[1] < 1e-10 && t$p[2] > 0.05)
  one <- break_point_test(object = of_y(mu ~ 1 + z + seg(x), d), npsi = 1)
  expect_equal(one$statistic, t$statistic[2], tolerance = 1e-6)
})

test_that("break_point_test() of a jump uses the bootstrap, and refuses what it cannot test", {
  skip_without_library()
  d <- break_data()
  f <- of_w(mu ~ 1 + jump(x), d)
  t <- break_point_test(object = f, test = bootstrap_test(nsim = 19, seed = 1))
  expect_identical(t, break_point_test(object = f, test = bootstrap_test(nsim = 19, seed = 1)))
  expect_equal(t$p, 0.05)
  expect_identical(t$nsim_used, 19L)
  expect_identical(utils::capture.output(print(t))[1L], "Tests for the number of break-points, bootstrap_test(), 19 samples")
  expect_match(utils::capture.output(print(t))[4L], "^  mu:jump\\(x\\) +0 vs 1 ")
  expect_error(break_point_test(object = f, test = davies_test()), "`davies_test()` is for `seg()` only", fixed = TRUE)
  expect_error(break_point_test(object = f, npsi = 2), "at most 1", fixed = TRUE)
  expect_error(break_point_test(object = f, term = "x"), "must be one of `mu:jump(x)`", fixed = TRUE)
  expect_error(break_point_test(object = of_w(mu ~ 1 + z, d)), "the model has no `seg()`", fixed = TRUE)
  expect_error(bootstrap_test(nsim = 5), "nsim", fixed = TRUE)
})

test_that("the intervals of the position of a common break-point are the values that the test accepts, one row for each piece", {
  skip_without_library()
  d <- break_data()
  psi <- "mu:jump(x):psi[1]:(Intercept)"
  f <- of_w(mu ~ 1 + jump(x), d)
  t <- anova(f)
  expect_identical(rownames(t), "mu:jump(x)")
  expect_match(utils::capture.output(print(t))[4L], "no test: use break_point_test()", fixed = TRUE)
  expect_match(utils::capture.output(print(anova(of_w(mu ~ 1 + x + jump(x), d))["mu:jump(x)", ]))[4L], "no test: use", fixed = TRUE)
  expect_match(utils::capture.output(print(confint(f)))[1L], "likelihood ratio for the positions of the break-points", fixed = TRUE)
  expect_false(any(grepl("0 steps", utils::capture.output(print(convergence(f))), fixed = TRUE)))
  i <- confint(f, parm = psi, test = lr_test())
  o <- sort(d$x)
  rss <- vapply(o[5:195], function(c) sum(stats::resid(stats::lm(d$w ~ d$x > c))^2), 0)
  kept <- 200 * log(rss / min(rss)) <= 7.352
  starts <- which(diff(c(FALSE, kept)) == 1)
  ends <- which(diff(c(kept, FALSE)) == -1)
  expect_equal(i$piece, seq_along(starts))
  expect_equal(i$lower, o[5:195][starts])
  expect_equal(i$upper, o[5:196][ends + 1L])
  default <- confint(f)
  expect_equal(default$lower[default$parameter == psi], i$lower)
  expect_error(confint(f, parm = psi, test = score_test()), "has no derivative there", fixed = TRUE)
  every <- confint(f, test = score_test())
  expect_identical(every$state, ifelse(every$parameter == psi, "no derivative", "found"))
  constant <- confint(f, parm = "mu:(Intercept)", test = lr_test())
  held <- laplace(model = update(f@model, fixed = c("mu:(Intercept)" = constant$upper)), data = d)
  expect_equal(2 * as.numeric(logLik(f) - logLik(held)), stats::qchisq(0.95, 1), tolerance = 1e-3)
  expect_equal(profile(f, parameter = "mu:(Intercept)", points = 5)@interval$upper, constant$upper, tolerance = 1e-5)
  expect_error(profile(f, parameter = psi), "the position of a break-point has no profile", fixed = TRUE)

  g <- of_y(mu ~ 1 + z + seg(x), d)
  psi <- "mu:seg(x):psi[1]:(Intercept)"
  at <- function(c) 200 * log(sum(stats::resid(stats::lm(y ~ z + x + pmax(x - c, 0), data = d))^2))
  i <- confint(g, level = 0.9, test = lr_test())
  expect_identical(i$parameter, names(coef(g)))
  i <- i[i$parameter == psi, ]
  expect_equal(c(at(i$lower), at(i$upper)) - at(i$estimate), rep(stats::qchisq(0.9, df = 1), 2), tolerance = 1e-3)
  expect_gt(nrow(confint(g, test = score_test())), 0)
})
