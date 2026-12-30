test_that("linear combinations of a Gaussian regression are those of least squares", {
  skip_without_library()
  d <- data.frame(region = factor(rep(c("A", "B", "C"), 20)), x = seq(0, 1, length.out = 60))
  set.seed(3)
  d$y <- 1 + c(0, 0.5, 0.8)[d$region] + d$x + stats::rnorm(60, sd = 0.4)
  fit <- function(...) laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + region + x), ...), data = d)
  f <- fit()
  l <- stats::lm(y ~ region + x, data = d)
  v <- stats::vcov(l) * l$df.residual / 60  # maximum likelihood divides by the number of rows
  t <- linear_combination(object = f, combinations = list("B - C" = c("mu:regionB" = 1, "mu:regionC" = -1), c("mu:regionB" = 0.5, "mu:x" = 1)))
  w <- rbind(c(0, 1, -1, 0), c(0, 0.5, 0, 1))
  expect_equal(t@table$estimate, drop(w %*% stats::coef(l)), tolerance = 1e-6)
  expect_equal(t@table$se, sqrt(diag(w %*% v %*% t(w))), tolerance = 1e-5)
  expect_equal(t@table$upper - t@table$lower, 2 * stats::qnorm(0.975) * t@table$se)
  expect_identical(rownames(t@table), c("B - C", "0.5 * mu:regionB + mu:x"))
  e <- drop(w %*% stats::coef(l))
  expect_equal(t@joint$wald, sum(e * solve(w %*% v %*% t(w), e)), tolerance = 1e-5)
  expect_identical(t@joint$df, 2L)
  # the third combination follows from the other two
  regions <- list(c("mu:regionB" = 1), c("mu:regionC" = 1), c("mu:regionB" = 1, "mu:regionC" = -1))
  expect_identical(linear_combination(object = f, combinations = regions)@joint$df, 2L)
  expect_output(print(linear_combination(object = f, combinations = regions)), "all equal to 0: wald .*, df 2, p ")
  expect_no_match(paste(utils::capture.output(print(linear_combination(object = f, combinations = regions[1L]))), collapse = " "), "all equal")

  h <- fit(fixed = c("mu:x" = 1))
  held <- linear_combination(object = h, combinations = list(c("mu:x" = 1), c("mu:regionB" = 1, "mu:x" = 1)))
  expect_equal(held@table$se[2L], sqrt(vcov(h)["mu:regionB", "mu:regionB"]))
  expect_identical(c(held@table$se[1L], held@table$wald[1L]), c(0, NA))

  d$twice <- 2 * d$x
  g <- suppressWarnings(laplace(
    model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + twice)), data = d
  ))
  expect_error(linear_combination(object = g, combinations = c("mu:twice" = 1)), "`mu:twice` has no estimate", fixed = TRUE)

  expect_error(linear_combination(object = f, combinations = list(c("mu:regionb" = 1))), "Did you mean `mu:regionB`", fixed = TRUE)
  expect_error(linear_combination(object = f, combinations = list(c(1, -1))), "with the names of coefficients", fixed = TRUE)
  expect_error(linear_combination(object = f, combinations = list(c("mu:x" = 1, "mu:x" = 2))), "written twice", fixed = TRUE)
})

test_that("a combination with random effects and smooths is the one of the whole covariance matrix", {
  skip_without_library()
  set.seed(4)
  d <- data.frame(g = gl(12, 10), x = stats::runif(120))
  d$y <- stats::rnorm(12)[d$g] + sin(5 * d$x) + stats::rnorm(120, sd = 0.3)
  f <- laplace(
    model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + s(x) + random(1 | g))),
    data = d, outer_criterion = reml()
  )
  names <- grep("random", names(coef(f, all = TRUE)), value = TRUE)[1:2]
  w <- list(stats::setNames(c(1, -1), names), stats::setNames(c(1, 0.5), c("mu:(Intercept)", names[1L])))
  for (covariance in list(full_covariance(), conditional_covariance())) {
    v <- vcov(f, all = TRUE, covariance = covariance)
    se <- vapply(w, function(one) sqrt(drop(one %*% v[names(one), names(one)] %*% one)), 0)
    expect_equal(linear_combination(object = f, combinations = w, covariance = covariance)@table$se, se, tolerance = 1e-6)
  }
  ml <- laplace(
    model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + random(1 | g))), data = d
  )
  expect_error(
    linear_combination(object = ml, combinations = c("mu:x" = 1), covariance = conditional_covariance()),
    "`conditional_covariance()` has no variance of `mu:x`", fixed = TRUE
  )
})

test_that("coefficients that go to infinity have no standard error, and a finite sum of them has one", {
  skip_without_library()
  set.seed(5)
  d <- data.frame(g = gl(3, 40, labels = c("a", "b", "c")), x = stats::rnorm(120))
  d$y <- ifelse(d$g == "a", 0, stats::rpois(120, 3))
  fit <- function(data) laplace(model = laplace_model(response = y, distrib = poisson_distrib(), formula = list(mu ~ 1 + g + x)), data = data)
  f <- fit(d)
  t <- summary(f)@coefficients
  expect_identical(t$state, c("to_minus_infinity", "to_plus_infinity", "to_plus_infinity", "estimated"))
  expect_true(all(is.finite(t$estimate)))
  expect_identical(is.na(t$se), c(TRUE, TRUE, TRUE, FALSE))
  expect_identical(is.na(t$p), c(TRUE, TRUE, TRUE, FALSE))
  expect_identical(convergence(f)@state, "converged")
  # without the rows of the first level
  l <- fit(droplevels(d[d$g != "a", ]))
  s <- linear_combination(object = f, combinations = list(
    b = c("mu:(Intercept)" = 1, "mu:gb" = 1), "c - b" = c("mu:gc" = 1, "mu:gb" = -1), alone = c("mu:gb" = 1), x = c("mu:x" = 1, "mu:gb" = 0)
  ))@table
  expect_equal(s$estimate[1:2], unname(coef(l)[c("mu:(Intercept)", "mu:gc")]), tolerance = 1e-4)
  expect_equal(s$se[c(1L, 2L, 4L)], unname(sqrt(diag(vcov(l))))[1:3], tolerance = 1e-3)
  expect_identical(is.na(s$se), c(FALSE, FALSE, TRUE, FALSE))
})
