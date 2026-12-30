# Prediction intervals, against the integral over the Gaussian law of the estimates computed in R.
skip_if(is.null(getOption("laplace.library")), "the compiled library is not given")

set.seed(12)
d <- data.frame(x = runif(40))
d$y <- 1 + d$x + rnorm(40)
d$k <- rpois(40, exp(1 + d$x))
new <- data.frame(x = c(0.1, 0.8))

test_that("a prediction interval counts the uncertainty of the estimates", {
  held <- laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x), fixed = c("sigma:(Intercept)" = 0)), data = d)
  p <- predict(held, newdata = new, interval = list(confidence_interval(), prediction_interval(level = 0.9)))
  expect_identical(tail(names(p), 2L), c("response.lower", "response.upper"))
  half <- qnorm(0.95) * sqrt(1 + p$mu.se^2)
  expect_equal(p$response.lower, p$mu - half, tolerance = 1e-5)
  expect_equal(p$response.upper, p$mu + half, tolerance = 1e-5)
  expect_identical(names(predict(held, interval = prediction_interval())), c("mu", "sigma", "response.lower", "response.upper"))

  counts <- laplace(model = laplace_model(response = k, distrib = poisson_distrib(), formula = list(mu ~ 1 + x)), data = d)
  q <- predict(counts, newdata = new, what = parameter_values(link_scale = TRUE), interval = list(prediction_interval(level = 0.8), confidence_interval()))
  below <- function(at, i) {
    integrate(function(z) dnorm(z) * ppois(at, exp(q[["link(mu)"]][i] + z * q[["link(mu).se"]][i])), -8, 8, rel.tol = 1e-9)$value
  }
  for (i in 1:2) {
    expect_true(below(q$response.lower[i], i) >= 0.1 && below(q$response.lower[i] - 1, i) < 0.1)
    expect_true(below(q$response.upper[i], i) >= 0.9 && below(q$response.upper[i] - 1, i) < 0.9)
  }

  expect_error(predict(held, interval = list(prediction_interval(), prediction_interval())), "has two `prediction_interval()`", fixed = TRUE)
  expect_error(predict(held, effects = averaged_effects(), interval = prediction_interval()), "`averaged_effects()` has no", fixed = TRUE)
  expect_error(predict(held, interval = 0.9), "`prediction_interval()`", fixed = TRUE)
})
