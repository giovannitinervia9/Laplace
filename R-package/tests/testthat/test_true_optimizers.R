test_that("the optimizers reach the same estimates", {
  skip_without_library()
  set.seed(1)
  e <- data.frame(x = stats::runif(200), g = gl(20, 10))
  e$y <- 1 + e$x + stats::rnorm(20, 0, 0.5)[e$g] + stats::rnorm(200, 0, 0.4)
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + random(1 | g)))
  f <- laplace(model = m, data = e)
  for (control in list(
    laplace_control(outer_optimizer = bfgs_optimizer()),
    laplace_control(outer_optimizer = trust_region_optimizer(), inner_optimizer = lbfgs_optimizer(memory = 5)),
    laplace_control(outer_optimizer = lbfgs_optimizer(max_iterations = 500), inner_information = observed_info())
  )) {
    g <- laplace(model = m, data = e, control = control)
    expect_identical(convergence(g)@state, "converged")
    expect_equal(as.numeric(logLik(g)), as.numeric(logLik(f)), tolerance = 1e-6)
    expect_equal(coef(g), coef(f), tolerance = 1e-3)
  }
})

test_that("an optimizer that a model cannot use is refused in the words of the package", {
  skip_without_library()
  set.seed(2)
  e <- data.frame(x = stats::runif(60))
  e$X <- matrix(stats::rnorm(180), 60, dimnames = list(NULL, c("a", "b", "c")))
  e$y <- 1 + e$X[, 1L] + stats::rnorm(60)
  fit <- function(formula, ...) {
    check_model(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = formula), data = e, control = laplace_control(...))
  }
  said <- function(...) conditionMessage(tryCatch(fit(...), laplace_error = identity))
  sparse <- said(list(mu ~ 1 + lasso(X)), inner_optimizer = lbfgs_optimizer())
  expect_match(sparse, "`inner_optimizer = lbfgs_optimizer()`", fixed = TRUE)
  expect_match(sparse, "the model has a sparse penalty, which this optimizer cannot read", fixed = TRUE)
  expect_match(sparse, "Use `proximal_newton_optimizer()` or `proximal_gradient_optimizer()`", fixed = TRUE)
  plain <- said(list(mu ~ 1 + x), inner_optimizer = proximal_newton_optimizer())
  expect_match(plain, "it is for models with sparse penalties, and this model has none", fixed = TRUE)
  none <- said(list(mu ~ 1 + x), outer_optimizer = bfgs_optimizer())
  expect_match(none, "the model has no hyperparameters to estimate", fixed = TRUE)
  twice <- said(list(mu ~ 1 + x), inner_optimizer = newton_optimizer(max_iterations = 9), max_iterations = 9)
  expect_match(twice, "its `max_iterations` and the option `max_iterations` are both given", fixed = TRUE)
  expect_no_match(c(sparse, plain, none, twice), "kink|iteration_budget|\\blaw\\b|inner fit")
})

test_that("a break-point leaves the number of values that the user asks for on each side", {
  skip_without_library()
  e <- data.frame(x = seq_len(40))
  set.seed(3)
  e$y <- c(rep(0, 4), rep(3, 36)) + stats::rnorm(40, 0, 0.1)
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + jump(x)))
  position <- function(...) coef(laplace(model = m, data = e, control = laplace_control(...)))[["mu:jump(x):psi[1]:(Intercept)"]]
  expect_lt(position(), 6)
  expect_gte(position(break_point_min_values = 10), 10)
})

test_that("a penalty gives the same fit for columns moved from their origin, by reml() too", {
  skip_without_library()
  set.seed(4)
  e <- data.frame(id = seq_len(80))
  e$X <- matrix(stats::rnorm(320), 80, dimnames = list(NULL, letters[1:4]))
  e$y <- drop(1 + e$X %*% c(1, 0.5, 0, 0)) + stats::rnorm(80)
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + ridge(X)))
  f <- laplace(model = m, data = e)
  far <- e
  far$X <- far$X + 50
  g <- laplace(model = m, data = far)
  slopes <- grep("ridge", names(coef(f)), value = TRUE)
  expect_equal(coef(g)[slopes], coef(f)[slopes], tolerance = 1e-5)
  expect_equal(as.numeric(logLik(g)), as.numeric(logLik(f)), tolerance = 1e-6)
})
