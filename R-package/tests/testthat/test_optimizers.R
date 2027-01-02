test_that("an optimizer keeps its settings, and the library gets those with a value", {
  o <- bfgs_optimizer(tolerance = 1e-7, max_iterations = 500)
  expect_s3_class(o, "laplace_optimizer")
  sent <- laplace:::describe_optimizer(o)
  expect_identical(sent$kind, "bfgs")
  expect_identical(sent[c("tolerance", "max_iterations", "curvature")], list(tolerance = 1e-7, max_iterations = 500, curvature = 0.9))
  expect_identical(names(laplace:::describe_optimizer(newton_optimizer())), c("kind", "eigen_floor", "max_modified_step", "modified_step_growth", "sufficient_decrease"))
  expect_identical(laplace:::describe_optimizer(newton_optimizer(max_step = 2))$max_step, 2)
  expect_null(laplace:::describe_optimizer(NULL))
})

test_that("every optimizer has a function with the name of the library", {
  kinds <- c(
    "newton", "trust_region", "bfgs", "lbfgs", "conjugate_gradient", "barzilai_borwein", "gradient_descent", "adam", "bundle", "nelder_mead",
    "compass", "brent", "proximal_newton", "proximal_gradient"
  )
  for (kind in kinds) {
    made <- getExportedValue("laplace", paste0(kind, "_optimizer"))(max_iterations = 7)
    expect_identical(laplace:::describe_optimizer(made)[1:2], list(kind = kind, max_iterations = 7))
  }
})

test_that("a wrong setting is refused by the optimizer itself", {
  expect_error(bfgs_optimizer(curvature = 1), "`curvature`", fixed = TRUE, class = "laplace_error_invalid_value")
  expect_error(bfgs_optimizer(curvature = NULL), "`curvature` cannot be `NULL`", fixed = TRUE, class = "laplace_error_invalid_value")
  expect_error(lbfgs_optimizer(memory = 2.5), "`memory` must be a whole number", fixed = TRUE, class = "laplace_error_invalid_value")
  expect_error(adam_optimizer(learning_rate = 0), "`learning_rate`", fixed = TRUE, class = "laplace_error_invalid_value")
  expect_error(nelder_mead_optimizer(adaptive_coefficients = "yes"), "`adaptive_coefficients`", fixed = TRUE, class = "laplace_error_invalid_value")
  expect_error(newton_optimizer(max_step = -Inf), "`max_step`", fixed = TRUE, class = "laplace_error_invalid_value")
  expect_error(laplace_control(outer_optimizer = "bfgs"), "bfgs_optimizer()", fixed = TRUE)
})
