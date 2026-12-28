# What a fitted model says, from answers of the library written here by hand: no number comes from a fit.

n <- 24L
d <- list(
  y = as.double(1:n), x = sin(1:n), v = cos(2 * (1:n)), w = 2 * cos(2 * (1:n)), z = cos(1:n), u = sin(3 * (1:n)),
  g = factor(rep(c("a", "b", "c"), n / 3)), X = matrix(sin(2:(2 * n + 1)), n)
)
# A fit whose questions are answered by `answers`, a list of lists of tables by the name of the question.
fit_with <- function(m, answers, ..., data = d) {
  r <- fit_request(model = m, data = data, ..., where = "`test()`")
  marginal_fit_class(
    model = m, call = quote(laplace()), options = list(outer_criterion = ml(), sparse_criterion = r$rule), data = r$data,
    names = r$names, versions = "0", handle = list2env(list(answers = answers))
  )
}
answer <- function(f, question, ..., data = NULL, where = NULL) f@handle$answers[[question]]
ended <- function(state = "converged", reason = "", stopped = 0) {
  list(
    summary = data.frame(
      name = c("state", "reason", "stopped_by_request", "route", "starts_tried", "elapsed_seconds"),
      text = c(state, reason, "", "marginal_criterion", "", ""), number = c(NA, NA, stopped, NA, 1, 0.5)
    ),
    searches = data.frame(
      search = c("criterion", "coefficients"), status = "converged", value = 1, decrement = c(1e-9, 2e-14), tolerance = 1e-8,
      iterations = c(6, 9)
    ),
    curvatures = data.frame(), boundary = data.frame(), at_kink = data.frame(coefficient = character(0)),
    events = data.frame(text = character(0))
  )
}
plan <- function(remarks = character(0)) list(rows = data.frame(row = 1:n), remarks = data.frame(text = remarks))
coefs <- function(equation, term, label, estimate, state = "estimated") {
  list(coefficients = data.frame(
    equation = equation, term = term, label = label, estimate = estimate, standard_error = 0.1, role = "integrated", state = state,
    held_because = ""
  ))
}
hypers <- function(equation, term, name, estimate, state = "estimated") {
  list(hyperparameters = data.frame(
    equation = equation, term = term, part = "", name = name, estimate = estimate, standard_error = 0.1,
    free_estimate = log(estimate), free_standard_error = 0.1, state = state
  ))
}

mixed <- laplace_model(
  response = y, distrib = gaussian1_distrib(),
  formula = list(mu ~ 1 + x + v + w + s(z) + random(1 | g) + lasso(X, n_lambda = 5), sigma ~ 1), fixed = c("mu:x" = 0.5)
)
# the library has the groups after the rest, and no order that R could rely on
mixed_answers <- list(
  coefficients = coefs(
    c("sigma", rep("mu", 9)),
    c("intercept", "random(1 | g)", "random(1 | g)", "random(1 | g)", "lasso(X)", "lasso(X)", "s(z)", "linear(x, v, w)", "linear(x, v, w)", "intercept"),
    c("intercept", "g[a]", "g[b]", "g[c]", "X1", "X2", "basis[1]", "x", "v", "intercept"),
    c(-0.75, 0.1, 0.2, -0.3, 0, 1.25, 7, 0.5, 2, 10), c(rep("estimated", 4), "at_kink", rep("estimated", 2), "held", rep("estimated", 2))
  ),
  hyperparameters = hypers(
    "mu", c("random(1 | g)", "s(z)", "lasso(X)"), c("sd", "lambda", "lambda"), c(0.4123, 3.1, 2), c("boundary", "estimated", "estimated")
  ),
  certificate = ended(), plan = plan("One remark of the library.")
)

test_that("coef(), nobs() and formula()", {
  local_mocked_bindings(ask_fit = answer)
  f <- fit_with(mixed, mixed_answers)
  expect_identical(
    coef(f),
    c("mu:(Intercept)" = 10, "mu:x" = 0.5, "mu:v" = 2, "mu:w" = NA, "mu:lasso(X):X1" = 0, "mu:lasso(X):X2" = 1.25, "sigma:(Intercept)" = -0.75)
  )
  all <- coef(f, all = TRUE)
  expect_identical(all[names(coef(f))], coef(f))
  expect_identical(
    setdiff(names(all), names(coef(f))),
    c("mu:s(z):basis[1]", paste0("mu:random(1 | g):(Intercept)[", c("a", "b", "c"), "]"))
  )
  expect_identical(all[["mu:random(1 | g):(Intercept)[b]"]], 0.2)
  expect_identical(nobs(f), n)
  expect_identical(formula(f), mixed@formula)
  expect_error(coef(f, al = TRUE), class = "laplace_error_unknown_argument")
  strange <- mixed_answers
  strange$coefficients$coefficients$equation[8L] <- "tau"
  expect_error(coef(fit_with(mixed, strange)), "no name", class = "laplace_error_internal_error")
})

test_that("print() of a fit", {
  local_mocked_bindings(ask_fit = answer)
  expect_identical(utils::capture.output(print(fit_with(mixed, mixed_answers))), c(
    "Laplace fit of `y`, gaussian1 distrib, 24 rows",
    "converged: yes      outer criterion: ml()      sparse criterion: bic()",
    "",
    "mu, identity link",
    "  (Intercept)    10.00",
    "  x               0.50  (held)",
    "  v               2.00",
    "  w                 NA  a linear combination of the others",
    "  s(z)           lambda 3.1",
    "  random(1 | g)  sigma 0.412 (at the end of its domain), 3 levels",
    "  lasso(X)       lambda 2",
    "    X1            0.00",
    "    X2            1.25",
    "",
    "sigma, log link",
    "  (Intercept)  -0.75"
  ))
})

test_that("print() goes inside the terms, the blocks and the shared quantities", {
  local_mocked_bindings(ask_fit = answer)
  m <- laplace_model(
    response = y, distrib = fixed_distrib(distrib = student_t1_distrib(), values = c(nu = 4)),
    formula = list(
      mu ~ 0 + nl(fn = ~ A * exp(-k * z), subformulas = list(A ~ 1 + x, k ~ 1 + random(1 | g, block = "u"))),
      sigma ~ 1 + x + random(1 | g, block = "u")
    ),
    shared = list(c("mu:nl():A:x", "sigma:x"))
  )
  block <- "mu:nl():k:(Intercept)"
  f <- fit_with(m, list(
    coefficients = coefs(
      c("mu.A", "mu.k", "sigma", "mu:nl():A:x", rep("", 6)),
      c(rep("intercept", 3), "linear(x)", rep("u", 6)),
      c(rep("intercept", 3), "x", paste0("g[", rep(c("a", "b", "c"), each = 2), "], ", c(block, "sigma:(Intercept)"))),
      c(3, 0.25, -1, 0.5, 1:6 / 10)
    ),
    hyperparameters = hypers("", "u", c(paste0("sd[", block, "]"), "sd[sigma:(Intercept)]", "correlation"), c(0.3, 0.2, 0.7)),
    certificate = ended("not_converged", "The budget of 3 iterations is spent."), plan = plan()
  ))
  expect_identical(utils::capture.output(print(f)), c(
    "Laplace fit of `y`, student_t1 distrib, 24 rows",
    "converged: no      outer criterion: ml()",
    "  The budget of 3 iterations is spent.",
    "",
    "mu, identity link",
    "  nl()",
    "    A, identity link",
    "      (Intercept)    3.00",
    "      x              0.50",
    "    k, identity link",
    "      (Intercept)    0.25",
    "      random(1 | g)  in block `u`, sigma 0.3, 3 levels",
    "",
    "sigma, log link",
    "  (Intercept)    -1",
    "  x              = mu:nl():A:x",
    "  random(1 | g)  in block `u`, sigma 0.2, 3 levels",
    "",
    "nu = 4",
    "",
    "block `u`  correlation 0.7"
  ))
  expect_length(coef(f), 4L)
  expect_length(coef(f, all = TRUE), 10L)
})

test_that("convergence()", {
  local_mocked_bindings(ask_fit = answer)
  k <- convergence(fit_with(mixed, mixed_answers))
  expect_identical(k@state, "converged")
  expect_identical(utils::capture.output(print(k)), c(
    "converged: yes",
    "maximization of the marginal likelihood: 6 steps, gain expected from another step 1e-09 (limit 1e-08)",
    "maximization of the likelihood over the coefficients: 9 steps, gain expected from another step 2e-14 (limit 1e-08)",
    "time: 0.50 s"
  ))
  stopped <- mixed_answers
  stopped$certificate <- ended("not_converged", "The search was stopped.", 1)
  k <- convergence(fit_with(mixed, stopped))
  expect_true(k@stopped)
  expect_match(k@reason, "`progress`", fixed = TRUE)
  expect_error(convergence(1), class = "laplace_error_invalid_value")
})

test_that("summary()", {
  local_mocked_bindings(ask_fit = answer)
  answers <- mixed_answers
  answers$information_criteria <- list(information_criteria = data.frame(
    criterion = c("conditional_aic", "conditional_aic_corrected", "conditional_bic", "marginal_aic", "marginal_bic"),
    log_likelihood = c(-10, -10, -10, -20, -20), degrees_of_freedom = c(7, 8, 7, 5, 5),
    value = c(34, 36, 20 + 7 * log(24), 50, 40 + 5 * log(24))
  ))
  answers$degrees_of_freedom <- list(degrees_of_freedom = data.frame(
    equation = c("mu", "mu", "mu", ""), term = c("intercept", "s(z)", "random(1 | g)", "total"), degrees_of_freedom = c(1, 4.25, 1.5, 7)
  ))
  f <- fit_with(mixed, answers)
  s <- summary(f, covariance = conditional_covariance())
  t <- s@coefficients
  expect_identical(t$name, names(coef(f)))
  expect_identical(t$estimate, unname(coef(f)))
  row <- t[t$name == "mu:v", ]
  expect_equal(c(row$wald, row$lower, row$upper), 2 / 0.1 * c(1, 0, 0) + c(0, 2 - 1.959964 * 0.1, 2 + 1.959964 * 0.1), tolerance = 1e-6)
  expect_true(all(is.na(t[grepl("lasso", t$name), c("wald", "p", "lower", "upper")])))
  h <- s@hyperparameters
  expect_equal(h$lower[h$name == "mu:s(z):lambda"], 3.1 * exp(-1.959964 * 0.1), tolerance = 1e-6)
  text <- utils::capture.output(print(s))
  expect_identical(text[c(5L, 8L, 11L, 15L)], c(
    "                 estimate   se  wald        p   lower    upper", "  v                2.0000  0.1    20  < 1e-16  1.8040   2.1960",
    "  s(z)           edf 4.25", "    sigma          0.4123  0.1                 0.3389   0.5016  (at the end of its domain)"
  ))
  expect_identical(text[c(10L, 13L, 16L)], c("", "", ""))
  expect_identical(utils::tail(text, 2L), c("log-likelihood, marginal: -20 (df = 5)", "fitted in 0.50 s"))

  expect_identical(as.numeric(logLik(f)), -20)
  expect_identical(attributes(logLik(f))[c("df", "nobs", "likelihood")], list(df = 5, nobs = n, likelihood = "marginal"))
  expect_identical(utils::capture.output(print(logLik(f, marginal = FALSE))), "log-likelihood, conditional: -10 (df = 7)")
  expect_equal(c(AIC(f), AIC(f, k = 3), AIC(f, marginal = FALSE), AIC(f, marginal = FALSE, corrected = FALSE)), c(50, 55, 36, 34))
  expect_equal(c(BIC(f), BIC(f, observations = 100)), 40 + 5 * log(c(24, 100)))
  both <- AIC(f, g = f)
  expect_identical(dim(both), c(2L, 3L))
  expect_error(AIC(f, 1), "`1` is not a model", class = "laplace_error_invalid_value")
  other <- fit_with(update(mixed, response = z), answers)
  expect_error(AIC(f, other), "responses", class = "laplace_error_not_applicable")

  e <- random_effects(f)
  expect_identical(e[2L, 1:4], data.frame(grouping = "g", level = "b", parameter = "mu", column = "(Intercept)", row.names = 2L))
  expect_identical(e$estimate, c(0.1, 0.2, -0.3))
})

test_that("vcov() gives the coefficients of coef() in their order", {
  local_mocked_bindings(ask_fit = answer)
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + random(1 | g), sigma ~ 1))
  answers <- list(
    coefficients = coefs(c("mu", "mu", "sigma", rep("mu", 3)), c("intercept", "linear(x)", "intercept", rep("random(1 | g)", 3)),
                         c("intercept", "x", "intercept", "g[a]", "g[b]", "g[c]"), 1:6),
    hyperparameters = hypers("mu", "random(1 | g)", "sd", 0.5), certificate = ended(), plan = plan(),
    covariance = list(
      names = data.frame(equation = c("sigma", "mu", "mu"), term = c("intercept", "linear(x)", "intercept"),
                         label = c("intercept", "x", "intercept")),
      values = as.data.frame(matrix(1:9, 3))
    )
  )
  answers$coefficients$coefficients$role[1:3] <- "on_criterion"
  names <- c("mu:(Intercept)", "mu:x", "sigma:(Intercept)")
  expect_equal(vcov(fit_with(m, answers)), matrix(1:9, 3)[3:1, 3:1] |> `dimnames<-`(list(names, names)))
  expect_identical(dim(vcov(fit_with(m, answers), covariance = conditional_covariance())), c(0L, 0L))
  answers$certificate <- ended("not_converged", "The budget is spent.")
  expect_error(vcov(fit_with(m, answers)), "did not converge", class = "laplace_error_not_applicable")
})

test_that("predict() and fitted()", {
  asked <- NULL
  local_mocked_bindings(ask_fit = function(f, question, ..., data = NULL, where = NULL) {
    asked <<- list(question = question, ..., data = data)
    rows <- if (is.null(data)) n else data$rows
    k <- list(data.frame(mu = as.double(seq_len(rows)), sigma = 1, "link(mu)" = 2, "link(sigma)" = 3, check.names = FALSE))
    stats::setNames(k, question)
  })
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + v + w + random(1 | g), sigma ~ 1))
  f <- fit_with(m, list())
  expect_identical(names(fitted(f)), c("mu", "sigma"))
  expect_identical(asked$question, "fitted_values")
  p <- predict(f, what = list(parameter_values(names = "mu", link_scale = TRUE), parameter_values(names = "mu")))
  expect_identical(names(p), c("link(mu)", "mu"))
  expect_identical(asked$quantities, list("link_values", "parameters"))
  new <- data.frame(v = c(1, 1), w = c(2, 3), g = "a", row.names = c("one", "two"))
  expect_warning(p <- predict(f, newdata = new), "1 row of `newdata` is `NA` in `mu`", class = "laplace_warning_left_out")
  expect_identical(p, data.frame(mu = c(1, NA), sigma = 1, row.names = c("one", "two")))
  expect_identical(asked[c("effects", "new_levels")], list(effects = "conditional", new_levels = "refuse"))
  suppressWarnings(predict(f, newdata = new, effects = zero_effects()))
  expect_identical(asked[c("effects", "new_levels")], list(effects = "at_zero", new_levels = "at_zero"))
  expect_error(predict(f, newdata = new[1:2]), "`g`", class = "laplace_error")
  expect_error(predict(f, what = parameter_values(names = "nu")), "`nu` is not a parameter", class = "laplace_error_unknown_name")
  expect_error(predict(f, interval = 0.95), "`confidence_interval()`", fixed = TRUE, class = "laplace_error_invalid_value")
})
