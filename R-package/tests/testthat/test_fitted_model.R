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
    curvatures = data.frame(matrix = c("coefficients", "criterion"), positive_definite = c(0, 1)), boundary = data.frame(), at_kink = data.frame(coefficient = character(0)),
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
    "Laplace fit of `y`",
    "gaussian1 distrib",
    "observations: 24", "converged: yes", "outer criterion: ml()", "sparse criterion: bic()",
    "",
    ruled("mu, identity link"),
    "  (Intercept)    10.00",
    "  x               0.50  (held)",
    "  v               2.00",
    "  w                 NA  a linear combination of the others",
    "  s(z)           lambda 3.1",
    "  random(1 | g)  gaussian1 distrib, sigma 0.412, 3 levels",
    "  lasso(X)       lambda 2",
    "    X2            1.25",
    "    1 of 2 coefficients is 0",
    "", "",
    ruled("sigma, log link"),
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
    "Laplace fit of `y`",
    "student_t1 distrib",
    "observations: 24", "converged: no", "  The budget of 3 iterations is spent.", "outer criterion: ml()",
    "",
    ruled("mu, identity link"),
    "  nl()",
    "    A, identity link",
    "      (Intercept)    3.00",
    "      x              0.50",
    "    k, identity link",
    "      (Intercept)    0.25",
    "      random(1 | g)  gaussian1 distrib, in block `u`, sigma 0.3, 3 levels",
    "", "",
    ruled("sigma, log link"),
    "  (Intercept)    -1",
    "  x              = mu:nl():A:x",
    "  random(1 | g)  gaussian1 distrib, in block `u`, sigma 0.2, 3 levels",
    "", "",
    ruled("nu = 4"),
    "", "",
    ruled("random effects of `g` (block `u`), gaussian copula"),
    "  cor[mu:nl():k:(Intercept), sigma:(Intercept)]  0.7"
  ))
  expect_length(coef(f), 4L)
  expect_length(coef(f, all = TRUE), 10L)
})

test_that("a block has its title after three dashes, and a time the unit of its size", {
  expect_identical(c(ruled("mu, log link"), ruled("")), c("--- mu, log link", "---"))
  expect_identical(
    vapply(c(5e-9, 4e-5, 0.0031, 0.9996, 2.13, 59.96, 302.7, 3723.5, 7200), seconds_text, ""),
    c("5 ns", "40 \u00b5s", "3 ms", "1.0 s", "2.1 s", "1m 0.0s", "5m 2.7s", "1h 2m 3.5s", "2h 0m 0.0s")
  )
})

test_that("convergence() says how well the points integrate", {
  local_mocked_bindings(ask_fit = answer)
  k <- convergence(fit_with(mixed, mixed_answers))
  expect_false(any(grepl("integral", capture.output(print(k)))))
  k@integral <- data.frame(points = 15, check_points = 31, log_likelihood_change = 0.000214)
  expect_true(all(c("                                  points  change with 31 points", "  integral of the random effects      15                0.00021") %in% capture.output(print(k))))
})

test_that("convergence()", {
  local_mocked_bindings(ask_fit = answer)
  k <- convergence(fit_with(mixed, mixed_answers))
  expect_identical(k@state, "converged")
  expect_identical(utils::capture.output(print(k)), c(
    "converged: yes",
    "",
    "                       steps  gain left  limit  maximum",
    "  marginal likelihood      6      1e-09  1e-08      yes",
    "  coefficients             9      2e-14  1e-08       no",
    "",
    "                          estimate     state",
    "  mu:random(1 | g):sigma    0.4123  boundary",
    "",
    "elapsed time: 500 ms"
  ))
  stopped <- mixed_answers
  stopped$certificate <- ended("not_converged", "The search was stopped.", 1)
  k <- convergence(fit_with(mixed, stopped))
  expect_true(k@stopped)
  expect_match(k@reason, "`progress`", fixed = TRUE)
  expect_identical(utils::capture.output(print(k))[1L], "converged: no, stopped by `progress`")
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
  ), by_column = data.frame(grouping = "g", equation = "mu", term = "random(1 | g)", column = "1", degrees_of_freedom = 1.5))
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
  expect_identical(text[c(7L, 10L, 13L, 16L, 20L)], c(
    "intervals: conditional_covariance()",
    "                 estimate   se  wald        p   lower    upper", "  v                2.0000  0.1    20  < 1e-16  1.8040   2.1960",
    "  s(z)           edf 4.25", "    sigma          0.4123  0.1                 0.3389   0.5016"
  ))
  expect_identical(text[c(15L, 18L, 21L)], c("", "", ""))
  expect_identical(utils::tail(text, 4L), c(
    "log-likelihood", "  marginal:    -20 (df = 5)", "  conditional: -10 (df = 7)", "elapsed time: 500 ms"
  ))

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

test_that("the title of an equation says what a partial correlation is given", {
  expect_identical(equation_title("mu", "log link"), "mu, log link")
  expect_identical(equation_title("cor[c, d]", "rhobit link given a, b"), "cor[c, d | a, b], rhobit link")
  links <- correlation_parameters(toeplitz_matrix(), c("a", "b", "c", "d"))
  expect_identical(unname(mapply(equation_title, names(links), links)), c(
    "cor[lag 1], rhobit link", "cor[lag 2 | lag 1], rhobit link", "cor[lag 3 | lag 1, lag 2], rhobit link"
  ))
})

test_that("each number of a graph has the name of its pair, whatever the order of the edges", {
  g <- graph_matrix(edges = list(c("c", "b"), c("a", "b")))
  expect_identical(correlation_parameters(g, c("a", "b", "c")), c("cor[a, b]" = "Cholesky scale", "cor[b, c]" = "Cholesky scale given a"))
  # the library numbers also the only one of a graph
  expect_identical(correlation_in_library("cor[b, c]", c("cor[a, b]", "cor[b, c]"), TRUE), "correlation[2]")
  expect_identical(correlation_in_library("cor[b, c]", "cor[b, c]", TRUE), "correlation[1]")
  expect_identical(correlation_in_library("cor[a, b]", "cor[a, b]"), "correlation")
})

test_that("the partial correlations of a Toeplitz matrix from the correlation at each distance", {
  expect_equal(free_lag_correlations(c(0.6, 0.5)), atanh(c(0.6, (0.5 - 0.36) / (1 - 0.36))))
  expect_null(free_lag_correlations(c(0.9, -0.9)))
})

test_that("the standard errors of a matrix from its Cholesky factor", {
  theta <- c(0.2, -0.4, 0.1, 0.7, 0.3, -0.5)
  h <- 1e-6
  for (k in seq_along(theta)) {
    of <- function(x, what) vapply(cholesky_entries(as.list(x), function(p, q) as.numeric(p == k && q == k)), function(e) e[[what]], 0)
    step <- h * (seq_along(theta) == k)
    expect_equal(of(theta, "se"), abs(of(theta + step, "value") - of(theta - step, "value")) / (2 * h), tolerance = 1e-8)
  }
  l <- matrix(c(exp(0.2), -0.4, 0.7, 0, exp(0.1), 0.3, 0, 0, exp(-0.5)), 3L)
  s <- l %*% t(l)
  expect_equal(of(theta, "value"), s[upper.tri(s, diag = TRUE)])
  expect_equal(cholesky_numbers(of(theta, "value")), theta)
  expect_null(cholesky_numbers(c(1, 2, 1)))
})

test_that("averages over the effects that are infinite", {
  table <- list(mean = c(1, 2, Inf, NaN), mean.simulation_error = c(0.1, Inf, NaN, NaN))
  drawn <- list(
    variance = c(1, 2, 3, 4), variance.simulation_error = c(0.1, 0.2, 0.3, 0.4),
    "quantile(0.9)" = c(1, 2, 3, 4)
  )
  expect_identical(without_moments(drawn, table), list(
    variance = c(1, Inf, NaN, NaN), variance.simulation_error = c(0.1, NaN, NaN, NaN), "quantile(0.9)" = c(1, 2, 3, 4)
  ))
  # normal effects read by one equation have no error of simulation
  expect_identical(without_moments(drawn, list(mean = c(1, 2, 3, 4))), drawn)
  expect_identical(
    names(without_moments(list("variance(a)" = 1, "standard_deviation(a)" = 1), list("mean(a)" = Inf, "mean(a).simulation_error" = NaN))),
    c("variance(a)", "standard_deviation(a)")
  )
  expect_identical(without_moments(list("variance(a)" = 1), list("mean(a)" = Inf))[[1L]], NaN)
  expect_warning(
    warn_infinite_averages(data.frame(mu = c(1, Inf, NaN), sigma = 1), "`predict()`"),
    "infinite or does not exist for `mu` (2 rows).", fixed = TRUE
  )
  expect_silent(warn_infinite_averages(data.frame(mu = 1:3), "`predict()`"))
})

test_that("correlations that are 0 because an effect goes to 0 are not a singular matrix", {
  v <- list(params = c("cor[a, b]" = "", "cor[a, c]" = ""), domains = list("cor[a, b]" = list(together = TRUE), "cor[a, c]" = list(together = TRUE)))
  values <- function(estimate) {
    list(hyper = data.frame(name = c("u:cor[a, b]", "u:cor[a, c]"), estimate = c(0.3, estimate), state = c("estimated", "boundary")))
  }
  expect_false(has_singular_matrix(v, "u", values(0)))
  expect_true(has_singular_matrix(v, "u", values(0.99)))
})
