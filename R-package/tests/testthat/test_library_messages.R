# The sentences of the library as a user reads them.
message_of <- function(code, sentence, remedy = "", unit = "", parameter = "") {
  e <- list(code = code, sentence = sentence, remedy = remedy, parameter = parameter, term = "", column = "", level = "",
            unit = unit, row = 0)
  conditionMessage(error_of(laplace:::stop_library(list(e))))
}

test_that("a distrib that the library does not have is told by what the model asks of it", {
  said <- function(unit) sub("\n.*$", "", message_of("not_compiled", "`x` in the form `y` is not compiled", unit = unit))
  end <- " in this version of the package."
  expect_identical(said("gamma1-response"), paste0("`gamma1_distrib()` cannot be used with `box_cox_response()` or `yeo_johnson_response()`", end))
  expect_identical(said("beta-plain"), paste0("`beta_distrib()` cannot be fitted", end))
  expect_identical(said("pig-latent3"), paste0("`pig_distrib()` cannot be used in `mixture_distrib(components = 3, by = ...)`", end))
  expect_identical(said("mvstudent-scaled"), paste0("`mvstudent_t1_distrib()` cannot be used with `unstructured_matrix()` for the correlation", end))
  expect_match(said("mvgaussian2-unstructured"), "used with `precision = unstructured_matrix()`", fixed = TRUE)
  expect_identical(
    said("gaussian_copula-unstructured-gaussian1-weibull"),
    paste0("a copula of `gaussian1_distrib()` and `weibull_distrib()` cannot be fitted", end)
  )
  expect_match(message_of("not_compiled", "x", unit = "gamma1-response"), "The transform of a response can be negative")
  expect_no_match(message_of("not_compiled", "x", unit = "student_t1-response"), "negative")
  expect_identical(said(""), paste0("the distrib of this model, with all that the model asks of it, cannot be fitted", end))
  units <- c(paste0("poisson-", names(laplace:::uses_of_forms)), "poisson-regime12")
  expect_no_match(vapply(units, said, ""), "%s|with all that", perl = TRUE)
})

test_that("too many equations are told with the function of the model and what to write", {
  expect_identical(
    message_of(
      "capacity_exceeded", "the model needs 5 linear predictors and latent classes hold 4: 2 for `mu`, 2 for `sigma`, 1 for the weights",
      "Share a parameter between the components, or use fewer of them"
    ),
    paste0(
      "the model has 5 equations, and a model with `mixture_distrib(by = ...)` can have at most 4: 2 for `mu`, 2 for `sigma`, 1 for the weights.\n",
      "  Give two components the same equation, for example `shared = list(c(\"sigma[1]\", \"sigma[2]\"))` in `laplace_model()`."
    )
  )
})

test_that("the words change, and the names between backticks and the short numbers stay", {
  expect_identical(
    laplace:::plain_words("the law of `law` and `x.y_law` needs 0.25 of 1.1850139237296244"),
    "the distrib of `law` and `x.y_law` needs 0.25 of 1.185014"
  )
  expect_identical(message_of("invalid_number", "response: column `law` is -1", parameter = ""), "column `law` is -1.")
  expect_match(message_of("internal_error", "the engine refused the model, which the checks should have done: abc"), "fault of the package.*: abc\\.$")
})

test_that("a model without starting values is told what it lacks", {
  sentence <- "the law `poisson` finds no starting values for this model (row_model_start_value: the recursion's step value 4 reaches equation 2, which has no intercept to start from; give x0)"
  expect_identical(
    laplace:::plain_words(sentence),
    "the distrib `poisson` finds no starting values for this model, because the equation of a coefficient of `gas()` has no constant"
  )
  expect_identical(
    laplace:::plain_words("Give a start for the constant of each parameter, in the option `starts`"),
    "Give starting values in `start`, with the names that `coefficient_names()` gives"
  )
})

test_that("a form that another one does not replace is told as one that is not compiled", {
  error <- list(
    code = "unsupported_combination", unit = "gumbel-truncated",
    sentence = "response: `gumbel` in the form `truncated` is not compiled, and its form `windowed` in its place: not verified in this version"
  )
  e <- error_of(laplace:::stop_library(list(error)))
  expect_s3_class(e, "laplace_error_not_compiled")
  expect_match(conditionMessage(e), "`gumbel_distrib()` cannot be used in `truncated_distrib()` in this version of the package.", fixed = TRUE)
  expect_no_match(conditionMessage(e), "windowed|No distrib")
})

test_that("no sentence met in a fit has the inner words of the library", {
  inner <- "engine|kernel|\\bnodes?\\b|plain rows|compiled|predictor(?!_of)|coordinate|\\blaws?\\b|kink|candidate|orthant|cumulant|decrement|positive definite|`method`"
  met <- readLines(test_path("library_sentences.txt"), encoding = "UTF-8")
  said <- vapply(met, laplace:::plain_words, "", USE.NAMES = FALSE)
  expect_identical(grep(inner, said, value = TRUE, perl = TRUE), character(0))
  expect_no_match(laplace:::event_words, inner, perl = TRUE)
})

test_that("the facts of an error say what cannot be used together, and count what is too much", {
  sentence_of <- function(...) {
    errors <- lapply(list(...), function(e) c(list(code = e[[1L]], sentence = e[[2L]], data = e[[3L]])))
    conditionMessage(error_of(laplace:::stop_library(errors)))
  }
  form <- list("not_compiled", "response: `student_t1` in the form `truncated` is not compiled", '{"missing_parts": ["truncated", "score_recursion"]}')
  expect_match(
    sentence_of(form),
    "`student_t1_distrib()` cannot be used in `truncated_distrib()` and with `gas()` at the same time in this version of the package.", fixed = TRUE
  )
  equations <- list(
    "capacity_exceeded", "the model needs 11 linear predictors and a chain of 4 states holds 8: 4 for `mu`, 4 for `sigma`, 3 for the states",
    '{"counted": "linear_predictors", "needed": 11, "limit": 8}'
  )
  parameters <- list(
    "capacity_exceeded", "the law of the response has 11 parameters, the weights of the components included, and a chain of 4 states holds 8",
    '{"counted": "law_parameters", "needed": 11, "limit": 8}'
  )
  expect_identical(
    sentence_of(parameters),
    "the distrib of the response has 11 parameters, the probabilities of the states included, and at most 8 are possible with `hidden_markov_distrib()`."
  )
  expect_no_match(sentence_of(equations, parameters), "errors|11 parameters")
})

test_that("a copula of effects that are not normal is refused in plain words", {
  expect_identical(
    laplace:::plain_words("its coordinates are joined by a coupling, which has no compiled penalty in this version"),
    "effects joined by a copula must all be normal in this version"
  )
})

test_that("what adaptive_quadrature() refuses is said in plain words", {
  one <- "the points integrate the effects of one grouping, and "
  expect_identical(laplace:::plain_words(paste0(one, "the model has 2")), "`adaptive_quadrature()` integrates the effects of one grouping variable, and the model has 2")
  expect_identical(
    laplace:::plain_words(paste0(one, "here each level has 3 effects: they take one or two")),
    "`adaptive_quadrature()` integrates one or two effects for each level, and here each level has 3"
  )
  expect_identical(laplace:::plain_words(paste0(one, "with a score-driven recursion they are not available")), "`adaptive_quadrature()` is not available with `gas()`")
  expect_identical(
    laplace:::plain_words("With 11 points for each effect the logarithm of the likelihood at the estimates changes by 0.36: 5 points are too few. Fit again with more points."),
    "5 points of `adaptive_quadrature()` are too few: with 11 the log-likelihood changes by 0.36. Fit again with more `points`."
  )
})

test_that("what a copula of effects cannot join is said in plain words", {
  expect_identical(
    laplace:::plain_words("a coupling joins at most 16 coordinates, and here there are 18"),
    "a copula joins at most 16 random effects of a level, and here there are 18"
  )
  expect_identical(
    laplace:::plain_words("`laplace1` cannot be joined by a coupling: its density has a kink"),
    "effects with `laplace1_distrib()` cannot be joined by a copula, because its density has a kink"
  )
})

test_that("a hyperparameter with an equation at the end of its domain has its name in R", {
  book <- list(hyper_names = list("mu:random(1 | g)" = data.frame(
    library = "1.sigma", path = "mu:random(1 | g):sigma", equation = TRUE, precision = FALSE, link = "log link"
  )))
  f <- fit_class(names = book)
  expect_identical(
    name_equations_at_end("Boundary estimates: `mu:random(1 | g)`, `sigma for the levels `1`, `2`, `3` and 27 others`.", f),
    "Boundary estimates: `mu:random(1 | g):sigma` for the levels `1`, `2`, `3` and 27 others."
  )
  expect_identical(
    name_equations_at_end("Boundary estimates: `mu:random(1 | g)`, `sigma for the level `b``.", f),
    "Boundary estimates: `mu:random(1 | g):sigma` for the level `b`."
  )
  f@names$hyper_names[[1L]]$library <- "sd"
  expect_identical(
    name_equations_at_end("Boundary estimates: `mu:random(1 | g)`, `sd[1] for every level`.", f),
    "Boundary estimates: `mu:random(1 | g):sigma` for every level."
  )
})

test_that("a distrib with several points that is not compiled is refused with their number", {
  said <- function(unit) not_available(list(sentence = "", unit = unit))$sentence
  expect_match(said("gamma1-adjusted3"), "`gamma1_distrib()` cannot be used in `adjusted_distrib()` with 3 points", fixed = TRUE)
  expect_no_match(said("gamma1-adjusted"), "points", fixed = TRUE)
})

test_that("a gamma distrib with weights or differences is refused in plain words", {
  said <- "`gamma1` transformed by `log` is the law of the coefficients themselves, and takes no "
  expect_identical(laplace:::plain_words(paste0(said, "weights")), "`gamma1_distrib()` cannot be used with weights of the coefficients")
  expect_identical(laplace:::plain_words(paste0(said, "differences")), "`gamma1_distrib()` cannot be used with differences of the coefficients")
})

test_that("joined effects that go to 0 are said in plain words", {
  expect_identical(
    laplace:::plain_words(paste(
      "The effects whose law has the parameter `mu:x.sigma` of the `u` go to 0 (it is 2.1e-07), and then nothing determines",
      "their correlations with the others. Fit the model without these effects"
    )),
    paste(
      "The random effects with the hyperparameter `u`, `mu:x.sigma` go to 0 (its value is 2.1e-07), and the data then say",
      "nothing of their correlations with the others. Fit the model without these effects"
    )
  )
})

test_that("effects that cannot be drawn or averaged are said in plain words", {
  expect_identical(
    laplace:::plain_words("the effects cannot be drawn from their law, because their law is `laplace1`, which is not in this version"),
    "the random effects cannot be drawn from their distrib: this version of the package cannot do it with `laplace1_distrib()`"
  )
})

test_that("zeros in the inverse of a correlation are refused in plain words", {
  expect_identical(
    laplace:::plain_words("a coupling of coefficients takes a correlation, and `correlation_inverse` is not one"),
    "a copula of random effects can have `graph_matrix(zeros_in_inverse = TRUE)` only if it is `gaussian_copula()` and every effect has `gaussian1_distrib()`"
  )
})

test_that("a graph that is not compiled is refused with the function that the user wrote", {
  said <- function(unit) not_available(list(sentence = "", unit = unit))$sentence
  inverse <- "with `graph_matrix(zeros_in_inverse = TRUE)`"
  expect_match(said("mvstudent2-scaledinversegraph"), paste("`mvstudent_t1_distrib()` cannot be used", inverse), fixed = TRUE)
  expect_match(said("mvgaussian2-scaledinversegraph"), paste("`mvgaussian1_distrib()` cannot be used", inverse), fixed = TRUE)
  expect_match(
    said("gaussian_copula-inversegraph-gaussian1-gamma1"),
    paste("a copula of `gaussian1_distrib()` and `gamma1_distrib()`", inverse, "cannot be fitted"), fixed = TRUE
  )
  expect_match(said("student_copula-graph-beta1-gamma1"), "`gamma1_distrib()` with `graph_matrix()` cannot be fitted", fixed = TRUE)
})

test_that("two gas() that are not compared are told by their arguments", {
  said <- "the recursions of `mu` in the two models differ in the scaling of the score, the start, so the larger model does not contain the smaller one"
  expect_identical(
    laplace:::plain_words(said),
    "the `gas()` terms of `mu` in the two models differ in `scaling`, `init`, so the larger model does not contain the smaller one"
  )
})

test_that("the event of the values that the choice of a penalty left out says what the values are", {
  said <- "19 of the 25 candidates are left out of the choice: their fits did not converge or cannot be compared with the others."
  events <- laplace:::events_in_words(data.frame(name = "points_left_out", text = said))
  expect_match(events$text, "^19 of the 25 values tried for the penalty are left out of the choice: ")
  expect_true("points_left_out" %in% laplace:::useful_events)
})

test_that("the limits of a copula of responses are said in plain words", {
  expect_identical(
    plain_words("the margin of `b`, `bernoulli`, is discrete, and a Student t copula joins continuous laws only"),
    "the response `b` has the discrete distrib `bernoulli_distrib()`, and `student_t_copula()` joins only continuous distribs"
  )
  expect_identical(
    plain_words("`copula` is a law of several numbers, and has no predictive quantiles in this version"),
    "a model with a copula has no predictive quantiles in this version"
  )
  expect_identical(
    plain_words("4 responses are discrete or censored, `k` and `b`, at row 1, and `copula` takes at most 3 in a row"),
    "4 responses are discrete or censored, `k` and `b`, at row 1, and `gaussian_copula()` takes at most 3 in a row"
  )
})
