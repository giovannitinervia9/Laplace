# What laplace() hands to the library: the text of the options, the description with the roles of the coefficients, and the
# columns. The names of the members are those of the C++ interface, `fit_options_text()`.

n <- 40L
set.seed(1)
d <- list(
  y = stats::rnorm(n), count = stats::rpois(n, 3), x = stats::rnorm(n), z = stats::rnorm(n), g = factor(rep(1:8, 5)),
  t = rep(1:5, each = 8L), w = rep(c(0, 1, 2, 1), 10L), X = matrix(stats::rnorm(3 * n), n)
)
plain <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x))
groups <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + random(1 | g)))
path <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + lasso(X)))
both <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + s(x) + lasso(X)))
common_place <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + seg(x)))
break_point <- laplace_model(
  response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + seg(x, subformulas = list(psi ~ 1 + random(1 | g))))
)
mixture <- laplace_model(
  response = count, distrib = mixture_distrib(distrib = poisson_distrib(), components = 2), formula = list(mu ~ 1 + x)
)

request <- function(model, ...) fit_request(model = model, data = d, ..., where = "`laplace()`")
read <- function(text) jsonlite::fromJSON(text, simplifyVector = FALSE)
options_of <- function(model, ...) {
  o <- read(request(model, ...)$options)
  expect_identical(o$format, 1L)
  o[names(o) != "format"]
}
nothing <- stats::setNames(list(), character(0))

test_that("the criterion becomes a method only where nothing has to be integrated", {
  likelihood <- list(method = "penalized_likelihood")
  expect_identical(options_of(plain), likelihood)
  expect_identical(options_of(groups), nothing)
  expect_identical(options_of(plain, outer_criterion = reml()), nothing)
  expect_identical(options_of(groups, outer_criterion = reml()), nothing)
  expect_identical(options_of(break_point), nothing)
  # a place common to all the rows is no effect
  expect_identical(options_of(common_place), likelihood)
  expect_identical(options_of(common_place, outer_criterion = reml()), nothing)
  expect_identical(options_of(plain, outer_criterion = NULL), likelihood)
  expect_false(request(plain)$criterion)
  expect_true(request(groups)$criterion)
  held <- update(groups, fixed = c("mu:random(1 | g):sigma" = 2))
  expect_identical(options_of(held), nothing)
  expect_identical(options_of(held, outer_criterion = NULL), likelihood)
  for (criterion in list(ml(information = expected_info()), reml(information = expected_info()))) {
    expect_identical(options_of(groups, outer_criterion = criterion), list(determinant_information = "expected"))
  }
})

test_that("the points of the integral are sent only when they are asked for", {
  by_points <- ml(integral = adaptive_quadrature(points = 9))
  expect_identical(options_of(groups, outer_criterion = by_points), list(integral = list(points = 9L)))
  expect_identical(options_of(groups, outer_criterion = ml(integral = laplace_approximation())), nothing)
  expect_identical(option_text(by_points), "ml(integral = adaptive_quadrature(points = 9))")
  expect_identical(option_text(ml(integral = adaptive_quadrature())), "ml(integral = adaptive_quadrature())")
  # the library chooses the number of points by that of the effects
  expect_identical(options_of(groups, outer_criterion = ml(integral = adaptive_quadrature())), list(integral = stats::setNames(list(), character(0))))
  expect_identical(option_text(ml()), "ml()")
})

test_that("the rule of a path is sent only with a path", {
  rule <- function(...) options_of(path, ...)$selection
  expect_identical(rule(), list(kind = "information_criterion", criterion = "conditional_bic"))
  expect_identical(rule(sparse_criterion = aic()), list(kind = "information_criterion", criterion = "conditional_aic"))
  expect_identical(rule(sparse_criterion = cv(nfolds = 5)), list(kind = "cross_validation", folds = 5L))
  r <- request(path, sparse_criterion = cv(nfolds = 4, by = g))
  expect_identical(read(r$options)$selection, list(kind = "cross_validation", folds = 4L, by = "g"))
  expect_identical(r$data$columns$g, d$g)
  expect_identical(options_of(both), list(selection = rule()))
  expect_null(options_of(groups, sparse_criterion = cv(nfolds = 5))$selection)
  held <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + lasso(X, lambda = 1)))
  expect_null(options_of(held)$selection)
})

test_that("the numbers of the control keep their value", {
  control <- laplace_control(
    inner_information = auto_info(), cubic_correction = FALSE, orthant_limit = 0, inner_tolerance = 1e-10,
    outer_tolerance = 1 / 3, max_iterations = 200, restarts = 5, memory_limit = 2^35
  )
  expect_identical(
    options_of(groups, control = control),
    list(
      inner_curvature = "observed_else_expected", kink_correction = "none", kink_orthant_limit = 0L,
      inner_tolerance = 1e-10, outer_tolerance = 1 / 3, iteration_budget = 200L, restarts = 5L, memory_limit = 2^35
    )
  )
  expect_identical(options_of(groups, control = laplace_control(cubic_correction = TRUE)), list(kink_correction = "cubic"))
  for (one in list(list(observed_info(), "observed"), list(expected_info(), "expected"))) {
    o <- options_of(plain, control = laplace_control(inner_information = one[[1L]]))
    expect_identical(o$inner_curvature, one[[2L]])
  }
  # only a model whose positions have random effects has these intervals
  late <- laplace_control(break_point_intervals = FALSE)
  expect_identical(options_of(plain, control = late), options_of(plain))
  expect_match(request(groups, control = control)$options, "\"memory_limit\": 34359738368", fixed = TRUE)
})

test_that("a seed is drawn from R only when the fit uses random numbers", {
  drawn <- function(...) {
    set.seed(3)
    seed <- options_of(...)$seed
    list(seed = seed, moved = !identical(stats::runif(1), { set.seed(3); stats::runif(1) }))
  }
  expect_identical(drawn(groups), list(seed = NULL, moved = FALSE))
  expect_identical(drawn(path), list(seed = NULL, moved = FALSE))
  expect_identical(drawn(groups, sparse_criterion = cv()), list(seed = NULL, moved = FALSE))
  set.seed(3)
  first <- sample.int(n = .Machine$integer.max, size = 1L)
  expect_identical(drawn(path, sparse_criterion = cv()), list(seed = first, moved = TRUE))
  expect_identical(drawn(mixture), list(seed = first, moved = TRUE))
  expect_identical(drawn(mixture, seed = 12), list(seed = 12L, moved = FALSE))
  expect_identical(drawn(groups, seed = 12), list(seed = 12L, moved = FALSE))
})

test_that("the number of threads is that of the device, or of the option, or one", {
  old <- options(laplace.threads = NULL)
  on.exit(options(old))
  expect_null(options_of(groups)$threads)
  expect_identical(fit_request(model = groups, data = d, where = "`laplace()`")$threads, 1L)
  expect_identical(options_of(groups, device = cpu_device(threads = 4))$threads, 4L)
  options(laplace.threads = 2)
  expect_identical(options_of(groups)$threads, 2L)
  expect_identical(options_of(groups, device = cpu_device(threads = 4))$threads, 4L)
  options(laplace.threads = "two")
  refused(options_of(groups), "invalid_value", "laplace.threads")
})

# The terms without a law, and the roles they have, anywhere in a description.
roles_in <- function(x) {
  if (!is.list(x)) return(NULL)
  here <- if (isTRUE(x$kind %in% c("intercept", "linear")) && is.null(x$hold)) list(x$role)
  c(here, unlist(lapply(unname(x), roles_in), recursive = FALSE))
}
is_on_criterion <- function(roles) vapply(roles, identical, logical(1), "on_criterion")

test_that("ml() puts on the criterion every coefficient without a law, and the constants that were left out", {
  one <- function(...) read(request(...)$description)$parameters
  expect_true(all(is_on_criterion(roles_in(one(groups)))))
  expect_null(unlist(roles_in(one(groups, outer_criterion = reml()))))
  expect_null(unlist(roles_in(one(plain))))
  expect_null(unlist(roles_in(one(break_point))))
  # a constant mean is not written, unless its role is not that of the library
  scale <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1, sigma ~ 1 + random(1 | g)))
  expect_identical(one(scale)$mu, list(terms = list(list(kind = "intercept", role = "on_criterion"))))
  expect_null(one(scale, outer_criterion = reml())$mu)
})

test_that("of every model of the tests the roles are those of ml()", {
  for (path in list.files(test_path("models"), full.names = TRUE)) {
    lines <- readLines(path, warn = FALSE)
    m <- eval(parse(text = lines[seq_len(which(lines == "#----")[1L] - 1L)]), envir = new.env(parent = environment()))
    texts <- tryCatch(
      list(plain = description_text(m), roles = description_text(m, on_criterion = TRUE)),
      laplace_error_not_available = function(e) NULL
    )
    if (is.null(texts)) next
    # a position common to all the rows has the role of its change, which is not written there
    positions <- function(x) {
      if (!is.list(x)) return(x)
      if (identical(x$kind, "break_point") && !grepl('"kind": *"random"', json_text(x$positions))) x$positions <- NULL
      lapply(x, positions)
    }
    roles <- roles_in(positions(read(texts$roles)))
    expect_true(all(is_on_criterion(roles)), info = basename(path))
    expect_null(unlist(roles_in(read(texts$plain))), info = basename(path))
    # nothing else changes: without the roles, and without the constants that are written for them, it is the same text
    without <- function(x) {
      if (!is.list(x)) return(x)
      x$role <- NULL
      lapply(x, without)
    }
    constant <- function(p) identical(p, list(terms = list(list(kind = "intercept"))))
    a <- without(read(texts$roles))
    b <- read(texts$plain)
    extra <- setdiff(names(a$parameters), names(b$parameters))
    expect_true(all(vapply(a$parameters[extra], constant, logical(1))), info = basename(path))
    expect_true(all(grepl("(^|\\.)(mu|m)($|\\[)", extra)), info = paste(basename(path), paste(extra, collapse = " ")))
    a$parameters[extra] <- NULL
    if (length(a$parameters) == 0L) a$parameters <- NULL
    expect_identical(a[names(b)], b, info = basename(path))
    expect_identical(sort(names(a)), sort(names(b)), info = basename(path))
  }
})

test_that("the weights go to the library, and rows of weight 0 do not decide which columns are combinations", {
  r <- request(plain, weights = "w")
  expect_identical(read(r$description)$weights, "w")
  expect_identical(r$data$columns$w, d$w)
  expect_null(read(request(plain)$description)$weights)

  # `v` is twice `x` in the rows that count
  e <- c(d, list(v = ifelse(d$w == 0, 5, 2 * d$x)))
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x + v))
  left_out <- function(...) fit_request(model = m, data = e, ..., where = "`laplace()`")$data$linear$mu$left_out
  expect_length(left_out(), 0L)
  expect_identical(left_out(weights = "w"), "v")
})

test_that("weights that cannot be used are refused", {
  bad <- c(d, list(minus = replace(d$w, 3L, -1), none = 0 * d$w, hole = replace(d$w, 2L, NA)))
  ask <- function(w, m = plain) fit_request(model = m, data = bad, weights = w, where = "`laplace()`")
  refused(ask("minus"), "invalid_value", c("`minus`", "negative", "row 3"))
  refused(ask("none"), "invalid_value", c("`none`", "0 in every row"))
  refused(ask("hole"), "missing_value", "`hole`")
  refused(ask("g"), "invalid_value", c("`g`", "column of numbers"))
  refused(ask("ww"), "unknown_name", c("`ww`", "`w`"))
  gas_model <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + gas(time = t, by = g)))
  refused(ask("w", gas_model), "invalid_value", c("`weights`", "`gas()`"))
  states <- laplace_model(
    response = y, distrib = hidden_markov_distrib(distrib = gaussian1_distrib(), states = 2, time = t, by = g),
    formula = list(mu ~ 1)
  )
  refused(ask("w", states), "invalid_value", c("`weights`", "`hidden_markov_distrib()`"))
})

test_that("without an outer criterion every hyperparameter must be held", {
  refused(
    request(groups, outer_criterion = NULL), "invalid_value",
    c("`mu:random(1 | g):sigma`", "`outer_criterion = ml()`", "fixed")
  )
  refused(request(both, outer_criterion = NULL), "invalid_value", "`mu:s(x):lambda`")
  expect_no_error(request(path, outer_criterion = NULL))
  refused(request(break_point, outer_criterion = NULL), "invalid_value", c("break-points", "`outer_criterion = ml()`"))
  expect_identical(jsonlite::fromJSON(request(break_point, outer_criterion = reml())$options)$method, "marginal_laplace")
})

test_that("starting values are named as those of `fixed`", {
  ask <- function(start, m = groups) request(m, start = start)$start
  expect_identical(ask(c("mu:x" = 1)), c("mu:x" = 1))
  expect_identical(ask(c("mu: x" = 1, "mu:random(1|g):sigma" = 2)), c("mu:x" = 1, "mu:random(1 | g):sigma" = 2))
  # a name without the index of its parameter stands for each component
  expect_identical(ask(c("mu:x" = 1), mixture), c("mu[1]:x" = 1, "mu[2]:x" = 1))
  expect_null(ask(NULL))
  # a coefficient of a level has the name of the level, and one that is not estimated has no start
  levels <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + g + x + I(2 * x)))
  expect_identical(ask(c("mu:g3" = 1), levels), c("mu:g3" = 1))
  refused(ask(c("mu:g9" = 1), levels), "unknown_name", "`mu:g9`")
  refused(ask(c("mu:I(2 * x)" = 1), levels), "conflict", c("`mu:I(2 * x)`", "not estimated"))
  refused(ask(c("mu:xx" = 1)), "unknown_name", c("`start`", "`mu:xx`", "`mu:x`"))
  refused(ask(c("mu" = 1)), "invalid_value", c("`mu`", "a whole equation"))
  refused(ask(c("mu:random(1 | g)" = 1)), "invalid_value", "a whole term")
  refused(ask(c("mu:random(1 | g):sigma" = -1)), "invalid_value", c("sigma", "greater than 0"))
  refused(ask(1), "invalid_value", c("`start`", "name"))
  held <- update(groups, fixed = c("mu:x" = 0, "mu:random(1 | g):sigma" = 2))
  refused(ask(c("mu:x" = 1), held), "conflict", c("`mu:x`", "held"))
  refused(ask(c("mu:random(1 | g):sigma" = 1), held), "conflict", c("sigma", "held"))
  refused(ask(c("mu:x" = 1, "mu: x" = 2)), "conflict", "twice")
})

test_that("laplace() reads its arguments as they are written", {
  fits <- function(...) laplace(..., data = d)
  refused(laplace(data = d), "missing_argument", "`model`")
  refused(laplace(model = plain), "missing_argument", "`data`")
  refused(fits(model = "a"), "invalid_value", c("`model`", "laplace_model()"))
  refused(laplace(model = plain, data = d, weight = w), "unknown_argument", c("`weight`", "`weights`"))
  refused(fits(model = plain, weights = w / 2), "invalid_value", "`weights`")
  refused(fits(model = plain, outer_criterion = "reml"), "invalid_value", c("`outer_criterion`", "`ml()`", "`reml()`"))
  refused(fits(model = plain, outer_criterion = reml), "invalid_value", "parentheses")
  refused(fits(model = plain, outer_criterion = bic()), "invalid_value", c("`outer_criterion`", "Write `sparse_criterion = bic()`."))
  refused(fits(model = plain, sparse_criterion = NULL), "invalid_value", c("`sparse_criterion`", "`bic()`", "`cv()`"))
  refused(fits(model = path, sparse_criterion = ml()), "not_available", c("`ml()`", "`cv()`"))
  refused(fits(model = path, sparse_criterion = aic(k = 3)), "not_available", c("`aic()`", "`k`"))
  refused(fits(model = plain, control = list()), "invalid_value", c("`control`", "`laplace_control()`"))
  refused(fits(model = plain, device = "gpu"), "invalid_value", c("`device`", "`cpu_device()`"))
  refused(fits(model = plain, device = gpu_device()), "not_available", "GPU")
  refused(fits(model = plain, seed = -1), "invalid_value", "`seed`")
  refused(fits(model = plain, seed = 1.5), "invalid_value", "`seed`")
  refused(fits(model = plain, verbose = 4), "invalid_value", c("`verbose`", "between 0 and 3"))
})

test_that("the options print as they are written", {
  shown <- function(x) capture.output(print(x))
  expect_identical(shown(ml()), "<ml(information = observed_info(), integral = laplace_approximation())>")
  expect_identical(shown(reml(information = expected_info())), "<reml(information = expected_info())>")
  expect_identical(shown(bic()), "<bic()>")
  expect_identical(shown(aic()), "<aic(k = 2)>")
  expect_identical(shown(cv(nfolds = 5, by = clinic)), "<cv(nfolds = 5, by = `clinic`)>")
  expect_identical(shown(cpu_device(threads = 8)), "<cpu_device(threads = 8)>")
  expect_identical(shown(gpu_device()), "<gpu_device()>")
  expect_identical(
    shown(laplace_control(max_iterations = 50, keep_data = FALSE)),
    "<laplace_control(max_iterations = 50, break_point_intervals = TRUE, keep_data = FALSE)>"
  )
})
