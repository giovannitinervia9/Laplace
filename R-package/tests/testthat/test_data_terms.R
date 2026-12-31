# The columns that the terms read. The expected values are written by hand.
d <- data.frame(
  y = c(1.5, 2, 3, 4.5, 5, 7, 6, 8),
  x = c(1, 2, 3, 4, 5, 6, 7, 9),
  z = c(0, 1, 0, 1, 0, 1, 0, 1),
  id = c(3L, 3L, 1L, 1L, 2L, 2L, 5L, 5L),
  sex = factor(c("F", "M", "F", "M", "F", "M", "F", "M")),
  mac = factor(c("A", "B", "C", "A", "B", "C", "A", "B")),
  school = c("s2", "s2", "s1", "s1", "s2", "s2", "s1", "s1"),
  room = factor(c("a", "b", "a", "a", "a", "b", "b", "b")),
  big = c(1, 1, 0, 0, 1, 1, 0, 0),
  old = rep(c(TRUE, FALSE), 4),
  year = factor(c(2001, 2002, 2004, 2001, 2002, 2004, 2001, 2002), levels = 2001:2004),
  stringsAsFactors = FALSE
)
d$X <- matrix(c(1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 1, 1, 0, 0, 1, 1), 8, dimnames = list(NULL, c("a", "b")))

data_of <- function(f, data = d, ...) {
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = if (is.list(f)) f else list(f), ...)
  model_data(m, data, "`test()`")
}
names_with <- function(f, data = d, ...) {
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = if (is.list(f)) f else list(f), ...)
  all <- coefficient_names(model = m, data = data)
  setdiff(all, c("mu", "mu:(Intercept)", "sigma", "sigma:(Intercept)"))
}
described <- function(r) jsonlite::fromJSON(description_text(r$model), simplifyVector = FALSE)
term_of <- function(r, k = 2L) described(r)$parameters$mu$terms[[k]]

test_that("a grouping of whole numbers or of text is a factor, and a number keeps its name", {
  r <- data_of(mu ~ 1 + s(id) + random(1 | id) + random(1 | school))
  expect_identical(r$columns$id, d$id)
  expect_identical(r$columns[["id (2)"]], factor(c("3", "3", "1", "1", "2", "2", "5", "5"), levels = c("1", "2", "3", "5")))
  expect_identical(r$columns$school, factor(d$school, levels = c("s1", "s2")))
  expect_identical(term_of(r, 2L)$column, "id")
  expect_identical(term_of(r, 3L)$grouping, "id (2)")
  expect_identical(term_of(r, 4L)$grouping, "school")
  e <- d
  e$id <- e$id * 100000
  expect_identical(levels(data_of(mu ~ 1 + random(1 | id), e)$columns$id), c("100000", "200000", "300000", "500000"))
  refused(data_of(mu ~ 1 + random(1 | x), within(d, x[2] <- 1.5)), "invalid_value", c("`x`", "whole", "random(1 | x)"))
  refused(data_of(mu ~ 1 + random(1 | X)), "invalid_value", c("`X`", "matrix"))
})

test_that("`a:b` has the combinations that are there, in the order of the levels", {
  r <- data_of(mu ~ 1 + random(1 | school:room))
  expect_identical(
    r$columns[["school:room"]],
    factor(c("s2:a", "s2:b", "s1:a", "s1:a", "s2:a", "s2:b", "s1:b", "s1:b"), levels = c("s1:a", "s1:b", "s2:a", "s2:b"))
  )
  expect_identical(term_of(r)$grouping, "school:room")
})

test_that("effects on the columns of a factor: treatment with an intercept, one for each level without", {
  r <- data_of(mu ~ 1 + random(1 + mac | id))
  expect_identical(r$columns$macB, c(0, 1, 0, 0, 1, 0, 0, 1))
  expect_identical(r$columns$macC, c(0, 0, 1, 0, 0, 1, 0, 0))
  expect_identical(term_of(r)$columns, list("1", "macB", "macC"))
  expect_identical(
    names_with(mu ~ 1 + random(1 + mac | id)),
    paste0("mu:random(1 + mac | id)", c("", ":sd[(Intercept)]", ":sd[macB]", ":sd[macC]", paste0(":cor[", c("(Intercept), macB", "(Intercept), macC", "macB, macC"), "]")))
  )
  expect_identical(term_of(data_of(mu ~ 1 + random(0 + mac | id)))$columns, list("macA", "macB", "macC"))
  expect_identical(term_of(data_of(mu ~ 1 + random(0 + x:mac | id)))$columns, list("x:macA", "x:macB", "x:macC"))
  r <- data_of(mu ~ 1 + random(1 + mac | id), contrasts = list(mac = contr.sum))
  expect_identical(r$columns$mac1, c(1, 0, -1, 1, 0, -1, 1, 0))
})

test_that("one factor without an intercept has several columns, with the law of several columns", {
  f <- mu ~ 1 + random(0 + sex | id)
  expect_identical(names_with(f), paste0("mu:random(0 + sex | id)", c("", ":sd[sexF]", ":sd[sexM]", ":cor[sexF, sexM]")))
  expect_identical(
    term_of(data_of(f)),
    term_of(data_of(mu ~ 1 + random(0 + sex | id, distrib = mvgaussian1_distrib())))
  )
  expect_identical(
    names_with(mu ~ 1 + random(0 + sex | id, correlated = FALSE)),
    paste0("mu:random(0 + sex | id)", c("", ":sigma[sexF]", ":sigma[sexM]"))
  )
  expect_identical(names_with(mu ~ 1 + random(0 + x | id)), paste0("mu:random(0 + x | id)", c("", ":sigma")))
  refused(data_of(mu ~ 1 + random(0 + x | id, correlated = TRUE)), "invalid_value", c("one column", "`x`"))
})

test_that("a law for each column of a factor", {
  laws <- list(gaussian1_distrib(), student_t1_distrib(), gaussian1_distrib())
  f <- mu ~ 1 + random(1 + mac | id, distrib = laws)
  expect_identical(
    names_with(f),
    paste0("mu:random(1 + mac | id)", c("", ":sigma[(Intercept)]", ":sigma[macB]", ":nu[macB]", ":sigma[macC]"))
  )
  b <- described(data_of(f))$blocks[[1L]]
  expect_identical(vapply(b$coordinates, function(c) c$name, ""), c("1", "macB", "macC"))
  expect_identical(vapply(b$coordinates, function(c) c$law$name, ""), c("gaussian1", "student_t1", "gaussian1"))
  refused(
    data_of(mu ~ 1 + random(1 + mac | id, distrib = laws[1:2])), "invalid_value",
    c("2 distribs", "3 columns", "`macB`", "`macC`")
  )
})

test_that("hyperparameters with a level: held, shared, with an equation, and wrong", {
  f <- function(...) mu ~ 1 + random(0 + mac | id, ...)
  r <- data_of(mu ~ 1 + random(0 + mac | id, hyper = c("sd[macB]" = 2)))
  expect_identical(term_of(r)$hyper, list("sd[macB]" = list(state = "hold", value = 2L)))
  refused(data_of(mu ~ 1 + random(0 + mac | id, hyper = c("sd[macD]" = 2))), "unknown_name", c("`sd[macD]`", "`sd[macA]`"))
  r <- data_of(mu ~ 1 + random(0 + mac | id, correlated = TRUE), fixed = c("mu:random(0 + mac | id):sd[macA]" = 3))
  expect_identical(term_of(r)$hyper, list("sd[macA]" = list(state = "hold", value = 3L)))
  one <- "mu:random(0 + mac | id):sd[macA]"
  r <- data_of(mu ~ 1 + random(0 + mac | id, correlated = TRUE), shared = list(c(one, "mu:random(0 + mac | id):sd[macC]")))
  expect_identical(
    term_of(r)$hyper,
    list("sd[macA]" = list(state = "estimate", shared = one), "sd[macC]" = list(state = "estimate", shared = one))
  )
  refused(
    data_of(mu ~ 1 + random(0 + mac | id, correlated = TRUE),
            shared = list(c("mu:random(0 + mac | id):sd[macQ]", "mu:random(0 + mac | id):sd[macC]"))),
    "unknown_name", "`sd[macQ]`"
  )
})

test_that("an equation without brackets is for every column, each with its own coefficients", {
  f <- mu ~ 1 + random(0 + sex | id, subformulas = list(sd ~ 1 + big))
  t <- "mu:random(0 + sex | id)"
  expect_identical(
    names_with(f),
    paste0(t, c("", ":cor[sexF, sexM]", ":sd[sexF]", ":sd[sexF]:(Intercept)", ":sd[sexF]:big", ":sd[sexM]",
                ":sd[sexM]:(Intercept)", ":sd[sexM]:big"))
  )
  eq <- list(terms = list(list(kind = "intercept"), list(kind = "linear", columns = list("big"))))
  expect_identical(described(data_of(f))$blocks[[t]]$hyper, list("sd[sexF]" = eq, "sd[sexM]" = eq))
  # the number of correlations is known with the data: 6 for 4 columns, where the formula shows 3
  got <- names_with(mu ~ 1 + random(1 + mac + x | id, subformulas = list(cor ~ 1 + big)))
  expect_identical(sum(grepl(":cor\\[[^]]*, [^]]*\\]:big$", got)), 6L)
  got <- names_with(mu ~ 1 + random(0 + mac | id, subformulas = list(sd ~ 1, sd[macB] ~ 1 + big)))
  expect_identical(got[grepl("big", got)], "mu:random(0 + mac | id):sd[macB]:big")
  # known without the data, too
  m <- laplace_model(
    response = y, distrib = gaussian1_distrib(),
    formula = list(mu ~ 1 + random(1 + x | id, correlated = FALSE, subformulas = list(sigma ~ 1 + big)))
  )
  expect_identical(
    jsonlite::fromJSON(description_text(m), simplifyVector = FALSE)$blocks[[1L]]$hyper, list("1.sigma" = eq, "x.sigma" = eq)
  )
})

test_that("a variable in the equation of a law has one value for each level", {
  r <- data_of(mu ~ 1 + random(1 | id, subformulas = list(sigma ~ 1 + big + school)))
  expect_identical(r$columns$big, d$big)
  refused(
    data_of(mu ~ 1 + random(1 | id, subformulas = list(sigma ~ 1 + z))), "invalid_value",
    c("`z`", "`id`", "`3`", "rows 1 and 2")
  )
  refused(data_of(mu ~ 1 + random(1 | id, subformulas = list(sigma ~ 1 + mac))), "invalid_value", c("`mac`", "`id`"))
  m <- laplace_model(
    response = y, distrib = mixture_distrib(distrib = gaussian1_distrib(), components = 2, by = id),
    formula = list(mu ~ 1, weight[1] ~ 1 + z)
  )
  refused(model_data(m, d, "`test()`"), "invalid_value", c("`z`", "`id`", "weight"))
})

test_that("effects of several equations in a block", {
  f <- list(mu ~ 1 + random(1 + sex | id, block = "u"), sigma ~ 1 + random(1 | id, block = "u"))
  r <- data_of(f, blocks = joint_random(block = "u", distrib = mvgaussian1_distrib()))
  b <- described(r)$blocks$u
  expect_identical(b$by, "id")
  expect_identical(vapply(b$coordinates, function(c) c$name, ""), c("mu:(Intercept)", "mu:sexM", "sigma:(Intercept)"))
  got <- names_with(f, blocks = joint_random(block = "u", distrib = mvgaussian1_distrib()))
  expect_identical(
    got[startsWith(got, "u:")],
    paste0("u:", c("sd[mu:(Intercept)]", "sd[mu:sexM]", "sd[sigma:(Intercept)]", "cor[mu:(Intercept), mu:sexM]",
               "cor[mu:(Intercept), sigma:(Intercept)]", "cor[mu:sexM, sigma:(Intercept)]"))
  )
})

test_that("a curve for each level has a smoothing parameter for each", {
  f <- mu ~ 1 + sex + s(x, by = sex) + te(x, z, by = sex)
  got <- names_with(f)
  expect_identical(got[startsWith(got, "mu:s(") & grepl("lambda", got)], paste0("mu:s(x, by = sex):lambda[", c("F", "M"), "]"))
  expect_identical(
    got[startsWith(got, "mu:te(") & grepl("lambda", got)],
    paste0("mu:te(x, z, by = sex):lambda[", c("x, F", "x, M", "z, F", "z, M"), "]")
  )
  r <- data_of(f)
  expect_identical(r$columns$sex, d$sex)
  expect_identical(colnames(r$columns[["sex (2)"]]), "sexM")
  expect_identical(term_of(r, 2L)$columns, list("sex (2)"))
  expect_identical(term_of(r, 3L)$by, "sex")

  expect_identical(names_with(mu ~ 1 + s(x, by = sex, shared_hyper = TRUE)), paste0("mu:s(x, by = sex)", c("", ":lambda")))
  r <- data_of(mu ~ 1 + s(x, by = z, shared_hyper = TRUE))
  expect_identical(term_of(r)$by, "z")
  expect_null(term_of(r)$common_to_levels)
  expect_identical(names_with(mu ~ 1 + s(x, by = z)), paste0("mu:s(x, by = z)", c("", ":lambda")))
  expect_identical(levels(data_of(mu ~ 1 + s(x, by = old))$columns$old), c("FALSE", "TRUE"))
  r <- data_of(mu ~ 1 + s(x, by = sex, hyper = c("lambda[M]" = 2, lambda = 5)))
  expect_identical(r$model@equations$mu@terms[[1L]]@values$hyper, c("lambda[F]" = 5, "lambda[M]" = 2))
  refused(described(r), "not_available", "one level of `by`")  # the library has one setting for all the curves
  same <- data_of(mu ~ 1 + s(x, by = sex, hyper = c("lambda[M]" = 2, "lambda[F]" = 2)))
  expect_identical(term_of(same)$hyper, list(lambda = list(state = "hold", value = 2L)))
  refused(data_of(mu ~ 1 + s(x, by = sex, hyper = c("lambda[Q]" = 2))), "unknown_name", c("`lambda[Q]`", "`lambda[F]`"))
  refused(data_of(mu ~ 1 + s(x, by = z, hyper = c("lambda[F]" = 2))), "unknown_name", "`lambda[F]`")
})

test_that("a name that needs quotes", {
  e <- d
  names(e)[names(e) == "x"] <- "my x"
  r <- data_of(mu ~ 1 + `my x` + random(1 + `my x` | id) + s(`my x`), e, fixed = c("mu:`my x`" = 1))
  expect_identical(term_of(r, 2L), list(kind = "linear", columns = list("my x"), coefficient_holds = list("my x" = 1L)))
  expect_identical(term_of(r, 3L)$columns, list("1", "my x"))
  expect_identical(term_of(r, 4L)$column, "my x")
})

test_that("a term that needs numbers", {
  refused(data_of(mu ~ 1 + s(school)), "invalid_value", c("`school`", "numbers", "s(school)"))
  refused(data_of(mu ~ 1 + te(x, X)), "invalid_value", c("`X`", "matrix"))
  refused(data_of(mu ~ 1 + offset(sex)), "invalid_value", c("`sex`", "factor"))
  refused(data_of(mu ~ 1 + nl(fn = ~ a * sex, params = "a")), "invalid_value", c("`sex`", "factor"))
  refused(data_of(mu ~ 1 + s(x), within(d, x[4] <- Inf)), "invalid_value", c("`x`", "row 4"))
})

test_that("missing values and unknown variables inside the terms", {
  e <- d
  e$x[2] <- NA
  e$id[5] <- NA
  e$X[7, 2] <- NA
  refused(
    data_of(mu ~ 1 + s(x) + random(1 | id) + ridge(X), e), "missing_value",
    c("`x`: 1 row (2)", "`id`: 1 row (5)", "`X`: 1 row (7)")
  )
  refused(data_of(mu ~ 1 + s(xx)), "unknown_name", c("`xx`", "`x`", "mu:s(xx)"))
  refused(data_of(mu ~ 1 + random(1 | iid)), "unknown_name", c("`iid`", "`id`"))
  refused(data_of(mu ~ 1 + seg(tt)), "unknown_name", "`tt`")
  refused(data_of(list(mu ~ 1, sigma ~ 1 + gas(time = day))), "unknown_name", "`day`")
})

test_that("penalized columns, and their standard deviations", {
  r <- data_of(mu ~ 1 + lasso(X + sex + x, penalty_weights = c(1, 2, 1, 1)))
  expect_identical(colnames(r$columns$X), c("Xa", "Xb"))
  expect_identical(unname(r$columns$X), unname(d$X))
  expect_identical(term_of(r)$columns, list("X", "sex", "x"))
  # by hand: of 1, ..., 8 the variance is 42 / 7; of four 0 and four 1 it is 2 / 7; of x it is
  # (221 - 37^2 / 8) / 7
  expect_equal(unlist(term_of(r)$weights), c(sqrt(6), 2 * sqrt(2 / 7), sqrt(2 / 7), sqrt((221 - 37^2 / 8) / 7)), tolerance = 1e-15)
  expect_null(term_of(data_of(mu ~ 1 + lasso(X, standardize = FALSE)))$weights)
  expect_null(term_of(data_of(mu ~ 1 + ridge(X, diff = 1)))$weights)
  refused(data_of(mu ~ 1 + lasso(X, penalty_weights = c(1, 2, 3))), "invalid_value", c("3 numbers", "2 columns"))
  e <- d
  e$X[, 2] <- 4
  refused(data_of(mu ~ 1 + lasso(X), e), "invalid_value", c("`Xb`", "same value", "standardize"))
  e$X <- unname(d$X)
  expect_identical(colnames(data_of(mu ~ 1 + ridge(X), e)$columns$X), c("X1", "X2"))
})

test_that("groups of columns", {
  r <- data_of(mu ~ 1 + group_lasso(X + mac, groups = c("u", "u", "v", "v")))
  expect_identical(term_of(r)$groups, list(1L, 1L, 2L, 2L))
  refused(data_of(mu ~ 1 + group_lasso(X, groups = 1:3)), "invalid_value", c("`groups`", "3 values", "2 columns"))
  f <- mu ~ 1 + penalized(X + mac, distrib = mvgaussian1_distrib(), groups = c(1, 1, 2, 2))
  expect_identical(names_with(f), paste0("mu:penalized(X + mac)", c("", ":sd[1]", ":sd[2]", ":cor[1, 2]")))
  expect_identical(
    names_with(mu ~ 1 + penalized(X, distrib = mvgaussian1_distrib())),
    paste0("mu:penalized(X)", c("", ":sd[Xa]", ":sd[Xb]", ":cor[Xa, Xb]"))
  )
  refused(
    data_of(mu ~ 1 + penalized(X + x, distrib = mvgaussian1_distrib(), groups = c(1, 1, 2))), "invalid_value",
    c("`groups`", "same number")
  )
})

test_that("a sparse matrix", {
  skip_if_not_installed("Matrix")
  e <- d
  e$X <- NULL
  e <- as.list(e)
  e$S <- Matrix::sparseMatrix(i = c(1, 3, 5, 2), j = c(1, 1, 2, 3), x = c(2, 4, 1, 3), dims = c(8, 3), dimnames = list(NULL, c("u", "v", "w")))
  r <- data_of(mu ~ 1 + lasso(S + sex), e)
  expect_s4_class(r$columns$S, "dgCMatrix")
  expect_identical(attr(r$columns$S, "Dimnames")[[2L]], c("Su", "Sv", "Sw"))
  expect_identical(term_of(r)$columns, list("S", "sex"))
  dense <- as.matrix(e$S)
  expect_equal(unlist(term_of(r)$weights), unname(c(apply(dense, 2, sd), sd(d$z))), tolerance = 1e-15)
  refused(data_of(mu ~ 1 + S, e), "invalid_value", c("`S`", "sparse", "penalized"))
  refused(data_of(mu ~ 1 + lasso(S:x), e), "invalid_value", c("`S`", "sparse"))
  e$S <- Matrix::Diagonal(8)
  expect_s4_class(data_of(mu ~ 1 + ridge(S), e)$columns$S, "dgCMatrix")
})

test_that("coefficients of the levels of a factor: levels without rows keep their place where the law reads it", {
  walk <- mu ~ 0 + penalized(0 + year, distrib = mvgaussian2_distrib(precision = random_walk_matrix(order = 1)))
  r <- data_of(walk)
  expect_identical(colnames(r$columns$year), paste0("year", 2001:2004))
  expect_identical(unname(r$columns$year[, 3L]), rep(0, 8))
  expect_identical(r$notes, "`year`: level `2003` has no rows, and keeps its place in `mu:penalized(0 + year)`.")
  r <- data_of(mu ~ 0 + ridge(0 + year, standardize = FALSE))
  expect_identical(colnames(r$columns$year), paste0("year", c(2001, 2002, 2004)))
  expect_identical(r$notes, "`year`: level `2003` has no rows and is left out.")
  expect_identical(names_with(walk), paste0("mu:penalized(0 + year)", c("", ":precision")))
})

test_that("a known matrix is matched to the levels by name", {
  Q <- matrix(c(2, -1, 0, -1, -1, 3, -1, 0, 0, -1, 4, -2, -1, 0, -2, 5), 4)
  of <- function(Q) mu ~ 1 + penalized(0 + year, distrib = mvgaussian2_distrib(precision = known_matrix(matrix = Q)))
  want <- matrix(Q, 4, dimnames = rep(list(paste0("year", 2001:2004)), 2))
  key <- "mu:penalized(0 + year)"
  expect_identical(data_of(of(Q))$matrices[[key]], want)
  back <- 4:1
  P <- Q[back, back]
  dimnames(P) <- rep(list(as.character(2001:2004)[back]), 2)
  r <- data_of(of(P))
  expect_identical(r$matrices[[key]], want)
  expect_identical(term_of(r)$law$structure$matrix, key)
  dimnames(P) <- list(paste0("year", 2004:2001), NULL)
  expect_identical(data_of(of(P))$matrices[[key]], want)
  dimnames(P) <- rep(list(as.character(2005:2002)), 2)
  refused(data_of(of(P)), "invalid_value", c("known_matrix", "`2005`", "`2001`"))
  refused(data_of(of(diag(3))), "invalid_value", c("3 rows", "4 coefficients"))
})

test_that("series, times and starts of `gas()`, and the columns of a mixture and of hidden states", {
  e <- d
  e$day <- as.Date("2026-01-01") + 0:7
  f <- list(mu ~ 1 + gas(by = school, time = day, init = estimated_init(formula = ~ 1 + sex)))
  r <- data_of(f, e)
  g <- term_of(r)
  expect_identical(g$series, "school")
  expect_identical(g$order, "day")
  expect_identical(r$columns$day, as.double(20454:20461))
  expect_identical(g$start$terms[[2L]]$columns, list("sex"))
  expect_identical(r$columns$sex[, "sexM"], d$z)
  r <- data_of(list(mu ~ 1 + gas(by = school, init = estimated_init(formula = ~ 1 + random(1 | school)))))
  expect_identical(vapply(term_of(r)$start$terms, function(t) t$kind, ""), c("intercept", "random"))
  r <- data_of(list(mu ~ 1 + gas(init = given_init(value = x))))
  expect_identical(term_of(r)$start$column, "x")
  expect_identical(r$columns$x, d$x)
  m <- laplace_model(
    response = y, distrib = hidden_markov_distrib(distrib = gaussian1_distrib(), states = 2, by = id, time = x),
    formula = list(mu ~ 1 + id)
  )
  r <- model_data(m, d, "`test()`")
  expect_identical(levels(r$columns$id), c("1", "2", "3", "5"))
  expect_identical(described(r)$response$distrib$components$series, "id")
  expect_identical(described(r)$parameters$mu$terms[[2L]]$columns, list("id (2)"))
})

test_that("one curve read at two variables is a term of both equations, with one name", {
  m <- laplace_model(
    response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + s(x), sigma ~ 1 + s(z)),
    shared = list(c("mu:s(x)", "sigma:s(z)"))
  )
  p <- jsonlite::fromJSON(description_text(m), simplifyVector = FALSE)$parameters
  terms <- list(p$mu$terms[[2L]], p$sigma$terms[[2L]])
  expect_identical(vapply(terms, function(t) t$shared_curve, ""), rep("mu:s(x)", 2L))
  expect_identical(vapply(terms, function(t) t$column, ""), c("x", "z"))
  expect_identical(terms[[1L]]$basis, terms[[2L]]$basis)
})

# Every model of the tests with simulated data: the description and the table name the same columns.
columns_named <- function(x, key = "") {
  if (is.list(x) && !is.null(names(x))) {
    found <- lapply(names(x), function(nm) columns_named(x[[nm]], nm))
    if (!is.null(x$text)) {
      in_text <- names(x) == "text"
      found[in_text] <- lapply(found[in_text], setdiff, c("pi", vapply(x$parameters, function(p) p$name, "")))
    }
    return(unlist(found))
  }
  if (is.list(x) && !(key %in% c("columns", "multipliers"))) {
    return(unlist(lapply(x, columns_named)))
  }
  reads <- c(
    "column", "columns", "by", "grouping", "multipliers", "series", "order", "size", "event", "time", "lower", "upper",
    "entry", "exit"
  )
  x <- unlist(x)
  if (key %in% reads && is.character(x)) setdiff(x, "1") else if (key == "text") all.vars(str2lang(x))
}

for (path in list.files(test_path("models"), full.names = TRUE)) {
  local({
    lines <- readLines(path, warn = FALSE)
    test_that(paste("columns of", basename(path)), {
      # its `cor[2]` needs a factor of three levels
      skip_if(basename(path) == "A_levels_of_a_factor.txt", "three levels")
      m <- eval(parse(text = lines[seq_len(which(lines == "#----")[1L] - 1L)]), envir = new.env(parent = environment()))
      r <- model_data(m, simulated_data(m), "`test()`")
      x <- tryCatch(described(r), laplace_error_not_available = function(e) NULL)
      skip_if(is.null(x), "no description")
      expect_identical(setdiff(columns_named(x), names(r$columns)), character(0))
      expect_identical(setdiff(names(r$columns), columns_named(x)), character(0))
      expect_true(all(vapply(r$columns, NROW, 1L) == r$rows))
    })
  })
}
