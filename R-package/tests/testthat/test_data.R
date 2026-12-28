# The data of a model. The expected values are written by hand; those of the larger formulas come from model.matrix().
d <- data.frame(
  y = c(1.5, 2, 3, 4.5, 5, 7),
  x = c(1, 2, 3, 4, 5, 6),
  n = c(2L, 1L, 2L, 1L, 2L, 1L),
  sex = factor(c("F", "M", "F", "M", "F", "M")),
  dose = factor(c("low", "mid", "high", "low", "mid", "high"), levels = c("low", "mid", "high"), ordered = TRUE),
  town = c("rome", "Bari", "rome", "Bari", "asti", "asti"),
  old = c(TRUE, FALSE, TRUE, FALSE, TRUE, FALSE),
  day = as.Date("2026-01-01") + 0:5,
  stringsAsFactors = FALSE
)
d$X <- matrix(as.double(1:12), 6, dimnames = list(NULL, c("a", "b")))

model_of <- function(..., distrib = gaussian1_distrib()) {
  laplace_model(response = y, distrib = distrib, formula = list(...))
}
linear_of <- function(f, data = d, ...) {
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(f), ...)
  model_data(m, data, "`test()`")
}

test_that("a variable that stands alone is its own column, and a factor a matrix with the names of its columns", {
  r <- linear_of(mu ~ 1 + x + sex)
  expect_identical(r$rows, 6L)
  expect_identical(r$columns$x, d$x)
  expect_identical(r$columns$y, d$y)
  expect_identical(r$columns$sex, matrix(c(0, 1, 0, 1, 0, 1), 6, dimnames = list(NULL, "sexM")))
  expect_identical(r$linear$mu$names, list("(Intercept)" = "(Intercept)", x = "x", sex = "sexM"))
  expect_identical(r$linear$mu$columns, c(x = "x", sex = "sex"))
  expect_identical(r$linear$sigma$names, list("(Intercept)" = "(Intercept)"))
  expect_identical(r$notes, character(0))
})

test_that("dates and whole numbers become numbers, differences of time become days", {
  e <- d
  e$wait <- as.difftime(c(24, 48, 72, 96, 120, 144), units = "hours")
  e$at <- as.POSIXct("2026-01-01", tz = "UTC") + 0:5
  expect_identical(linear_of(mu ~ 1 + day, e)$columns$day, as.double(20454:20459))
  expect_identical(linear_of(mu ~ 1 + n, e)$columns$n, d$n)
  expect_identical(linear_of(mu ~ 1 + wait, e)$columns$wait, c(1, 2, 3, 4, 5, 6))
  expect_identical(linear_of(mu ~ 1 + random(0 + at | n), e)$columns$at, 1767225600 + 0:5)
})

test_that("the same factor with two codings is two matrices, and one of the same name when they are equal", {
  m <- model_of(mu ~ 1 + sex, sigma ~ 0 + sex)
  r <- model_data(m, d, "`test()`")
  expect_identical(r$linear$mu$columns, c(sex = "sex"))
  expect_identical(r$linear$sigma$columns, c(sex = "sex (2)"))
  expect_identical(colnames(r$columns[["sex (2)"]]), c("sexF", "sexM"))
  r <- model_data(model_of(mu ~ 1 + sex, sigma ~ 1 + sex), d, "`test()`")
  expect_identical(r$linear$sigma$columns, c(sex = "sex"))
})

test_that("codings: treatment also for an ordered factor and whatever the options say, or the one that is given", {
  old <- options(contrasts = c("contr.sum", "contr.poly"))
  on.exit(options(old))
  r <- linear_of(mu ~ 1 + dose + old)
  expect_identical(r$linear$mu$names$dose, c("dosemid", "dosehigh"))
  expect_identical(r$columns$old[, "oldTRUE"], c(1, 0, 1, 0, 1, 0))
  e <- d
  contrasts(e$sex) <- "contr.sum"
  expect_identical(linear_of(mu ~ 1 + sex, e)$linear$mu$names$sex, "sexM")
  r <- linear_of(mu ~ 1 + sex, contrasts = list(sex = contr.sum))
  expect_identical(r$columns$sex[, "sex1"], c(1, -1, 1, -1, 1, -1))
  own <- matrix(c(0.5, -0.5), 2, dimnames = list(c("M", "F"), "MF"))
  r <- linear_of(mu ~ 1 + sex, contrasts = list(sex = own))
  expect_identical(r$columns$sex[, "sexMF"], c(-0.5, 0.5, -0.5, 0.5, -0.5, 0.5))
})

test_that("text is a factor whose levels are in the order of the C locale", {
  expect_identical(linear_of(mu ~ 0 + town)$linear$mu$names$town, c("townBari", "townasti", "townrome"))
})

test_that("the columns are those of model.matrix()", {
  f <- ~ 1 + x * sex + poly(x, 2) + I(x^2) + sex:town + X + log(x)
  r <- linear_of(mu ~ 1 + x * sex + poly(x, 2) + I(x^2) + sex:town + X + log(x))
  e <- d
  e$town <- factor(e$town, levels = c("Bari", "asti", "rome"))
  want <- model.matrix(f, e, contrasts.arg = list(sex = "contr.treatment", town = "contr.treatment"))
  columns <- r$linear$mu$columns
  got <- do.call(cbind, c(list(rep(1, 6)), lapply(columns[!is.na(columns)], function(nm) r$columns[[nm]])))
  expect_identical(unlist(r$linear$mu$names, use.names = FALSE), colnames(want))
  # 14 columns for 6 rows: those that lm() leaves out are left out
  out <- names(which(is.na(coef(lm.fit(want, d$y)))))
  expect_identical(r$linear$mu$left_out, out)
  expect_identical(unname(got), unname(want[, !(colnames(want) %in% out)]))
})

test_that("one level of rows that are not there goes, and is said", {
  e <- d[d$dose != "mid", ]
  r <- linear_of(mu ~ 1 + dose, e)
  expect_identical(r$linear$mu$names$dose, "dosehigh")
  expect_identical(r$notes, "`dose`: level `mid` has no rows and is left out.")
})

test_that("a named list is read as a data frame", {
  same <- c("rows", "columns", "linear", "notes")
  expect_identical(linear_of(mu ~ 1 + x + sex, as.list(d))[same], linear_of(mu ~ 1 + x + sex)[same])
})

test_that("a short vector of the session is an option of a function", {
  k <- 2
  cuts <- c(0, 3, 6)
  r <- linear_of(mu ~ 1 + poly(x, k) + cut(x, cuts))
  expect_identical(r$linear$mu$names[["poly(x, k)"]], c("poly(x, k)1", "poly(x, k)2"))
  expect_identical(r$linear$mu$names[["cut(x, cuts)"]], "cut(x, cuts)(3,6]")
})

test_that("a variable that is not in the data", {
  outside <- rnorm(6)
  refused(linear_of(mu ~ 1 + outside), "unknown_name", c("`outside`", "`data`", "outside"))
  refused(linear_of(mu ~ 1 + log(agee)), "unknown_name", "`agee`")
  refused(linear_of(mu ~ 1 + sexx), "unknown_name", c("`sexx`", "Did you mean `sex`?"))
  refused(linear_of(mu ~ 1 + d$x), "unknown_name", c("`d`", "`$`"))
  k <- 3
  refused(linear_of(mu ~ 1 + k), "unknown_name", "`k`")
  refused(linear_of(mu ~ 1 + x + k), "invalid_value", "variable lengths differ")
  e <- d
  e$y <- NULL
  refused(linear_of(mu ~ 1 + x, e), "unknown_name", "`y`")
})

test_that("missing values are refused, all the columns together", {
  e <- d
  e$x[c(2, 5)] <- NA
  e$town[1] <- NA
  e$y[3] <- NaN
  refused(linear_of(mu ~ 1 + x + town, e), "missing_value", c("`y`: 1 row (3)", "`x`: 2 rows (2, 5)", "`town`: 1 row (1)"))
  expect_identical(linear_of(mu ~ 1 + sex, within(e, y <- 1:6))$rows, 6L)
  e <- d[rep(1:6, 3), ]
  e$x[1:9] <- NA
  refused(linear_of(mu ~ 1 + x, e), "missing_value", "`x`: 9 rows (1, 2, 3, 4, 5 and 4 more)")
})

test_that("numbers that are not finite", {
  e <- d
  e$x[2] <- 0
  refused(linear_of(mu ~ 1 + log(x), e), "invalid_value", c("`log(x)`", "row 2"))
  e$x[2] <- Inf
  refused(linear_of(mu ~ 1 + x, e), "invalid_value", c("`x`", "row 2"))
})

test_that("types that are not read, and data that are not a table", {
  e <- d
  e$x <- complex(real = 1:6)
  refused(linear_of(mu ~ 1 + x, e), "invalid_value", c("`x`", "complex"))
  e$x <- d$X
  expect_identical(linear_of(mu ~ 1 + x, within(e, x <- x > 3))$columns$x[, "xa"], c(0L, 0L, 0L, 1L, 1L, 1L))
  e$y <- d$X
  refused(linear_of(mu ~ 1, e), "invalid_value", c("`y`", "matrix"))
  e <- d
  e$x <- as.list(1:6)
  refused(linear_of(mu ~ 1 + x, e), "invalid_value", c("`x`", "list"))
  e$x <- structure(as.double(1:6), class = "integer64")
  refused(linear_of(mu ~ 1 + x, e), "invalid_value", c("`x`", "integer64"))
  refused(linear_of(mu ~ 1 + x, d[0, ]), "invalid_value", "no rows")
  refused(linear_of(mu ~ 1 + x, as.matrix(1:6)), "invalid_value", "`data` must be a data frame")
  refused(linear_of(mu ~ 1 + x, list(y = 1:6, x = 1:3)), "invalid_value", c("`x`", "3", "6"))
  e <- d
  e$sex <- factor("F")
  refused(linear_of(mu ~ 1 + sex, e), "invalid_value", c("`sex`", "one level"))
})

test_that("contrasts that do not fit", {
  refused(linear_of(mu ~ 1 + sex, contrasts = list(town = contr.sum)), "unknown_name", "`town`")
  refused(linear_of(mu ~ 1 + sex, contrasts = list(sex = contr.sum(3))), "invalid_value", c("`sex`", "3 rows", "2 levels"))
  refused(linear_of(mu ~ 1 + sex, contrasts = list(sex = "contr.none")), "invalid_value", c("`sex`", "contr.none"))
})

test_that("the response of an ordered law, and a response of 0 and 1", {
  m <- laplace_model(response = dose, distrib = ordinal_distrib(), formula = list(mu ~ 1 + x))
  r <- model_data(m, d, "`test()`")
  expect_identical(r$columns$dose, d$dose)
  refused(
    model_data(laplace_model(response = sex, distrib = ordinal_distrib(), formula = list(mu ~ 1 + x)), d, "`test()`"),
    "invalid_value", c("`sex`", "ordered")
  )
  refused(
    model_data(laplace_model(response = dose, distrib = ordinal_distrib(), formula = list(mu ~ 1 + x, mu[3] ~ 1)), d, "`test()`"),
    "invalid_value", c("`mu[3]`", "3 levels", "2 comparisons")
  )
  zero_one <- function(response, data = d) {
    m <- eval(bquote(laplace_model(response = .(as.name(response)), distrib = bernoulli_distrib(), formula = list(mu ~ 1 + x))))
    model_data(m, data, "`test()`")
  }
  r <- zero_one("sex")
  expect_identical(r$columns$sex, c(0L, 1L, 0L, 1L, 0L, 1L))
  expect_identical(r$notes, "`sex`: `F` counts as 0 and `M` as 1.")
  expect_identical(zero_one("old")$columns$old, c(1L, 0L, 1L, 0L, 1L, 0L))
  expect_identical(zero_one("dose", d[d$dose != "mid", ])$columns$dose, c(0L, 1L, 0L, 1L))
  refused(zero_one("dose"), "invalid_value", c("`dose`", "3 levels", "bernoulli"))
  refused(
    model_data(laplace_model(response = sex, distrib = gaussian1_distrib(), formula = list(mu ~ 1)), d, "`test()`"),
    "invalid_value", c("`sex`", "factor", "gaussian1")
  )
})

test_that("a response that is also a variable of another equation keeps both forms", {
  m <- laplace_model(
    response = c(old, y),
    distrib = gaussian_copula(margins = list(bernoulli_distrib(), gaussian1_distrib())),
    formula = list(mu[old] ~ 1 + x, mu[y] ~ 1 + old)
  )
  r <- model_data(m, d, "`test()`")
  expect_identical(r$columns$old, c(1L, 0L, 1L, 0L, 1L, 0L))
  expect_identical(r$linear[["mu[y]"]]$columns, c(old = "old (2)"))
})

test_that("censored responses: ends may be infinite; a constant size is a column", {
  e <- d
  e$lower <- c(1, 2, 3, 4, 5, 6)
  e$upper <- c(1, 3, Inf, 4, 6, 7)
  m <- laplace_model(
    response = interval_censored_response(lower = lower, upper = upper), distrib = weibull_distrib(), formula = list(m ~ 1)
  )
  expect_identical(model_data(m, e, "`test()`")$columns[c("lower", "upper")], list(lower = e$lower, upper = e$upper))
  m <- laplace_model(response = n, distrib = binomial_distrib(size = 10), formula = list(mu ~ 1))
  expect_identical(model_data(m, d, "`test()`")$columns[["(size)"]], rep(10, 6))
})

test_that("coefficient_names() with data", {
  m <- laplace_model(
    response = y,
    distrib = gaussian1_distrib(),
    formula = list(mu ~ 1 + x + sex:x + s(n), sigma ~ 0 + town)
  )
  expect_identical(
    coefficient_names(model = m, data = d),
    c("mu", "mu:(Intercept)", "mu:x", "mu:x:sexM", "mu:s(n)", "mu:s(n):lambda",
      "sigma", "sigma:townBari", "sigma:townasti", "sigma:townrome")
  )
})

test_that("shared and fixed name coefficients that are there", {
  with <- function(...) linear_of(mu ~ 1 + sex + x + dose, ...)
  expect_identical(with(fixed = c("mu:sexM" = 1))$rows, 6L)
  refused(with(fixed = c("mu:sexF" = 1)), "unknown_name", c("`mu:sexF`", "`mu:sexM`"))
  refused(with(fixed = c("mu:dose" = 1)), "invalid_value", c("`mu:dose`", "`mu:dosemid`", "`mu:dosehigh`"))
  m <- laplace_model(
    response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + dose, sigma ~ 1 + dose),
    shared = list(c("mu:dose", "sigma:dose"))
  )
  refused(model_data(m, d, "`test()`"), "invalid_value", c("`mu:dose`", "`mu:dosemid`"))
  m <- laplace_model(
    response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + sex, sigma ~ 1 + sex),
    shared = list(c("mu:sexM", "sigma:sexX"))
  )
  refused(model_data(m, d, "`test()`"), "unknown_name", "`sigma:sexX`")
})

test_that("two columns that end with one name", {
  e <- d
  e$sexM <- 1:6
  refused(linear_of(mu ~ 1 + sex + sexM, e), "conflict", c("`mu`", "`sexM`"))
})
