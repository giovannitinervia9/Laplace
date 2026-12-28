# New rows, terms that read the whole column, and columns that are combinations of others. Expected values by hand.
d <- data.frame(
  y = c(1.5, 2, 3, 4.5, 5, 7, 6, 8),
  x = c(1, 2, 3, 4, 5, 6, 7, 9),
  z = c(0.3, 1, 0.2, 1.7, 0, 1, 0.5, 2),
  id = c(3L, 3L, 1L, 1L, 2L, 2L, 5L, 5L),
  sex = c("F", "M", "F", "M", "F", "M", "F", "M"),
  site = factor(c("a", "a", "b", "b", "a", "a", "b", "b")),
  old = c(TRUE, FALSE, FALSE, TRUE, TRUE, FALSE, FALSE, TRUE),
  day = as.Date("2026-01-01") + 0:7,
  year = factor(c(2001, 2002, 2004, 2001, 2002, 2004, 2001, 2002), levels = 2001:2004),
  stringsAsFactors = FALSE
)
d$X <- matrix(c(1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 1, 1, 0, 0, 1, 1), 8, dimnames = list(NULL, c("a", "b")))

data_of <- function(f, data = d, ...) {
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = if (is.list(f)) f else list(f), ...)
  model_data(m, data, "`test()`")
}
rows_of <- function(r, data, ...) new_rows(r$learned, data, "`test()`", ...)
mu_of <- function(r) jsonlite::fromJSON(description_text(r$model), simplifyVector = FALSE)$parameters$mu$terms

# The rows of the fit, given one at a time as new rows, must have the columns that they had.
expect_same_rows <- function(r, data, info = NULL) {
  part <- function(x, i) if (is.null(dim(x))) x[i] else as.matrix(x[i, , drop = FALSE])
  plain <- function(x) if (is.factor(x)) as.character(x) else x
  n <- r$rows
  for (i in unique(c(1L, 2L, n))) {
    one <- lapply(data[r$learned_from], part, i)
    got <- rows_of(r, one)
    expect_identical(got$rows, 1L, info = info)
    for (nm in setdiff(names(got$columns), "(row)")) {  # new rows are counted from one
      a <- got$columns[[nm]]
      expect_equal(plain(if (is.null(dim(a))) a else as.matrix(a)), plain(part(r$columns[[nm]], i)), tolerance = 1e-12, info = paste(info, nm))
    }
  }
}

test_that("a row of the fit has the same columns as a new row", {
  cuts <- c(0, 3, 10)
  r <- data_of(list(
    mu ~ 1 + poly(x, 2) * sex + scale(z) + site:x + cut(x, cuts) + day + X[, "a"] + factor(z > 0.4) + s(x, by = old, smoother = bspline_smooth(order = 1)) +
      random(1 + sex + z | id) + random(1 | id:site) + penalized(0 + year, distrib = mvgaussian1_distrib(covariance = common_scale_matrix(correlation = ar1_matrix()))) + lasso(X),
    sigma ~ 1 + te(x, id) + sex
  ))
  r$learned_from <- names(d)
  expect_same_rows(r, d)
})

test_that("new rows are read with the levels and the codings of the fit, and need no response", {
  r <- data_of(mu ~ 1 + z + sex + poly(x, 2), contrasts = list(sex = contr.sum))
  got <- rows_of(r, data.frame(x = 2.5, sex = "M", z = 1.5))
  expect_identical(names(got), c("rows", "columns", "undetermined"))
  expect_identical(got$columns$z, 1.5)
  expect_identical(as.vector(got$columns$sex), -1)
  expect_equal(as.vector(got$columns[["poly(x, 2)"]]), as.vector(predict(poly(d$x, 2), 2.5)))
  expect_null(got$columns$y)
  expect_identical(length(got$undetermined), 0L)
  # only the columns that are asked for are made, and only their variables are needed
  expect_identical(rows_of(r, list(z = 1:2), columns = "z")$columns, list(z = 1:2))
})

test_that("a level that the fit does not have", {
  r <- data_of(mu ~ 1 + sex + s(x, by = site) + random(1 | id) + random(1 | site:id))
  new <- list(x = c(1, 2), sex = c("F", "M"), site = c("a", "b"), id = c(3, 9))
  got <- rows_of(r, new)
  expect_identical(as.character(got$columns$id), c("3", "9"))
  expect_identical(levels(got$columns$id), c("1", "2", "3", "5", "9"))
  expect_identical(as.character(got$columns[["site:id"]]), c("a:3", "b:9"))
  new$sex[2L] <- "X"
  refused(rows_of(r, new), "unknown_name", c("`sex`", "`X`", "`F`, `M`", "row 2"))
  new$sex[2L] <- "M"
  new$site <- c("a", "c")
  refused(rows_of(r, new), "unknown_name", c("`site`", "`c`", "`a`, `b`"))
  # a level without rows in the fit is one that the fit does not have, unless its law gives it a place
  new <- data.frame(year = factor("2003", levels = 2001:2004))
  refused(rows_of(data_of(mu ~ 1 + year), new), "unknown_name", c("`year`", "`2003`"))
  r <- data_of(mu ~ 1 + penalized(0 + year, distrib = mvgaussian1_distrib(covariance = common_scale_matrix(correlation = ar1_matrix()))))
  expect_identical(as.vector(rows_of(r, new)$columns[["year"]]), c(0, 0, 1, 0))
})

test_that("new rows that cannot be read", {
  r <- data_of(mu ~ 1 + x + day + sex + X + log(z + 1))
  new <- d[1:3, ]
  refused(rows_of(r, new[setdiff(names(new), "x")]), "unknown_name", c("`x`", "`newdata`"))
  refused(rows_of(r, within(new, x[2] <- NA)), "missing_value", c("`x`", "2", "`newdata`"))
  refused(rows_of(r, within(new, day <- 1:3)), "invalid_value", c("`day`", "numbers", "a date"))
  refused(rows_of(r, within(new, sex <- 1:3)), "invalid_value", c("`sex`", "numbers", "a factor"))
  refused(rows_of(r, within(new, X <- X[, 1L, drop = FALSE])), "invalid_value", c("`X`", "1 column", "2 columns"))
  refused(rows_of(r, within(new, X <- X[, 2:1])), "invalid_value", c("`X`", "`b`, `a`"))
  refused(suppressWarnings(rows_of(r, within(new, z[1] <- -5))), "invalid_value", c("log(z + 1)", "row 1"))
  refused(rows_of(r, 3), "invalid_value", "`newdata`")
})

test_that("a value of the session is that of the fit", {
  cuts <- c(0, 3, 10)
  r <- data_of(mu ~ 1 + cut(x, cuts))
  cuts <- c(0, 5, 10)
  expect_identical(as.vector(rows_of(r, data.frame(x = 4))$columns[[1L]]), 1)
})

test_that("a term that reads the whole column is refused", {
  whole <- list(
    mu ~ 1 + I(x / max(x)), mu ~ 1 + I(x - mean(x)), mu ~ 1 + cut(x, 3), mu ~ 1 + I(rank(z)), mu ~ 1 + I(cumsum(z)),
    mu ~ 1 + I(x == max(x)), mu ~ 1 + I(z > median(z)):sex, mu ~ 1 + lasso(I(x / max(x)) + z), mu ~ 1 + random(1 + I(x / max(x)) | id)
  )
  for (f in whole) {
    refused(data_of(f), "invalid_value", c("reads the whole column", "in the data"))
  }
  err <- tryCatch(data_of(mu ~ 1 + z + I(x / max(x))), error = conditionMessage)
  expect_match(err, "`I(x/max(x))`", fixed = TRUE)
  safe <- list(
    mu ~ 1 + poly(x, 2) * sex, mu ~ 1 + scale(x), mu ~ 1 + splines::ns(x, 3), mu ~ 1 + factor(x > 3), mu ~ 1 + log(x),
    mu ~ 1 + cut(x, c(0, 2, 10)), mu ~ 1 + I(x > 3), mu ~ 1 + rowSums(X), mu ~ 1 + as.integer(factor(sex, levels = c("F", "M"))),
    mu ~ 1 + as.integer(site), mu ~ 1 + format(day, "%u")
  )
  for (f in safe) expect_identical(data_of(f)$rows, 8L, info = deparse1(f))
})

test_that("a column that is a combination of those before it is left out", {
  e <- d
  e$twice <- 2 * e$x + 1
  r <- data_of(mu ~ 1 + x + z + twice, e)
  expect_identical(r$linear$mu$left_out, "twice")
  expect_null(r$columns$twice)
  expect_identical(mu_of(r), list(list(kind = "intercept"), list(kind = "linear", columns = list("x", "z"))))
  expect_identical(r$notes, "`mu:twice` is left out: its column is a linear combination of the columns before it.")
  # the later column goes, whatever the order
  expect_identical(data_of(mu ~ 1 + twice + z + x, e)$linear$mu$left_out, "x")
  # a column of one value is a combination of the constant
  e$one <- 5
  r <- data_of(mu ~ 1 + one, e)
  expect_null(mu_of(r))  # what the library takes when nothing is said: the constant
  expect_identical(r$linear$mu$left_out, "one")
  expect_identical(data_of(mu ~ 0 + one, e)$linear$mu$left_out, character(0))
  # each equation by itself
  r <- data_of(list(mu ~ 1 + x + twice, sigma ~ 1 + twice), e)
  expect_identical(r$linear$mu$left_out, "twice")
  expect_identical(r$linear$sigma$left_out, character(0))
  expect_identical(r$columns$twice, e$twice)
})

test_that("equations with the same formula share their columns, and each has its own comparison", {
  e <- d
  e$twice <- 2 * e$x
  f <- list(mu ~ 1 + x + twice, sigma ~ 1 + x + twice)
  r <- data_of(f, e)
  expect_identical(lapply(r$linear, function(l) l$left_out), list(mu = "twice", sigma = "twice"))
  expect_identical(rows_of(r, list(x = 1:2, twice = c(2, 5)))$undetermined, list(mu = c(FALSE, TRUE), sigma = c(FALSE, TRUE)))
  r <- data_of(f, e, fixed = c("mu:x" = 1))
  expect_identical(lapply(r$linear, function(l) l$left_out), list(mu = character(0), sigma = "twice"))
  r <- data_of(f, e, fixed = c("sigma:x" = 1))
  expect_identical(lapply(r$linear, function(l) l$left_out), list(mu = "twice", sigma = character(0)))
  expect_identical(r$columns$twice, e$twice)
  refused(data_of(list(mu ~ 1 + x, sigma ~ 1 + x + s(x))), "not_identified", c("equation of `sigma`", "`sigma:s(x)`"))
})

test_that("an empty cell of an interaction", {
  e <- d[!(d$sex == "M" & d$site == "b"), ]
  r <- data_of(mu ~ 1 + sex * site, e)
  expect_identical(r$linear$mu$left_out, "sexM:siteb")
  expect_null(r$columns[["sex:site"]])
  e <- d
  e$g <- factor(c("a", "b", "c", "a", "b", "c", "a", "b"))
  e <- e[!(e$g == "c" & e$sex == "M"), ]
  r <- data_of(mu ~ 1 + sex * g, e)
  expect_identical(r$linear$mu$left_out, "sexM:gc")
  expect_identical(colnames(r$columns[["sex:g"]]), "sexM:gb")
  expect_identical(r$linear$mu$names[["sex:g"]], c("sexM:gb", "sexM:gc"))
  # the name is still one that `fixed` and `shared` can use
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + sex * g))
  expect_true("mu:sexM:gc" %in% coefficient_names(model = m, data = e))
  # only the rows of the empty cell cannot be computed
  new <- expand.grid(sex = c("F", "M"), g = c("a", "b", "c"), stringsAsFactors = FALSE)
  got <- rows_of(r, new)
  expect_identical(got$undetermined, list(mu = c(FALSE, FALSE, FALSE, FALSE, FALSE, TRUE)))
  expect_identical(colnames(got$columns[["sex:g"]]), "sexM:gb")
})

test_that("a column of one value, in new rows with another", {
  e <- d
  e$one <- 5
  r <- data_of(mu ~ 1 + x + one, e)
  expect_identical(rows_of(r, list(x = c(1, 20), one = c(5, 6)))$undetermined, list(mu = c(FALSE, TRUE)))
})

test_that("a coefficient that is held or shared is not compared", {
  e <- d
  e$twice <- 2 * e$x
  r <- data_of(mu ~ 1 + x + twice, e, fixed = c("mu:twice" = 1))
  expect_identical(r$linear$mu$left_out, character(0))
  r <- data_of(mu ~ 1 + x + twice, e, fixed = c("mu:x" = 1))
  expect_identical(r$linear$mu$left_out, character(0))
  for (pair in list(c("mu:twice", "sigma:twice"), c("sigma:twice", "mu:twice"))) {
    r <- data_of(list(mu ~ 1 + x + twice, sigma ~ 1 + twice), e, shared = list(pair))
    expect_identical(r$linear$mu$left_out, character(0))
  }
})

test_that("equations inside the terms are compared too", {
  e <- d
  e$twice <- 2 * e$z
  r <- data_of(mu ~ 1 + nl(fn = ~ a * exp(-b1 * x), subformulas = list(a ~ 1 + z + twice, b1 ~ 1)), e)
  expect_identical(r$notes, "`mu:nl():a:twice` is left out: its column is a linear combination of the columns before it.")
})

test_that("a linear column that a smooth already has does not act on", {
  words <- c("does not act on", "`mu:s(x)`")
  refused(data_of(mu ~ 1 + x + s(x)), "not_identified", c(words, "`x`"))
  refused(data_of(mu ~ 1 + I(2 * x) + s(x)), "not_identified", c(words, "I(2 * x)"))
  refused(data_of(mu ~ 1 + sex + x:sex + s(x, by = sex)), "not_identified", c("`sex:x` is", "`mu:s(x, by = sex)`"))
  refused(data_of(mu ~ 1 + poly(x, 2) + s(x)), "not_identified", "`poly(x, 2)` is")
  refused(data_of(mu ~ 1 + I(x + z^2) + I(z^2) + s(x)), "not_identified", "`I(x + z^2)`, `I(z^2)` are")
  refused(data_of(mu ~ 1 + I(x * z) + s(x, by = z)), "not_identified", "I(x * z)")
  refused(data_of(mu ~ 1 + x:z + te(x, z)), "not_identified", c("x:z", "`mu:te(x, z)`"))
  refused(data_of(mu ~ 1 + I(x^2) + s(x, smoother = bspline_smooth(order = 3))), "not_identified", "I(x^2)")
  refused(data_of(mu ~ 1 + x + s(x, smoother = pspline_smooth())), "not_identified", "`x`")
  fine <- list(
    mu ~ 1 + log(x) + s(x), mu ~ 1 + I(x^2) + s(x), mu ~ 1 + sex + s(x, by = sex), mu ~ 1 + z + s(x, by = z),
    mu ~ 1 + x + s(x, smoother = bspline_smooth(order = 1)), mu ~ 1 + x + s(x, smoother = cyclic_smooth(period = 10)), mu ~ 1 + z + s(x)
  )
  for (f in fine) expect_identical(data_of(f)$rows, 8L, info = deparse1(f))
  expect_identical(data_of(mu ~ 1 + x + s(x), fixed = c("mu:x" = 1))$rows, 8L)
})

test_that("a sparse matrix in new rows", {
  skip_if_not_installed("Matrix")
  e <- as.list(d)
  e$X <- Matrix::Matrix(d$X, sparse = TRUE)
  r <- data_of(mu ~ 1 + lasso(X), e)
  got <- rows_of(r, list(X = e$X[2:3, ]))
  expect_equal(unname(as.matrix(got$columns$X)), unname(d$X[2:3, ]))
  # dense where it was sparse is the same
  expect_equal(unname(as.matrix(rows_of(r, list(X = d$X[2:3, ]))$columns$X)), unname(d$X[2:3, ]))
})

for (path in list.files(test_path("models"), full.names = TRUE)) {
  local({
    path <- path
    test_that(paste("new rows of", basename(path)), {
      skip_if(basename(path) == "A_levels_of_a_factor.txt", "three levels")
      lines <- readLines(path)
      m <- eval(parse(text = lines[seq_len(which(lines == "#----")[1L] - 1L)]), envir = new.env(parent = environment()))
      data <- simulated_data(m)
      r <- model_data(m, data, "`test()`")
      r$learned_from <- names(data)
      expect_same_rows(r, data, basename(path))
    })
  })
}

test_that("what is left out is what lm() leaves out, and a row that needs it is one that the rows of the fit do not span", {
  set.seed(4)
  for (i in 1:40) {
    n <- 30L
    e <- data.frame(y = rnorm(n), x = rnorm(n), a = factor(sample(3, n, TRUE)), b = factor(sample(3, n, TRUE)), c = factor(sample(2, n, TRUE)))
    e <- e[!(e$a == sample(3, 1) & e$b == sample(3, 1)), ]
    e$x2 <- e$x - 3 * (e$a == "2")
    f <- list(mu ~ 1 + a * b + c + x + x2, mu ~ 0 + a * b * c + x2 + x, mu ~ 1 + x2 + a:c + b:c + x)[[i %% 3 + 1]]
    X <- model.matrix(f[-2L], e)
    r <- data_of(f, e)
    expect_identical(r$linear$mu$left_out, colnames(X)[is.na(lm.fit(X, e$y)$coefficients)], info = paste("case", i))
    new <- data.frame(x = rnorm(12), a = factor(sample(3, 12, TRUE), 1:3), b = factor(sample(3, 12, TRUE), 1:3), c = factor(sample(2, 12, TRUE), 1:2))
    new$x2 <- new$x - 3 * (new$a == "2") * rep(1:0, 6)
    N <- model.matrix(f[-2L], new)
    outside <- vapply(1:12, function(k) qr(rbind(X, N[k, ]))$rank > qr(X)$rank, NA)
    got <- rows_of(r, new)$undetermined
    expect_identical(if (length(got) > 0L) got$mu else logical(12), outside, info = paste("case", i))
  }
})
