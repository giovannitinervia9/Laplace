# From the names of the library to those of R. The names of the library are written here by hand, from the C++ sources: the
# labels of lower_plain.cpp and lower_penalties.cpp, the equations of a part of a term, the blocks.

n <- 24L
d <- list(
  y = as.double(1:n), x = sin(1:n), z = cos(1:n), u = sin(3 * (1:n)), t = rep(1:6, 4), sex = factor(rep(c("F", "M"), n / 2)),
  t_factor = factor(rep(1:6, 4)), g = factor(rep(c("a", "b]", "c, x"), n / 3)), X = matrix(sin(2:(2 * n + 1)), n)
)
names_of <- function(..., distrib = gaussian1_distrib(), blocks = NULL, shared = NULL) {
  m <- laplace_model(response = y, distrib = distrib, formula = list(...), blocks = blocks, shared = shared)
  fit_request(model = m, data = d, where = "`test()`")$names
}
paths <- function(book, equation, term, label) {
  coefficient_paths(data.frame(equation = equation, term = term, label = label), book)
}
hyper <- function(book, equation, term, name, part = "", estimate = 2) {
  k <- length(name)
  hyperparameter_rows(data.frame(
    equation = equation, term = term, part = rep(part, length.out = k), name = name, estimate = rep(estimate, k), standard_error = rep(0.5, k),
    free_estimate = rep(log(estimate), k), free_standard_error = rep(0.25, k), state = rep("estimated", k)
  ), book)
}

test_that("coefficients of the linear part, of smooths and of penalized terms", {
  b <- names_of(mu ~ 1 + x + sex + poly(z, 2) + s(u, by = sex) + s(t, smoother = bspline_smooth(k = 5)) + lasso(X))
  expect_identical(
    paths(b, "mu", c("intercept", rep("linear(x, sex, poly(z, 2))", 4)), c("intercept", "x", "sexM", "poly(z, 2)1", "poly(z, 2)2")),
    paste0("mu:", c("(Intercept)", "x", "sexM", "poly(z, 2)1", "poly(z, 2)2"))
  )
  expect_identical(
    paths(b, "mu", "s(u, by = sex)", c("sex[F], basis[1]", "sex[M], basis[12]")),
    paste0("mu:s(u, by = sex):basis", c("[1, F]", "[12, M]"))
  )
  expect_identical(paths(b, "mu", "s(t)", "basis[3]"), "mu:s(t):basis[3]")
  expect_identical(paths(b, "mu", "lasso(X)", c("X1", "X2")), c("mu:lasso(X):X1", "mu:lasso(X):X2"))
  expect_error(paths(b, "tau", "intercept", "intercept"), class = "laplace_error_internal_error")
  expect_identical(
    hyper(b, "mu", "s(u, by = sex)", c("lambda", "lambda"), c("sex[F]", "sex[M]"))$name,
    paste0("mu:s(u, by = sex):lambda", c("[F]", "[M]"))
  )
})

test_that("effects, with levels that look like the rest of a label", {
  b <- names_of(mu ~ 1 + random(1 + x | g))
  expect_identical(
    paths(b, "mu", "random(1 + x | g)", c("g[a]", "g[b]]", "g[b]], x", "g[c, x]", "g[c, x], x")),
    paste0("mu:random(1 + x | g):", c("(Intercept)[a]", "(Intercept)[b]]", "x[b]]", "(Intercept)[c, x]", "x[c, x]"))
  )
  expect_identical(
    hyper(b, "mu", "random(1 + x | g)", c("sd[1]", "sd[x]", "correlation"))$name,
    paste0("mu:random(1 + x | g):", c("sd[(Intercept)]", "sd[x]", "cor[(Intercept), x]"))
  )
})

test_that("a block of terms, and a term that the library needs as a block", {
  b <- names_of(mu ~ 1 + random(1 + x | g, block = "u"), sigma ~ 1 + random(1 | g, block = "u"))
  expect_identical(
    paths(b, "", "u", c("g[a], mu:(Intercept)", "g[b]], mu:x", "g[a], sigma:(Intercept)")),
    c("mu:random(1 + x | g):(Intercept)[a]", "mu:random(1 + x | g):x[b]]", "sigma:random(1 | g):(Intercept)[a]")
  )
  expect_identical(
    hyper(b, "", "u", c("sd[mu:(Intercept)]", "sd[mu:x]", "sd[sigma:(Intercept)]", "correlation[2]"))$name,
    c("mu:random(1 + x | g):sigma[(Intercept)]", "mu:random(1 + x | g):sigma[x]", "sigma:random(1 | g):sigma", "u:cor[mu:(Intercept), sigma:(Intercept)]")
  )
  b <- names_of(mu ~ 1 + random(1 | g, subformulas = list(sigma ~ 1)))
  term <- "mu:random(1 | g)"
  expect_identical(paths(b, "", term, c("g[a], 1", "g[c, x], 1")), paste0(term, ":(Intercept)[", c("a", "c, x"), "]"))
  expect_identical(paths(b, paste0(term, ".sd"), "intercept", "intercept"), paste0(term, ":sigma:(Intercept)"))
  expect_identical(nrow(hyper(b, "", term, c("sd", "sd[1]"))), 0L)  # the library writes the second
  b <- names_of(mu ~ 1 + random(1 | g, distrib = logistic_distrib(), subformulas = list(sigma ~ 1)))
  expect_identical(paths(b, paste0(term, ".sigma"), "intercept", "intercept"), paste0(term, ":sigma:(Intercept)"))
})

test_that("equations inside terms", {
  b <- names_of(mu ~ 1 + nl(fn = ~ A * exp(-k * t), subformulas = list(A ~ 1 + x, k ~ 1 + random(1 | g))) + seg(t) + jump(x))
  expect_identical(paths(b, "mu.A", c("intercept", "linear(x)"), c("intercept", "x")), paste0("mu:nl():A:", c("(Intercept)", "x")))
  expect_identical(paths(b, "mu.k", "random(1 | g)", "g[a]"), "mu:nl():k:random(1 | g):(Intercept)[a]")
  expect_identical(hyper(b, "mu.k", "random(1 | g)", "sd[1]")$name, "mu:nl():k:random(1 | g):sigma")
  expect_identical(hyper(b, "mu.k", "random(1 | g)", "sd")$name, "mu:nl():k:random(1 | g):sigma")
  expect_identical(
    paths(b, c("mu.position[1]", "mu.change[1]", "mu.position[1] (2)", "mu.change[1] (2)"), "intercept", "intercept"),
    paste0("mu:", c("seg(t):psi[1]", "seg(t):gamma[1]", "jump(x):psi[1]", "jump(x):delta[1]"), ":(Intercept)")
  )
  b <- names_of(
    mu ~ 1 + gas(p_cross = c(sigma = 1), subformulas = list(omega ~ 0 + x), init = estimated_init(formula = ~ 1)), 
    sigma ~ 1 + gas(init = estimated_init(formula = ~ 1))
  )
  expect_identical(
    paths(b, c("mu.kappa[1]", "mu.kappa[sigma, 1]", "mu.step", "mu.start", "sigma.xi[1]"),
          c("intercept", "intercept", "linear(x)", "intercept", "intercept"), c("intercept", "intercept", "x", "intercept", "intercept")),
    c("mu:gas():kappa[1]:(Intercept)", "mu:gas():kappa[sigma, 1]:(Intercept)", "mu:gas():omega:x", "mu:gas():init:(Intercept)",
      "sigma:gas():xi[1]:(Intercept)")
  )
})

test_that("shared quantities have the name of the first", {
  b <- names_of(mu ~ 1 + x + s(z), sigma ~ 1 + x + s(z), shared = list(c("mu:x", "sigma:x"), c("mu:s(z)", "sigma:s(z)")))
  expect_identical(paths(b, "mu:x", "linear(x)", "x"), "mu:x")
  expect_identical(paths(b, "mu:s(z)", "s(z)", "basis[2]"), "mu:s(z):basis[2]")
  expect_identical(hyper(b, "mu:s(z)", "s(z)", "lambda")$name, "mu:s(z):lambda")
  b <- names_of(mu ~ 1 + x, sigma ~ 1 + z, shared = list(c("mu:x", "sigma:z")))
  expect_identical(paths(b, "", "mu:x", "1"), "mu:x")
})

test_that("components, and a tensor product", {
  b <- names_of(mu ~ 1 + x, distrib = mixture_distrib(distrib = gaussian1_distrib(), components = 2))
  expect_identical(paths(b, c("mu[1]", "mu[2]"), "linear(x)", "x"), c("mu[1]:x", "mu[2]:x"))
  expect_identical(paths(b, "component_weight[1]", "intercept", "intercept"), "weight[1]:(Intercept)")
  b <- names_of(mu ~ 1 + te(x, z))
  expect_identical(hyper(b, "mu", "te(x, z)", c("lambda[1]", "lambda[2]"))$name, paste0("mu:te(x, z):lambda[", c("x", "z"), "]"))
})

test_that("a precision is the inverse of a squared standard deviation", {
  b <- names_of(mu ~ 1 + penalized(0 + t_factor, distrib = mvgaussian2_distrib(precision = random_walk_matrix(order = 1))))
  r <- hyper(b, "mu", "penalized(0 + t_factor)", "sd")
  expect_identical(r$name, "mu:penalized(0 + t_factor):precision")
  expect_equal(c(r$estimate, r$se, r$free_estimate, r$free_se), c(1 / 4, 2 * 0.5 / 8, -2 * log(2), 2 * 0.5 / 2))
})

test_that("a scale of `joint_penalized()` has the name of its equation, in the library and in R", {
  m <- laplace_model(
    response = y, distrib = gamma1_distrib(),
    formula = list(mu ~ 1 + penalized(X, block = "b"), phi ~ 1 + penalized(X, block = "b")),
    blocks = joint_penalized(block = "b", distrib = mvgaussian1_distrib(), hyper = c("sd[phi]" = 1))
  )

  text <- description_text(model_data(m, d, "`test()`")$model)
  expect_match(gsub("[ \n]", "", text), '"sd[phi]":{"state":"hold","value":1}', fixed = TRUE)
})
