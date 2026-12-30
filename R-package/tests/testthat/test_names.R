names_of <- function(...) coefficient_names(model = laplace_model(...))

test_that("the names of equations, columns, terms and hyperparameters", {
  expect_identical(
    names_of(
      response = y,
      distrib = gaussian1_distrib(),
      formula = list(mu ~ 1 + age + age:sex + offset(z) + s(x) + te(lon, lat) + random(1 + time | id), sigma ~ 0 + sex)
    ),
    c(
      "mu", "mu:(Intercept)", "mu:age", "mu:age:sex",
      "mu:s(x)", "mu:s(x):lambda",
      "mu:te(lon, lat)", "mu:te(lon, lat):lambda[lon]", "mu:te(lon, lat):lambda[lat]",
      "mu:random(1 + time | id)", "mu:random(1 + time | id):sd[(Intercept)]", "mu:random(1 + time | id):sd[time]",
      "mu:random(1 + time | id):cor[(Intercept), time]",
      "sigma", "sigma:sex"
    )
  )
})

test_that("the names inside a term, of a block and of the copula of the responses", {
  expect_identical(
    names_of(
      response = c(cost, stay),
      distrib = student_t_copula(
        margins = list(gaussian1_distrib(), fixed_distrib(distrib = gamma1_distrib(), values = c(phi = 1))),
        subformulas = list(cor ~ 1 + severity)
      ),
      formula = list(
        mu[cost] ~ 1 + seg(t, linear = FALSE, subformulas = list(psi ~ 1 + random(1 | id))) + random(1 | h, block = "u"),
        mu[stay] ~ 0 + random(1 | h, block = "u"),
        sigma ~ 1
      )
    ),
    c(
      "mu[cost]", "mu[cost]:(Intercept)",
      "mu[cost]:seg(t)",
      "mu[cost]:seg(t):psi[1]", "mu[cost]:seg(t):psi[1]:(Intercept)",
      "mu[cost]:seg(t):psi[1]:random(1 | id)", "mu[cost]:seg(t):psi[1]:random(1 | id):sigma",
      "mu[cost]:seg(t):gamma[1]", "mu[cost]:seg(t):gamma[1]:(Intercept)",
      "mu[cost]:random(1 | h)", "mu[cost]:random(1 | h):sigma",
      "mu[stay]", "mu[stay]:random(1 | h)", "mu[stay]:random(1 | h):sigma",
      "sigma[cost]", "sigma[cost]:(Intercept)",
      "copula:cor[cost, stay]", "copula:cor[cost, stay]:(Intercept)", "copula:cor[cost, stay]:severity",
      "copula:nu", "copula:nu:(Intercept)",
      "u:cor[mu[cost]:(Intercept), mu[stay]:(Intercept)]"
    )
  )
})

test_that("the names of a model written with `shared` and `fixed` are those without them", {
  formula <- list(mu ~ 1 + x + s(z), sigma ~ 1 + x + s(z))
  expect_identical(
    names_of(
      response = y, distrib = gaussian1_distrib(), formula = formula,
      shared = list(c("mu:x", "sigma:x")), fixed = c("mu:s(z):lambda" = 1)
    ),
    names_of(response = y, distrib = gaussian1_distrib(), formula = formula)
  )
})

test_that("`update()` replaces whole equations and the other arguments", {
  shown <- function(m) capture.output(print(m))
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x, sigma ~ 1 + z))
  expect_identical(
    shown(update(m, formula = list(sigma ~ 1 + s(age)))),
    shown(laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x, sigma ~ 1 + s(age))))
  )
  expect_identical(
    shown(update(
      m, response = w, distrib = student_t1_distrib(), formula = list(nu ~ 1 + x), shared = list(c("mu:x", "nu:x")),
      fixed = c("sigma:z" = 0)
    )),
    shown(laplace_model(
      response = w, distrib = student_t1_distrib(), formula = list(mu ~ 1 + x, sigma ~ 1 + z, nu ~ 1 + x),
      shared = list(c("mu:x", "nu:x")), fixed = c("sigma:z" = 0)
    ))
  )
  held <- update(m, fixed = c("mu:x" = 1))
  expect_identical(shown(update(held)), shown(held))
  expect_identical(shown(update(held, fixed = NULL)), shown(m))
  effects <- laplace_model(
    response = y, distrib = gaussian1_distrib(),
    formula = list(mu ~ 1 + random(1 | g, block = "u"), sigma ~ 1 + random(1 | g, block = "u"))
  )
  expect_identical(
    shown(update(effects, blocks = joint_random(block = "u", distrib = student_t_copula()))),
    shown(laplace_model(
      response = y, distrib = gaussian1_distrib(),
      formula = list(mu ~ 1 + random(1 | g, block = "u"), sigma ~ 1 + random(1 | g, block = "u")),
      blocks = joint_random(block = "u", distrib = student_t_copula())
    ))
  )
})

test_that("the functions on a fitted model call it `object`", {
  first <- vapply(getNamespaceExports("laplace"), function(name) toString(names(formals(getExportedValue("laplace", name)))[1L]), "")
  expect_false(any(first %in% c("f", "fit")))
})
