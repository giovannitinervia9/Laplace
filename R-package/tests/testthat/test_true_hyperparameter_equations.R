# 40 groups of 8 rows; the effects of the last 20, the treated ones, are twice as large
data_of_groups <- function() {
  set.seed(3)
  d <- data.frame(g = factor(rep(1:40, each = 8)), x = stats::rnorm(320))
  d$treated <- factor(ifelse(as.integer(d$g) > 20, "yes", "no"))
  d$yes <- as.numeric(d$treated == "yes")
  d$no <- 1 - d$yes
  u <- stats::rnorm(40, sd = 0.5) * rep(c(1, 2), each = 20)
  v <- stats::rnorm(40, sd = 0.7)
  w <- 0.5 * v + stats::rnorm(40, sd = 0.6)
  d$y <- 1 + 0.5 * d$x + u[d$g] + stats::rnorm(320, sd = 0.5)
  d$z <- stats::rnorm(320)
  d$y3 <- 1 + u[d$g] + v[d$g] * d$x + w[d$g] * d$z + stats::rnorm(320, sd = 0.5)
  d
}

fit_groups <- function(formula, d = data_of_groups(), ..., distrib = gaussian1_distrib()) {
  laplace(model = laplace_model(response = y, distrib = distrib, formula = list(formula)), data = d, ...)
}

test_that("a standard deviation for each group of levels is that of two separate terms", {
  skip_without_library()
  twin <- fit_groups(mu ~ 1 + x + random(0 + no | g) + random(0 + yes | g))
  sds <- summary(twin)@hyperparameters$estimate
  f <- fit_groups(mu ~ 1 + x + random(1 | g, subformulas = list(sigma ~ 0 + treated)))
  expect_equal(as.numeric(logLik(f)), as.numeric(logLik(twin)), tolerance = 1e-8)
  expect_equal(unname(coef(f)[c("mu:random(1 | g):sigma:treatedno", "mu:random(1 | g):sigma:treatedyes")]), log(sds), tolerance = 1e-3)

  # the same model with a constant and a difference
  g <- fit_groups(mu ~ 1 + x + random(1 | g, subformulas = list(sigma ~ 1 + treated)))
  expect_equal(as.numeric(logLik(g)), as.numeric(logLik(twin)), tolerance = 1e-8)
  t <- hyperparameter_values(object = g, newdata = data.frame(treated = c("no", "yes")))
  expect_identical(names(t), c("name", "treated", "estimate", "se", "lower", "upper", "state"))
  expect_equal(t$estimate, sds, tolerance = 1e-4)
  b <- confint(twin)
  b <- b[grepl(":sigma$", b$parameter), ]
  expect_equal(as.matrix(t[c("lower", "upper")]), as.matrix(b[c("lower", "upper")]), tolerance = 1e-3, ignore_attr = TRUE)
  by_level <- hyperparameter_values(object = g)
  expect_identical(by_level$level, levels(data_of_groups()$g))
  expect_equal(by_level$estimate, rep(sds, each = 20), tolerance = 1e-4)
  shown <- utils::capture.output(print(by_level))
  expect_identical(shown[1:3], c("Hyperparameters of the random effects, 95% Wald intervals", "", "mu:random(1 | g):sigma"))
  expect_match(shown[4L], "^  level +estimate +se +lower +upper$")
  expect_length(shown, 15L)
  expect_identical(shown[15L], "  (30 more levels)")

  # the sum of the two coefficients is the logarithm of the second standard deviation
  sum <- list(c("mu:random(1 | g):sigma:(Intercept)" = 1, "mu:random(1 | g):sigma:treatedyes" = 1))
  s <- linear_combination(object = g, combinations = sum)@table
  expect_equal(exp(c(s$estimate, s$lower, s$upper)), c(t$estimate[2L], t$lower[2L], t$upper[2L]), tolerance = 1e-6)
  # with a random effect, and with a coefficient of the mean
  every <- vcov(g, all = TRUE)
  expect_equal(every, t(every))
  names <- c("mu:random(1 | g):sigma:treatedyes", "mu:random(1 | g):(Intercept)[1]")
  both <- linear_combination(object = g, combinations = list(stats::setNames(c(1, 1), names)))@table
  expect_equal(both$se, sqrt(sum(every[names, names])), tolerance = 1e-8)
  expect_equal(vcov(g), every[names(coef(g)), names(coef(g))], tolerance = 1e-8)
  rows <- summary(g)@coefficients
  expect_equal(sqrt(diag(vcov(g)))[["mu:random(1 | g):sigma:treatedyes"]], rows$se[rows$name == "mu:random(1 | g):sigma:treatedyes"], tolerance = 1e-8)
  expect_false(any(grepl("sigma:", rownames(vcov(g, covariance = conditional_covariance())))))

  # the test of the equation, against one standard deviation
  one <- fit_groups(mu ~ 1 + x + random(1 | g))
  a <- anova(one, g)
  expect_equal(a$statistic[2L], 2 * (as.numeric(logLik(g)) - as.numeric(logLik(one))), tolerance = 1e-8)
  expect_identical(a$reference[2L], "chi-squared(1)")
  expect_warning(terms <- anova(g), "whose standard deviation has an equation", class = "laplace_warning_no_test")
  name <- "mu:random(1 | g):sigma:treated"
  rows <- summary(g)@coefficients
  expect_equal(terms[name, "p"], rows$p[rows$name == paste0(name, "yes")], tolerance = 1e-6)
  # without an equation, one row with the numbers of summary()
  same <- hyperparameter_values(object = one, level = 0.9)
  expect_identical(names(same), names(by_level))
  expect_identical(same$level, NA_character_)
  shown <- summary(one, level = 0.9)@hyperparameters
  expect_equal(unlist(same[c("estimate", "se", "lower", "upper")]), unlist(shown[c("estimate", "se", "lower", "upper")]))
  shown <- utils::capture.output(print(same))
  expect_match(shown[3L], "^ +estimate +se +lower +upper$")
  expect_match(shown[4L], "^  mu:random\\(1 \\| g\\):sigma  +[0-9.]+")
  expect_error(
    hyperparameter_values(object = one, newdata = data.frame(treated = "no")), "no hyperparameter of the fit has an equation",
    class = "laplace_error_not_applicable"
  )
  expect_error(hyperparameter_values(object = fit_groups(mu ~ 1 + x)), "the model has no `random()` term", fixed = TRUE)
  # one number with an equation and one without
  both <- fit_groups(mu ~ 1 + random(1 | g, subformulas = list(sigma ~ 1 + treated)) + random(0 + x | g))
  values <- hyperparameter_values(object = both, newdata = data.frame(treated = c("no", "yes")))
  expect_identical(values$name, c(rep("mu:random(1 | g):sigma", 2L), "mu:random(0 + x | g):sigma"))
  expect_identical(values$treated, c("no", "yes", NA))
})

test_that("the coefficients of the equation of a hyperparameter take starting values and values to simulate with", {
  skip_without_library()
  d <- data_of_groups()
  formula <- mu ~ 1 + x + random(1 + x | g, subformulas = list(sd ~ 1 + treated))
  f <- fit_groups(formula, d)
  g <- fit_groups(formula, d, start = c("mu:random(1 + x | g):sd[x]:treatedyes" = 0.5, "mu:random(1 + x | g):sd[(Intercept)]:(Intercept)" = 0))
  expect_equal(as.numeric(logLik(g)), as.numeric(logLik(f)), tolerance = 1e-6)
  m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(formula))
  values <- c(
    "mu:(Intercept)" = 0, "mu:x" = 0, "sigma:(Intercept)" = -10,
    "mu:random(1 + x | g):sd[(Intercept)]:(Intercept)" = 0, "mu:random(1 + x | g):sd[(Intercept)]:treatedyes" = 3,
    "mu:random(1 + x | g):sd[x]:(Intercept)" = -10, "mu:random(1 + x | g):sd[x]:treatedyes" = 0,
    "mu:random(1 + x | g):cor[(Intercept), x]" = 0
  )
  y <- as.matrix(simulate(object = m, nsim = 200, seed = 1, data = d, coefficients = values))
  # one row of each group has its effect alone
  first <- !duplicated(d$g)
  sds <- tapply(y[first, ], rep(d$treated[first], 200), stats::sd)
  expect_equal(as.numeric(sds), c(1, exp(3)), tolerance = 0.03)
  expect_error(simulate(object = m, seed = 1, data = d, coefficients = values[1:3]), "sd\\[x\\]:treatedyes")
  shown <- check_model(model = m, data = d)
  expect_true("mu:random(1 + x | g):sd[x]:treatedyes" %in% shown@coefficients$name)
  expect_identical(shown@counts$count[shown@counts$what == "  of equations of hyperparameters"], 4L)
  expect_identical(shown@counts$count[shown@counts$what == "  random effects"], 80L)
})

test_that("effects that vanish in one group of levels leave the standard deviation of the other", {
  skip_without_library()
  d <- data_of_groups()
  own <- stats::ave(d$y - 0.5 * d$x, d$g)
  d$y <- d$y - ifelse(d$treated == "no", own - 1, 0)
  f <- fit_groups(mu ~ 1 + x + random(1 | g, subformulas = list(sigma ~ 1 + treated)), d)
  rows <- summary(f)@coefficients
  rows <- rows[startsWith(rows$name, "mu:random(1 | g):sigma:"), ]
  expect_identical(rows$state, c("to_minus_infinity", "to_plus_infinity"))
  t <- hyperparameter_values(object = f, newdata = data.frame(treated = c("no", "yes")))
  expect_identical(t$state, c("boundary", "estimated"))
  expect_true(is.na(t$se[1L]) && t$se[2L] > 0)
  expect_match(convergence(f)@reason, "`mu:random(1 | g):sigma` for the levels `1`, `2`, `3` and", fixed = TRUE)
  expect_identical(convergence(f)@estimates$state, c("to -infinity", "to infinity"))
})

test_that("an equation of one correlation among three effects", {
  skip_without_library()
  d <- data_of_groups()
  fit <- function(...) laplace(model = laplace_model(response = y3, distrib = gaussian1_distrib(), formula = list(...)), data = d)
  one <- fit(mu ~ 1 + random(1 + x + z | g))
  # an equation with a constant alone is the model without it
  f <- fit(mu ~ 1 + random(1 + x + z | g, subformulas = list(cor[x, z] ~ 1)))
  expect_equal(as.numeric(logLik(f)), as.numeric(logLik(one)), tolerance = 1e-8)
  cors <- hyperparameter_values(object = f)
  cors <- cors[!duplicated(cors$name) & grepl(":cor[", cors$name, fixed = TRUE), ]
  known <- summary(one)@hyperparameters
  known <- known[grepl(":cor[", known$name, fixed = TRUE), ]
  expect_identical(cors$name, known$name)
  expect_equal(cors$estimate, known$estimate, tolerance = 1e-4)
  expect_equal(cors$se, known$se, tolerance = 1e-3)
  # the correlations with the first effect are shown as such
  shown <- summary(f)@hyperparameters
  first <- shown$name[grepl(":cor[", shown$name, fixed = TRUE)]
  expect_identical(first, known$name[1:2])
  expect_equal(shown$estimate[match(first, shown$name)], known$estimate[1:2], tolerance = 1e-4)
  expect_true(any(grepl("cor[x, z | (Intercept)], rhobit link", format_fit(f), fixed = TRUE)))
})

test_that("equations in a copula of random effects", {
  skip_without_library()
  d <- data_of_groups()
  fit <- function(equations) {
    laplace(
      model = laplace_model(
        response = y3, distrib = gaussian1_distrib(),
        formula = list(mu ~ 1 + random(1 | g, block = "u") + random(0 + x | g, block = "u")),
        blocks = list(joint_random(block = "u", distrib = gaussian_copula(subformulas = equations)))
      ), data = d
    )
  }
  one <- fit(NULL)
  f <- fit(list(cor ~ 1 + treated))
  a <- anova(one, f)
  expect_gt(a$statistic[2L], 0)
  t <- hyperparameter_values(object = f, newdata = data.frame(treated = c("no", "yes")))
  b <- coef(f)
  name <- "u:cor[mu:(Intercept), mu:x]"
  t <- t[t$name == name, ]
  expect_identical(t$name, rep(name, 2L))
  expect_equal(t$estimate, unname(tanh(cumsum(b[paste0(name, c(":(Intercept)", ":treatedyes"))]))), tolerance = 1e-8)
})

test_that("equations of every number of a Student t copula of effects are the fits of the two kinds apart", {
  skip_without_library()
  set.seed(12)
  a <- stats::rnorm(200)
  scores <- cbind(a, 0.5 * a + sqrt(0.75) * stats::rnorm(200)) * sqrt(4 / stats::rchisq(200, 4))
  u <- stats::qnorm(stats::pt(scores, 4))
  d <- data.frame(g = gl(200, 20), x = stats::rnorm(4000), kind = gl(2, 2000, labels = c("a", "b")))
  d$y <- u[d$g, 1L] + 0.6 * u[d$g, 2L] * d$x + stats::rnorm(4000, sd = 0.4)
  fit <- function(equations, scale, data) {
    laplace(
      model = laplace_model(
        response = y, distrib = gaussian1_distrib(), formula = equations,
        blocks = joint_random(block = "u", distrib = student_t_copula(subformulas = scale))
      ), data = data
    )
  }
  one <- list(mu ~ 1 + random(1 | g, block = "u") + random(0 + x | g, block = "u"), sigma ~ 1)
  both <- list(
    mu ~ 1 + kind + random(1 | g, block = "u", subformulas = list(sigma ~ 1 + kind)) +
      random(0 + x | g, block = "u", subformulas = list(sigma ~ 1 + kind)),
    sigma ~ 1 + kind
  )
  apart <- vapply(split(d, d$kind), function(k) as.numeric(logLik(fit(one, NULL, droplevels(k)))), 0)
  f <- fit(both, list(cor ~ 1 + kind, nu ~ 1 + kind), d)
  expect_equal(as.numeric(logLik(f)), sum(apart), tolerance = 1e-6)
  expect_true(all(c("u:nu:(Intercept)", "u:nu:kindb") %in% names(coef(f))))
})
