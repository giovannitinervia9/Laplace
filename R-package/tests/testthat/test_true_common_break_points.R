# Break-points at places common to all the rows, and the moves between hidden states.
one <- function(response, formula, distrib = gaussian1_distrib()) {
  eval(bquote(laplace_model(response = .(as.name(response)), distrib = distrib, formula = formula)))
}

broken <- function() {
  set.seed(1)
  d <- data.frame(t = runif(300), g = gl(30, 10), h = gl(2, 1, 300))
  d$y <- 1 + d$t + 4 * pmax(d$t - 0.6, 0) + rnorm(300, sd = 0.2)
  d$j <- 1 + (d$t > 0.4) + rnorm(300, sd = 0.3)
  d$r <- d$y + rnorm(30, sd = 0.4)[d$g]
  d
}

test_that("a slope that changes at one place", {
  skip_without_library()
  d <- broken()
  f <- laplace(model = one("y", list(mu ~ 1 + seg(t, npsi = 1))), data = d)
  b <- coef(f)
  place <- "mu:seg(t):psi[1]:(Intercept)"
  # maximum likelihood: the regression with the column of the change at that place, and at no other place a better one
  at <- function(k) as.numeric(logLik(stats::lm(y ~ t + pmax(t - k, 0), data = d)))
  best <- stats::optimize(at, c(0.597, 0.5995), maximum = TRUE, tol = 1e-9)
  expect_equal(b[[place]], best$maximum, tolerance = 1e-5)
  expect_equal(as.numeric(logLik(f)), best$objective, tolerance = 1e-8)
  expect_gte(as.numeric(logLik(f)) + 1e-8, max(vapply(seq(0.03, 0.98, 0.005), at, 0)))
  expect_equal(attr(logLik(f), "df"), 5)
  # the error of the place, from the regression on the derivative of the predictor in it
  gamma <- b[["mu:seg(t):gamma[1]:(Intercept)"]]
  l <- stats::lm(y ~ t + pmax(t - b[[place]], 0) + I(-gamma * (t > b[[place]])), data = d)
  se <- sqrt(vcov(f)[place, place])
  expect_equal(se, sqrt(stats::vcov(l)[4L, 4L] * 296 / 300), tolerance = 1e-5)
  ends <- confint(f)
  expect_equal(ends$upper[ends$parameter == place], b[[place]] + stats::qnorm(0.975) * se, tolerance = 1e-8)
  expect_true(all(ends$state == "found"))
  ratio <- confint(f, parm = "mu:t", test = lr_test())
  expect_equal(profile(f, parameter = "mu:t", points = 5)@interval$lower, ratio$lower, tolerance = 1e-5)
  expect_error(laplace(model = one("y", list(mu ~ 1 + seg(t, npsi = 6))), data = d), "it has 6 break-points and at most 5 are possible", fixed = TRUE)
  expect_error(
    laplace(model = one("y", list(mu ~ 1 + seg(t, npsi = 1, subformulas = list(psi ~ 1 + h)))), data = d),
    "the equation of `psi[1]` has no effect of a grouping", fixed = TRUE
  )
})

test_that("a common place beside effects of groups, by ml() and by reml()", {
  skip_without_library()
  d <- broken()
  m <- one("r", list(mu ~ 1 + seg(t, npsi = 1) + random(1 | g)))
  for (criterion in list(ml(), reml())) {
    f <- laplace(model = m, data = d, outer_criterion = criterion)
    d$bent <- pmax(d$t - coef(f)[["mu:seg(t):psi[1]:(Intercept)"]], 0)
    known <- laplace(model = one("r", list(mu ~ 1 + t + bent + random(1 | g))), data = d, outer_criterion = criterion)
    expect_equal(coef(f)[["mu:t"]], coef(known)[["mu:t"]], tolerance = 1e-4)
    # reml() integrates the place too
    if (criterion@name == "ml") expect_equal(as.numeric(logLik(f)), as.numeric(logLik(known)), tolerance = 1e-6)
    expect_true(is.finite(vcov(f)["mu:seg(t):psi[1]:(Intercept)", "mu:seg(t):psi[1]:(Intercept)"]))
  }
  p <- predict(f, newdata = data.frame(t = c(0.2, 0.9)), effects = zero_effects(), interval = confidence_interval())
  expect_true(all(p$mu.lower < p$mu & p$mu < p$mu.upper))
})

test_that("a jump at one place", {
  skip_without_library()
  d <- broken()
  f <- laplace(model = one("j", list(mu ~ 1 + jump(t, npsi = 1))), data = d)
  at <- vapply(sort(d$t)[3:297] + 1e-9, function(k) as.numeric(logLik(stats::lm(j ~ I(t > k), data = d))), 0)
  expect_equal(as.numeric(logLik(f)), max(at), tolerance = 1e-8)
  # the default is the likelihood ratio, since a jump has no standard error
  expect_warning(i <- confint(f), NA)
  expect_true(i$lower[2L] <= coef(f)[["mu:jump(t):psi[1]:(Intercept)"]] && coef(f)[["mu:jump(t):psi[1]:(Intercept)"]] <= i$upper[2L])
  expect_identical(i$state[2L], "found")
  # summary() has the same interval, at any level, and one row for each number of the break-point
  s <- summary(f, level = 0.9)
  expect_equal(unlist(s@coefficients[2L, c("lower", "upper")], use.names = FALSE), range(confint(f, level = 0.9)[c("lower", "upper")][confint(f, level = 0.9)$parameter == names(coef(f))[2L], ]))
  shown <- capture.output(print(s))
  expect_match(shown, "^    psi\\[1\\], position +[-0-9.]+ +[-0-9.]+ +[-0-9.]+", all = FALSE)
  expect_match(shown, "^    delta\\[1\\], change of level +[-0-9.]+", all = FALSE)
  expect_identical(sum(grepl("(Intercept)", shown, fixed = TRUE)), 2L)
  # the place of the jump has no covariance; the other entries are those of the regression with the jump held there
  v <- vcov(f)
  expect_identical(rownames(v), names(coef(f)))
  expect_true(all(is.na(v[2L, ])) && all(is.na(v[, 2L])))
  g <- stats::lm(j ~ I(t > coef(f)[[2L]]), data = d)
  expect_equal(unname(v[c(1L, 3L), c(1L, 3L)]), unname(vcov(g)) * g$df.residual / nrow(d), tolerance = 1e-6)
})

test_that("anova() against a model without effects or without the break-point", {
  skip_without_library()
  d <- broken()
  none <- laplace(model = one("r", list(mu ~ 1 + t)), data = d)
  effects <- laplace(model = one("r", list(mu ~ 1 + t + random(1 | g))), data = d)
  t <- anova(none, effects)
  expect_equal(t$statistic[2L], 2 * as.numeric(logLik(effects) - logLik(stats::lm(r ~ t, data = d))), tolerance = 1e-7)
  expect_equal(t$p[2L], stats::pchisq(t$statistic[2L], 1, lower.tail = FALSE) / 2, tolerance = 1e-8)
  bent <- laplace(model = one("r", list(mu ~ 1 + seg(t, npsi = 1))), data = d)
  expect_warning(t <- anova(none, bent), "a break-point that only the larger model has", class = "laplace_warning_no_test")
  expect_true(is.na(t$p[2L]) && t$statistic[2L] > 0)
})

test_that("probabilities of moving between hidden states", {
  skip_without_library()
  set.seed(2)
  s <- integer(300)
  s[1L] <- 1L
  for (i in 2:300) s[i] <- if (stats::runif(1) < 0.1) 3L - s[i - 1L] else s[i - 1L]
  e <- data.frame(t = 1:300, y = stats::rpois(300, c(2, 6)[s]))
  h <- laplace(model = one("y", list(mu ~ 1), hidden_markov_distrib(distrib = poisson_distrib(), states = 2, time = t)), data = e, seed = 1)
  leave <- stats::plogis(coef(h)[c("transition[1, 2]:(Intercept)", "transition[2, 1]:(Intercept)")])
  p <- transition_probabilities(object = h)
  expect_equal(unname(p), rbind(c(1 - leave[[1L]], leave[[1L]]), c(leave[[2L]], 1 - leave[[2L]])), tolerance = 1e-10, ignore_attr = TRUE)
  expect_identical(transition_probabilities(object = h, newdata = e[1:3, ])[, , 3L], p)
  expect_match(paste(utils::capture.output(print(summary(h))), collapse = "\n"), "transition probabilities", fixed = TRUE)
  # they are not parameters of a row
  expect_named(fitted(h), c("mu[1]", "mu[2]"))
  expect_equal(unlist(fitted(h, what = parameter_values(link_scale = TRUE))[1L, ]), coef(h)[1:2], ignore_attr = TRUE)
  expect_error(fitted(h, what = parameter_values(names = "transition[1, 2]")), "Use `transition_probabilities()`", fixed = TRUE)
  plain <- laplace(model = one("y", list(mu ~ 1), poisson_distrib()), data = e)
  expect_error(transition_probabilities(object = plain), "the model has no hidden states", class = "laplace_error_not_applicable")
})

test_that("`psi` gives the positions from which the search starts", {
  skip_without_library()
  d <- data.frame(x = seq(0, 1, length.out = 60))
  d$y <- 2 * (d$x > 0.3) + rep(c(-0.1, 0.1), 30)
  fit <- function(psi, start = NULL) {
    m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + jump(x, npsi = 1, psi = psi)))
    laplace(model = m, data = d, start = start)
  }
  expect_equal(logLik(fit(0.6)), logLik(fit(NULL)))
  expect_error(fit(5), "starts of the positions", fixed = TRUE)
  expect_error(fit(0.6, start = c("mu:jump(x):psi[1]:(Intercept)" = 0.4)), "given twice", fixed = TRUE)
})

test_that("the positions of two jumps in two terms have no interval, and the other estimates keep theirs", {
  skip_without_library()
  set.seed(5)
  d <- data.frame(age = stats::runif(240, 20, 70), t = stats::runif(240, 0, 10))
  d$y <- 2 + 0.1 * d$age - 0.25 * pmax(d$age - 45, 0) + 1.5 * (d$t > 6) + stats::rnorm(240, 0, 0.6)
  f <- laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + jump(t) + jseg(age))), data = d)
  expect_warning(ci <- confint(f), "is not available in this version when a jump comes after another term with break-points", class = "laplace_warning_interval")
  at <- grepl(":psi[1]:", ci$parameter, fixed = TRUE)
  expect_equal(sum(at), 2L)
  expect_true(all(is.na(ci$lower[at])))
  expect_true(all(is.finite(ci$lower[!at])))
  expect_error(confint(f, test = lr_test()), "when a jump comes after another term with break-points", class = "laplace_error_not_available")
  # one jump: the order of the terms decides
  one <- function(form) laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(form)), data = d)
  expect_warning(confint(one(mu ~ 1 + seg(age) + jump(t))), "write it before the others", class = "laplace_warning_interval")
  expect_warning(ci <- confint(one(mu ~ 1 + jump(t) + seg(age))), NA)
  expect_true(all(is.finite(ci$lower)))
})
