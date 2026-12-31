# Intervals of predictions, means over the groups, tests between models, probabilities of components and hidden states.
make <- function(formula, response = "y", distrib = gaussian1_distrib()) {
  eval(bquote(laplace_model(response = .(as.name(response)), distrib = distrib, formula = formula)))
}

grouped <- function() {
  set.seed(1)
  d <- data.frame(g = gl(40, 8), x = rnorm(320), z = runif(320))
  d$y <- 1 + d$x + rnorm(40)[d$g] + rnorm(320)
  d$n <- rpois(320, exp(0.3 + 0.4 * d$x + rnorm(40, sd = 0.6)[d$g] + rnorm(40, sd = 0.3)[d$g] * d$x))
  d
}

test_that("the inverse of each link", {
  links <- list(
    identity_link(), log_link(), logit_link(), probit_link(), cauchit_link(), cloglog_link(), loglog_link(), inverse_link(),
    inverse_sq_link(), sqrt_link(), rhobit_link(), power_link(power = 0.3), softplus_link(sharpness = 2),
    bounded_link(lower = -1, upper = 2), bounded_link(lower = -1), bounded_link(upper = 2)
  )
  x <- c(0.05, 0.4, 0.93)
  for (link in links) expect_equal(link_inverse(link, link_value(link, x)), x, tolerance = 1e-12, label = link@name)
})

test_that("intervals of predict()", {
  skip_without_library()
  d <- grouped()
  new <- data.frame(x = c(-1, 0, 2))
  # without effects: the usual ones of a linear model by maximum likelihood
  f <- laplace(model = make(list(mu ~ 1 + x)), data = d)
  p <- predict(f, newdata = new, interval = confidence_interval(level = 0.9))
  expect_identical(names(p), c(outer(c("", ".se", ".lower", ".upper"), c("mu", "sigma"), function(end, nm) paste0(nm, end))))
  r <- stats::lm(y ~ x, data = d)
  known <- stats::predict(r, newdata = new, se.fit = TRUE)
  expect_equal(p$mu, unname(known$fit), tolerance = 1e-6)
  expect_equal(p$mu.se, unname(known$se.fit) * sqrt(318 / 320), tolerance = 1e-5)
  expect_equal(p$mu.upper, p$mu + stats::qnorm(0.95) * p$mu.se, tolerance = 1e-12)
  # sigma has the interval of its equation, taken back by the inverse of the link
  ends <- confint(f, parm = "sigma:(Intercept)", level = 0.9)
  expect_equal(c(p$sigma.lower[1L], p$sigma.upper[1L]), exp(c(ends$lower, ends$upper)), tolerance = 1e-6)
  expect_identical(predict(f, newdata = new)$mu, p$mu)
  # with effects of groups, those of lme4 for the same random numbers
  h <- laplace(model = make(list(mu ~ 1 + x + random(1 + x | g)), "n", poisson_distrib()), data = d)
  zero <- predict(h, newdata = new, effects = zero_effects(), interval = confidence_interval())
  X <- cbind(1, new$x)
  eta <- drop(X %*% coef(h))
  se <- sqrt(rowSums((X %*% vcov(h)) * X))
  expect_equal(zero$mu.lower, exp(eta - stats::qnorm(0.975) * se), tolerance = 1e-6)
  # the mean over the groups of a lognormal mean
  s <- summary(h)@hyperparameters$estimate
  mean <- predict(h, newdata = new, effects = averaged_effects(), interval = confidence_interval())
  expect_equal(mean$mu, exp(eta + (s[1]^2 + 2 * s[3] * s[1] * s[2] * new$x + (s[2] * new$x)^2) / 2), tolerance = 1e-6)
  expect_true(all(mean$mu.lower < mean$mu & mean$mu < mean$mu.upper))
  expect_error(predict(h, newdata = new), "`g`", fixed = TRUE)
  expect_error(predict(h, newdata = new, interval = 0.95), "confidence_interval()", fixed = TRUE)
  expect_error(predict(h, what = category_values()), class = "laplace_error_not_applicable")
  p <- plot(h, what = prediction_plot(over = "x", at = list(g = c("1", "2"))))
  expect_true(all(p$data$lower < p$data$value & p$data$value < p$data$upper))
})

test_that("correlations of the responses", {
  skip_without_library()
  d <- grouped()
  d$a <- d$x + rnorm(320)
  d$b <- d$a + rnorm(320)
  f <- laplace(
    model = laplace_model(response = c(y, a, b), distrib = mvgaussian1_distrib(correlation = unstructured_matrix()), formula = list(mu ~ 1)),
    data = d
  )
  p <- predict(f, what = correlation_values(), interval = confidence_interval())
  expect_identical(names(p)[c(1L, 5L, 9L)], c("cor[y, a]", "cor[y, b]", "cor[a, b]"))
  # the parameters of the distrib with these names are the same correlations
  expect_identical(predict(f, what = parameter_values(names = "cor"), interval = confidence_interval()), p)
  expect_identical(predict(f)[["cor[a, b]"]], p[["cor[a, b]"]])
  R <- stats::cor(d[c("y", "a", "b")])
  expect_equal(unlist(p[1L, c(1L, 5L, 9L)], use.names = FALSE), R[upper.tri(R)], tolerance = 1e-5)
  expect_equal(p[[2L]][1L], (1 - R[1L, 2L]^2) / sqrt(320), tolerance = 1e-3)
})

test_that("anova() between fitted models", {
  skip_without_library()
  d <- grouped()
  small <- laplace(model = make(list(mu ~ 1 + random(1 | g))), data = d)
  large <- laplace(model = make(list(mu ~ 1 + x + random(1 | g))), data = d)
  t <- anova(large, small)
  expect_match(utils::capture.output(print(t))[1L], "^Likelihood ratio tests")
  expect_match(utils::capture.output(print(t))[4L], "^  small +-[0-9.]+ +[0-9]+$")
  expect_identical(rownames(t), c("small", "large"))
  expect_equal(t$statistic[2L], 2 * as.numeric(logLik(large) - logLik(small)), tolerance = 1e-10)
  expect_equal(t$p[2L], stats::pchisq(t$statistic[2L], 1, lower.tail = FALSE), tolerance = 1e-8)
  expect_identical(t$reference, c("", "chi-squared(1)"))
  # a variance at the end of its domain
  none <- laplace(model = make(list(mu ~ 1 + x)), data = d, outer_criterion = reml())
  one <- laplace(model = make(list(mu ~ 1 + x + random(1 | g))), data = d, outer_criterion = reml())
  t <- anova(none, one)
  expect_equal(t$p[2L], stats::pchisq(t$statistic[2L], 1, lower.tail = FALSE) / 2, tolerance = 1e-8)
  expect_identical(anova(unserialize(serialize(small, NULL)), large)$p, anova(small, large)$p)
  expect_error(anova(small, 3), "`3` is not a model", fixed = TRUE)
  expect_error(anova(large, one), "Fit both with `ml()`", fixed = TRUE)
  expect_error(anova(small, laplace(model = small@data$model, data = d[1:200, ])), "their responses are not the same", fixed = TRUE)
})

test_that("probabilities of components and hidden states", {
  skip_without_library()
  set.seed(2)
  s <- integer(300)
  s[1L] <- 1L
  for (i in 2:300) s[i] <- if (stats::runif(1) < 0.1) 3L - s[i - 1L] else s[i - 1L]
  e <- data.frame(t = 1:300, y = stats::rpois(300, c(2, 6)[s]), id = gl(30, 10))
  a <- laplace(model = make(list(mu ~ 1), distrib = mixture_distrib(distrib = poisson_distrib(), components = 2)), data = e, seed = 1)
  # the library has no table of intervals with constant weights
  se <- sqrt(diag(vcov(a)))
  ends <- confint(a)
  expect_identical(ends$parameter, names(coef(a)))
  expect_identical(utils::capture.output(print(ends))[1:2], c("95% confidence intervals, Wald", ""))
  expect_match(utils::capture.output(print(ends))[3L], "^ +estimate +lower +upper$")
  expect_equal(ends$lower, unname(coef(a) - stats::qnorm(0.975) * se[names(coef(a))]))
  expect_equal(ends$upper, unname(coef(a) + stats::qnorm(0.975) * se[names(coef(a))]))
  expect_equal(confint(a, parm = "mu[1]:(Intercept)", test = lr_test())$state, "found")
  # summary() has the weight of each component, with the interval that predict() gives to the first
  lines <- summary(a, level = 0.9)@lines
  at <- match(ruled("weights of the components"), lines)
  shown <- utils::read.table(text = lines[at + 2:3], row.names = 1L)
  p <- predict(a, what = parameter_values(names = "weight"), interval = confidence_interval(level = 0.9))[1L, ]
  expect_identical(rownames(shown), c("weight[1]", "weight[2]"))
  expect_equal(unname(unlist(shown[1L, ])), unname(unlist(p)), tolerance = 1e-3)
  expect_equal(unname(unlist(shown[2L, ])), unname(c(1 - p[[1L]], p[[2L]], 1 - p[[4L]], 1 - p[[3L]])), tolerance = 1e-3)
  b <- coef(a)
  w <- stats::plogis(b[["weight[1]:(Intercept)"]])
  each <- cbind(w * stats::dpois(e$y, exp(b[["mu[1]:(Intercept)"]])), (1 - w) * stats::dpois(e$y, exp(b[["mu[2]:(Intercept)"]])))
  p <- component_probabilities(object = a)
  expect_identical(names(p), c("component[1]", "component[2]"))
  expect_equal(as.matrix(p), each / rowSums(each), ignore_attr = TRUE, tolerance = 1e-10)
  k <- laplace(model = make(list(mu ~ 1), distrib = mixture_distrib(distrib = poisson_distrib(), components = 2, by = id)), data = e, seed = 1)
  expect_identical(names(component_probabilities(object = k)), c("grouping", "level", "component[1]", "component[2]"))
  expect_error(state_probabilities(object = a), "`component_probabilities()`", fixed = TRUE)

  h <- laplace(model = make(list(mu ~ 1), distrib = hidden_markov_distrib(distrib = poisson_distrib(), states = 2, time = t)), data = e, seed = 1)
  b <- coef(h)
  # the filter written out
  leave <- stats::plogis(b[c("transition[1, 2]:(Intercept)", "transition[2, 1]:(Intercept)")])
  move <- rbind(c(1 - leave[1L], leave[1L]), c(leave[2L], 1 - leave[2L]))
  before <- after <- matrix(0, 300, 2)
  for (i in 1:300) {
    before[i, ] <- if (i == 1L) c(0.5, 0.5) else drop(after[i - 1L, ] %*% move)
    after[i, ] <- before[i, ] * stats::dpois(e$y[i], exp(b[1:2]))
    after[i, ] <- after[i, ] / sum(after[i, ])
  }
  expect_equal(as.matrix(state_probabilities(object = h, given = earlier_rows())), before, ignore_attr = TRUE, tolerance = 1e-10)
  expect_equal(as.matrix(state_probabilities(object = h, given = series_so_far())), after, ignore_attr = TRUE, tolerance = 1e-10)
  whole <- state_probabilities(object = h)
  expect_equal(unlist(whole[300L, ], use.names = FALSE), after[300L, ], tolerance = 1e-10)
  expect_gt(mean(max.col(as.matrix(whole)) == s), 0.9)
  expect_error(state_probabilities(object = h, given = "all"), "whole_series()", fixed = TRUE)
})

test_that("a model without variables has a prediction for each new row", {
  skip_without_library()
  d <- grouped()
  f <- laplace(model = make(list(mu ~ 1)), data = d)
  expect_equal(predict(f, newdata = d[1:3, ])$mu, rep(mean(d$y), 3), tolerance = 1e-6)
})

test_that("bic() with another number of observations", {
  skip_without_library()
  d <- grouped()
  d$X <- matrix(rnorm(320 * 8), 320, dimnames = list(NULL, paste0("v", 1:8)))
  m <- make(list(mu ~ 1 + lasso(X)))
  few <- laplace(model = m, data = d, sparse_criterion = bic(observations = exp(2)))
  expect_equal(coef(few), coef(laplace(model = m, data = d, sparse_criterion = aic())), tolerance = 1e-10)
})

test_that("a transformed response has the predictions of its law", {
  skip_without_library()
  d <- grouped()
  d$w <- exp(d$y / 3)
  f <- laplace(model = laplace_model(response = box_cox_response(y = w), distrib = gaussian1_distrib(), formula = list(mu ~ 1 + x)), data = d)
  expect_identical(names(fitted(f)), c("mu", "sigma"))
  p <- predict(f, newdata = d[1:3, ], interval = confidence_interval())
  expect_true(all(p$mu.lower < p$mu & p$mu < p$mu.upper))
})

test_that("the intervals made here, where the library refuses its table, are those of the library", {
  skip_without_library()
  d <- grouped()
  fits <- list(
    laplace(model = make(list(mu ~ 1 + x + random(1 + x | g), sigma ~ 1 + z)), data = d),
    laplace(model = make(list(mu ~ 1 + s(x) + random(1 | g))), data = d)
  )
  tables <- lapply(fits, confint)
  ask <- ask_fit
  refused <- function(f, what, ...) {
    if (what == "wald_intervals") stop_laplace("not_applicable", "the map `alr` takes all the shares together.")
    ask(f, what, ...)
  }
  local_mocked_bindings(ask_fit = refused)
  for (i in 1:2) expect_equal(confint(fits[[i]]), tables[[i]], tolerance = 1e-10)
})
