# The numbers that the plots of the terms, of the predictions, of the series and of the penalties draw.
skip_if(is.null(getOption("laplace.library")), "the compiled library is not given")

grDevices::pdf(NULL)
set.seed(5)
n <- 240L
d <- data.frame(age = runif(n, 20, 70), t = runif(n, 0, 10), group = factor(rep(c("control", "drug"), each = n / 2)))
d$age[d$group == "drug"] <- runif(n / 2, 40, 70)
d$y <- 1 + 0.05 * d$age + (d$group == "drug") * sin(d$age / 8) + rnorm(n, 0, 0.5)
d$bent <- 0.1 * d$age - 0.25 * pmax(d$age - 45, 0) + rnorm(n, 0, 0.5)
d$step <- 1.5 * (d$t > 6) + rnorm(n, 0, 0.5)
fit <- function(y, ...) eval(substitute(laplace(laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(...)), d)))
groups <- fit(y, mu ~ 1 + group + s(age, by = group), sigma ~ 1 + s(age))
layer <- function(p, k) ggplot2::layer_data(p, k)
kinds <- function(p) vapply(p$layers, function(l) class(l$geom)[1L], "")

test_that("curve_plot() marks the break-points and leaves a gap at a jump", {
  f <- fit(bent, mu ~ 1 + seg(age))
  p <- plot(f, what = curve_plot())
  name <- "mu:seg(age):psi[1]:(Intercept)"
  ends <- as.data.frame(confint(f, parm = name))
  bar <- layer(p, match("GeomSegment", kinds(p)))
  expect_equal(c(bar$x, bar$xend), c(ends$lower, ends$upper))
  expect_equal(layer(p, match("GeomPoint", kinds(p)))$x, unname(coef(f)[name]))
  # the corner is at the position
  line <- layer(p, match("GeomLine", kinds(p)))
  expect_equal(line$x[which.max(line$y)], unname(coef(f)[name]), tolerance = 1e-6)
  expect_length(unique(line$group), 1L)

  f <- fit(step, mu ~ 1 + jump(t))
  p <- plot(f, what = curve_plot())
  line <- layer(p, match("GeomLine", kinds(p)))
  at <- coef(f)[["mu:jump(t):psi[1]:(Intercept)"]]
  expect_length(unique(line$group), 2L)
  # the curve is centered over the rows
  delta <- coef(f)[["mu:jump(t):delta[1]:(Intercept)"]]
  expect_equal(mean(line$y[line$x < at]), -delta * mean(d$t > at))
  expect_equal(mean(line$y[line$x > at]), delta * mean(d$t <= at))
})

test_that("curve_plot(partial_residuals = TRUE) adds the residuals to the curve", {
  f <- fit(step, mu ~ 1 + jump(t))
  p <- plot(f, what = curve_plot(partial_residuals = TRUE))
  points <- layer(p, match("GeomPoint", kinds(p)))
  after <- d$t > coef(f)[["mu:jump(t):psi[1]:(Intercept)"]]
  expect_equal(points$y, d$step - coef(f)[["mu:(Intercept)"]] - coef(f)[["mu:jump(t):delta[1]:(Intercept)"]] * mean(after))
  p <- plot(groups, what = curve_plot(term = "mu:s(age, by = group)", partial_residuals = TRUE))
  points <- layer(p, match("GeomPoint", kinds(p)))
  curve <- term_curve(groups, term = "mu:s(age, by = group)", newdata = d[c("age", "group")])$estimate
  expect_equal(points$y, curve + d$y - fitted(groups)$mu)
  # the working residual of log(sigma) is ((y - mu)^2 / sigma^2 - 1) / 2
  p <- plot(groups, what = curve_plot(term = "sigma:s(age)", partial_residuals = TRUE))
  points <- layer(p, match("GeomPoint", kinds(p)))
  z <- (d$y - fitted(groups)$mu) / fitted(groups)$sigma
  expect_equal(points$y, term_curve(groups, term = "sigma:s(age)", newdata = d["age"])$estimate + (z^2 - 1) / 2)
  # and that of a Poisson mean with the log link is (y - mu) / mu
  d$count <- rpois(n, exp(1 + sin(d$t)))
  f <- laplace(laplace_model(response = count, distrib = poisson_distrib(), formula = list(mu ~ 1 + s(t))), d)
  p <- plot(f, what = curve_plot(partial_residuals = TRUE))
  points <- layer(p, match("GeomPoint", kinds(p)))
  expect_equal(points$y, term_curve(f, term = "mu:s(t)", newdata = d["t"])$estimate + d$count / fitted(f)$mu - 1)
  expect_error(curve_plot(partial_residuals = "yes"), "partial_residuals", fixed = TRUE)
})

test_that("prediction_plot() draws each group where it has values, and one line when the groups agree", {
  p <- plot(groups, what = prediction_plot(over = "age", at = list(group = c("control", "drug"))))
  t <- p$data
  drug <- t[t$parameter == "mu" & t$group == "drug", ]
  expect_gte(min(drug$age), min(d$age[d$group == "drug"]))
  expect_equal(drug$value, predict(groups, newdata = drug[c("age", "group")])$mu)
  expect_identical(as.character(unique(t$group[t$parameter == "sigma"])), "control")
  expect_false(any(t$shared[t$parameter == "mu"]))
  expect_identical(p$labels$y, "prediction")
  expect_null(p$labels$subtitle)
  expect_identical(plot(groups, what = prediction_plot(over = "group", at = list(age = 50)))$labels$subtitle, "age = 50")

  of_mu <- parameter_values(names = "mu")
  p <- plot(groups, what = prediction_plot(over = "age", parameters = of_mu, at = list(group = "drug"), observed = TRUE))
  points <- layer(p, match("GeomPoint", kinds(p)))
  expect_equal(points$y, d$y[d$group == "drug"])
  expect_identical(p$labels$y, "y")
  for (what in list(parameter_values(), parameter_values(names = "sigma"), parameter_values(names = "mu", link_scale = TRUE))) {
    expect_error(
      plot(groups, what = prediction_plot(over = "age", parameters = what, observed = TRUE)), "`observed = TRUE`", fixed = TRUE,
      class = "laplace_error_not_available"
    )
  }
})

test_that("random_effects_plot() has the scale of the link, and no names for many levels", {
  e <- data.frame(school = factor(rep(1:60, each = 5)))
  e$k <- rpois(300, exp(1 + rnorm(60, 0, 0.6)[e$school]))
  f <- laplace(laplace_model(response = k, distrib = poisson_distrib(), formula = list(mu ~ 1 + random(1 | school))), e)
  p <- plot(f, what = random_effects_plot())
  expect_identical(p$labels$x, "effect on log(mu)")
  expect_identical(p$labels$y, "school (60 levels)")
  expect_equal(sort(p$data$estimate), sort(random_effects(f)$estimate))
})

test_that("series_plot() draws the predictions of gas() and the hidden states", {
  e <- data.frame(year = 1871:1970, flow = as.numeric(datasets::Nile) / 100)
  e <- e[sample(100), ]
  f <- laplace(laplace_model(response = flow, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + gas(time = year))), e)
  p <- plot(f, what = series_plot(), level = 0.8)
  o <- order(e$year)
  expect_equal(p$data$y, e$flow[o])
  expect_equal(p$data[c("lower", "middle", "upper")], fitted(f, what = quantile_values(probabilities = c(0.1, 0.5, 0.9)))[o, ], ignore_attr = TRUE)
  expect_error(plot(f, what = series_plot(series = "a")), "the model has one series", fixed = TRUE, class = "laplace_error_not_applicable")
  expect_error(plot(groups, what = series_plot()), "`series_plot()` needs", fixed = TRUE, class = "laplace_error_not_applicable")
  expect_error(series_plot(series = 1:7), "at most 6", fixed = TRUE)

  state <- rep(rep(1:2, each = 20), 7)
  h <- data.frame(id = factor(rep(paste0("s", 1:7), each = 40)), day = rep(1:40, 7), y = rpois(280, c(2, 12)[state]))
  law <- hidden_markov_distrib(distrib = poisson_distrib(), states = 2, time = day, by = id)
  f <- laplace(laplace_model(response = y, distrib = law, formula = list(mu ~ 1)), h, seed = 1)
  p <- plot(f, what = series_plot(series = c("s2", "s7")))
  shares <- as.matrix(state_probabilities(f))
  own <- p[[1L]]$data
  expect_identical(as.character(unique(own$series)), "s2")
  expect_identical(as.integer(own$state), max.col(shares)[h$id == "s2"])
  expect_equal(own$level, fitted(f)[["mu[1]"]][1L] * (own$state == 1) + fitted(f)[["mu[2]"]][1L] * (own$state == 2))
  expect_equal(p[[3L]]$data$share, as.vector(shares[h$id == "s2", ]))
  expect_error(plot(f, what = series_plot(series = "s9")), "no series `s9`", fixed = TRUE, class = "laplace_error_unknown_name")
  expect_no_error(plot(f, what = series_plot()))
})

test_that("the plot of penalty_path() has one row for each term and one line for each value of a second rate", {
  cars <- list(mpg = mtcars$mpg, A = scale(as.matrix(mtcars[, 2:6])), B = scale(as.matrix(mtcars[, 7:11])))
  law <- gaussian1_distrib()
  f <- laplace(laplace_model(response = mpg, distrib = law, formula = list(mu ~ 1 + lasso(A) + enet(B, n_alpha = 4))), cars)
  path <- penalty_path(f)
  p <- plot(path)
  expect_identical(vapply(1:2, function(i) p[[i]][[1L]]$labels$title, ""), c("mu:lasso(A)", "mu:enet(B)"))
  chosen <- path@points[path@points$chosen, ]
  others <- path@points[["mu:lasso(A):lambda"]] == chosen[["mu:lasso(A):lambda"]]
  criterion <- p[[2L]][[2L]]$data
  expect_length(unique(criterion$line), 4L)
  expect_setequal(criterion$value, path@points$bic[others])
  # the coefficients at the chosen value of alpha
  b <- p[[2L]][[1L]]$data
  expect_true(all(startsWith(b$name, "mu:enet(B):")))
  expect_true(all(path@points[["mu:enet(B):alpha"]][b$point] == chosen[["mu:enet(B):alpha"]]))
  expect_equal(b$at, path@points[["mu:enet(B):lambda"]][b$point])
  expect_s3_class(plot(path, along = "mu:lasso(A):lambda")[[1L]], "ggplot")
  # fits that did not converge have no criterion: a gap, a note and no warning
  path@points$bic[which(others & !path@points$chosen)[1:3]] <- NA
  expect_no_warning(p <- plot(path))
  expect_match(p[[2L]][[2L]]$labels$caption, "3 of 100 fits did not converge", fixed = TRUE)
  # names that would cover each other are moved apart, in the same order
  apart <- spread(c(0, 0.01, 0.02, 5), 1)
  expect_true(all(diff(apart) > 0.99) && !is.unsorted(apart))
})

grDevices::dev.off()

test_that("the observed values of any variable of the model can be drawn", {
  set.seed(5)
  d <- data.frame(age = stats::runif(120, 20, 70), g = rep(c("a", "b", "c"), 40), old = rep(c(TRUE, TRUE, FALSE, FALSE), 30))
  d$y <- 0.1 * d$age + (d$g == "b") + d$old + stats::rnorm(120)
  f <- laplace(model = laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + g + old + log(age))), data = d)
  mu <- parameter_values(names = "mu")
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  # a factor, TRUE and FALSE, and a variable that only a function reads have no column of their own in the table
  for (over in c("g", "old", "age")) {
    p <- plot(f, what = prediction_plot(over = over, parameters = mu, observed = TRUE))
    points <- ggplot2::layer_data(p, 1L)
    expect_equal(points$y, d$y)
    x <- if (over == "age") d$age else as.integer(factor(d[[over]]))
    expect_equal(if (over == "age") points$x else round(as.numeric(points$x)), x, ignore_attr = TRUE)
    expect_equal(plot(f, what = residual_plot(against = over))$data$residual, residuals(f)$residual)
  }
  # the points of the levels that are drawn, and of no other
  p <- plot(f, what = prediction_plot(over = "age", parameters = mu, at = list(g = c("a", "b")), observed = TRUE))
  expect_equal(ggplot2::layer_data(p, 1L)$y, d$y[d$g != "c"])
  expect_length(unique(ggplot2::layer_data(p, 1L)$colour), 2L)
})

test_that("the responses of a copula are compared with simulated ones, each in the values that it can have", {
  set.seed(8)
  d <- data.frame(y1 = stats::rnorm(400))
  d$y2 <- stats::qexp(stats::pnorm(0.6 * d$y1 + 0.8 * stats::rnorm(400)))
  f <- laplace(
    model = laplace_model(
      response = c(y1, y2),
      distrib = gaussian_copula(margins = list(gaussian1_distrib(), gamma1_distrib())),
      formula = list(mu ~ 1)
    ),
    data = d
  )
  # as for a vector distrib, one plot with a line for each response and one for the row
  expect_identical(sort(unique(plot(f)$data$line)), c("joint", "y1", "y2"))
  # near 0 the density of the positive response, close to 1, is not halved by what the kernel puts below 0
  positive <- plot(f, what = simulation_plot(nsim = 3))[[2L]]
  expect_true(all(positive$data$density[positive$data$x == min(positive$data$x)] > 0.6))
  expect_equal(positive$labels$x, "y2")
  expect_s3_class(plot(f, what = simulation_plot(nsim = 3, difference = TRUE)), "ggplot")
  v <- fitted(f)
  r <- residuals(f)
  expect_identical(names(r), c("residual(y1)", "residual(y2)", "joint"))
  expect_equal(r[["residual(y1)"]], (d$y1 - v[["mu[y1]"]]) / v[["sigma[y1]"]], tolerance = 1e-6)
  z <- as.matrix(r[1:2])
  rho <- fitted(f, what = correlation_values())[[1L]][1L]
  expect_equal(r$joint, unname(stats::qnorm(stats::pchisq(stats::mahalanobis(z, 0, matrix(c(1, rho, rho, 1), 2)), 2))), tolerance = 1e-5)
  moments <- fitted(f, what = moment_values())
  expect_equal(moments[["mean(y2)"]], v[["mu[y2]"]], tolerance = 1e-10)
  expect_equal(residuals(f, type = response_residuals())[["residual(y2)"]], d$y2 - v[["mu[y2]"]], tolerance = 1e-10)
  q <- fitted(f, what = quantile_values(probabilities = c(0.1, 0.9)))
  expect_identical(names(q), c("quantile(0.1)(y1)", "quantile(0.9)(y1)", "quantile(0.1)(y2)", "quantile(0.9)(y2)"))
  expect_equal(q[["quantile(0.9)(y1)"]], stats::qnorm(0.9, v[["mu[y1]"]], v[["sigma[y1]"]]), tolerance = 1e-8)
})

test_that("the panels of plot() share the residuals of a model of counts", {
  set.seed(3)
  e <- data.frame(x = stats::runif(100))
  e$y <- stats::rpois(100, exp(1 + e$x))
  f <- laplace(model = laplace_model(response = y, distrib = poisson_distrib(), formula = list(mu ~ 1 + x)), data = e)
  asked <- character()
  ask <- laplace:::ask_fits
  local_mocked_bindings(ask_fits = function(fits, question, ...) {
    asked <<- c(asked, question)
    ask(fits, question, ...)
  }, .package = "laplace")
  p <- plot(f)
  expect_s3_class(p, "patchwork")
  expect_identical(sum(asked == "residuals"), 1L)
  # without a seed the residuals use the generator of R, as they did
  set.seed(4)
  one <- residuals(f)
  set.seed(4)
  expect_identical(residuals(f), one)
  expect_false(identical(residuals(f), one))
})
