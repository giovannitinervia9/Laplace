# Each object, then what it must print.
printed <- function(x) capture.output(print(x))

test_that("the objects of a response and its distrib print cleanly", {
  expect_identical(printed(mixture_distrib(distrib = poisson_distrib(), components = 3)), c(
    'mixture of 3 poisson distribs',
    '  mu[1]      log link                  mean',
    '  mu[2]      log link                  mean',
    '  mu[3]      log link                  mean',
    '  weight[1]  log ratio to component 3  probability of component 1',
    '  weight[2]  log ratio to component 3  probability of component 2'
  ))
  expect_identical(printed(fixed_distrib(
    distrib = truncated_distrib(distrib = student_t1_distrib(), lower = 0),
    values = c(nu = 5)
  )), c(
    'student_t1 distrib, truncated with lower = 0',
    '  mu     identity link  location, the median',
    '  sigma  log link       scale, not the standard deviation',
    '  nu     = 5            degrees of freedom'
  ))
  expect_identical(printed(hidden_markov_distrib(distrib = inflated_distrib(distrib = poisson_distrib()), states = 2)), c(
    'hidden Markov chain of 2 poisson distribs inflated at (0),',
    '    init = uniform_init()',
    '  mu[1]             log link                         mean',
    '  mu[2]             log link                         mean',
    '  mass[0, 1]        logit link                       probability added at 0',
    '  mass[0, 2]        logit link                       probability added at 0',
    '  transition[1, 2]  log ratio to staying in state 1  probability of going from state 1 to state 2',
    '  transition[2, 1]  log ratio to staying in state 2  probability of going from state 2 to state 1'
  ))
  expect_identical(printed(adjusted_distrib(distrib = gamma1_distrib(), at = c(cap = 10))), c(
    'gamma1 distrib adjusted at (cap = 10)',
    '  mu         log link    mean',
    '  phi        log link    dispersion: the variance is phi mu^2',
    '  mass[cap]  logit link  probability of 10'
  ))
  expect_identical(printed(adjusted_distrib(distrib = gamma1_distrib(), at = c(zero = 0, cap = 10))), c(
    'gamma1 distrib adjusted at (zero = 0, cap = 10)',
    '  mu          log link                      mean',
    '  phi         log link                      dispersion: the variance is phi mu^2',
    '  mass[zero]  log ratio to the gamma1 part  probability of 0',
    '  mass[cap]   log ratio to the gamma1 part  probability of 10'
  ))
  expect_identical(printed(multinomial_distrib(reference = train)), c(
    'multinomial distrib, reference = `train`',
    '  mu  log ratio to `train`  probability of a category'
  ))
  expect_identical(printed(dirichlet_distrib()), c(
    'dirichlet distrib',
    '  mu   log ratio to the last column  mean share of a category',
    '  phi  log link                      precision'
  ))
  expect_identical(printed(ordinal_distrib(reverse = TRUE)), c(
    'ordinal distrib, cumulative_ordlink(link = logit_link()), parallel = TRUE,',
    '    reverse = TRUE',
    '  mu  logit link of P(Y > k)  one intercept for each k'
  ))
  expect_identical(printed(mvstudent_t2_distrib(precision = diagonal_matrix(), link_mu = list(chol = log_link()))), c(
    'mvstudent_t2 distrib',
    '  mu  log link for `chol`, identity link for the others',
    '  nu  log link',
    '  precision = diagonal_matrix()'
  ))
  expect_identical(printed(gaussian_copula(margins = list(poisson_distrib(), fixed_distrib(distrib = gamma1_distrib(), values = c(phi = 1))))), c(
    '<gaussian_copula(margins = list(poisson, gamma1), correlation = unstructured_matrix())>'
  ))
  expect_identical(printed(fixed_distrib(distrib = student_t_copula(), values = c(nu = 5))), c(
    '<student_t_copula(correlation = unstructured_matrix()), nu = 5>'
  ))
  expect_identical(printed(cumulative_ordlink(link = probit_link())), c(
    '<cumulative_ordlink(link = probit_link())>'
  ))
  expect_identical(printed(box_cox_transform(exponent = 0.5)), c(
    '<box_cox_transform(exponent = 0.5)>'
  ))
  expect_identical(printed(interval_censored_response(lower = a, upper = b)), c(
    '<interval_censored_response(lower = `a`, upper = `b`)>'
  ))
  expect_identical(printed(uniform_init()), c(
    '<uniform_init()>'
  ))
  expect_identical(printed(graph_matrix(edges = list(c("a", "b")))), c(
    '<graph_matrix(edges = list(c("a", "b")), zeros_in_inverse = FALSE)>'
  ))
})

test_that("the number of free coordinates is right for an even and an odd number of responses", {
  count <- function(distrib, columns) sum(startsWith(names(vector_parameters(distrib, columns)), "co"))
  for (d in 3:6) {
    columns <- letters[seq_len(d)]
    expect_identical(count(mvgaussian1_distrib(), columns), as.integer(choose(d, 2)))
    expect_identical(count(mvgaussian1_distrib(covariance = unstructured_matrix()), columns), as.integer(choose(d + 1, 2)))
  }
})

test_that("a logarithm of a ratio that is held says its scale", {
  d <- fixed_distrib(distrib = mixture_distrib(distrib = poisson_distrib(), components = 2), values = c("weight[1]" = 0))
  expect_identical(utils::capture.output(print(d))[4L], "  weight[1]  = 0, log ratio to component 2  probability of component 1")
  m <- laplace_model(response = y, distrib = d, formula = list(mu ~ 1))
  expect_true("weight[1] = 0, log ratio to component 2" %in% utils::capture.output(print(m)))
})
