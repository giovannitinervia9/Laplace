skewnormal_gamma_bound <- sqrt(2) * (4 - pi) / (pi - 2)^1.5

law <- function(discrete, support, parameters, location, size = FALSE, effects = TRUE, centred = TRUE) {
  list(
    discrete = discrete,
    support = support,
    parameters = parameters,
    location = location,
    size = size,
    effects = effects,
    centred = centred
  )
}

univariate_laws <- list(
  bernoulli = law(
    discrete = TRUE,
    support = c(0, 1),
    parameters = list(
      mu = list(lower = 0, upper = 1, meaning = "mean, the probability of 1")
    ),
    location = "mu",
    effects = FALSE
  ),
  beta = law(
    discrete = FALSE,
    support = c(0, 1),
    parameters = list(
      mu = list(lower = 0, upper = 1, meaning = "mean"),
      phi = list(lower = 0, upper = Inf, meaning = "precision")
    ),
    location = "mu",
    effects = FALSE
  ),
  betabinom = law(
    discrete = TRUE,
    support = c(0, Inf),
    parameters = list(
      mu = list(lower = 0, upper = 1, meaning = "mean proportion"),
      sigma = list(lower = 0, upper = Inf, meaning = "dispersion: the limit at 0 is the binomial")
    ),
    location = "mu",
    size = TRUE,
    effects = FALSE
  ),
  binomial = law(
    discrete = TRUE,
    support = c(0, Inf),
    parameters = list(
      mu = list(lower = 0, upper = 1, meaning = "mean proportion, the probability of a success")
    ),
    location = "mu",
    size = TRUE,
    effects = FALSE
  ),
  cauchy = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "location, the median"),
      sigma = list(lower = 0, upper = Inf, meaning = "scale")
    ),
    location = "mu"
  ),
  chisq = law(
    discrete = FALSE,
    support = c(0, Inf),
    parameters = list(
      mu = list(lower = 0, upper = Inf, meaning = "degrees of freedom, the mean")
    ),
    location = "mu",
    effects = FALSE
  ),
  enet = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "location, the mean and the median"),
      lambda = list(lower = 0, upper = Inf, meaning = "rate, the weight of the penalty"),
      alpha = list(lower = 0, upper = 1, meaning = "share of the Laplace part, the rest being Gaussian")
    ),
    location = "mu"
  ),
  exponential = law(
    discrete = FALSE,
    support = c(0, Inf),
    parameters = list(
      mu = list(lower = 0, upper = Inf, meaning = "mean")
    ),
    location = "mu"
  ),
  gamma1 = law(
    discrete = FALSE,
    support = c(0, Inf),
    parameters = list(
      mu = list(lower = 0, upper = Inf, meaning = "mean"),
      phi = list(lower = 0, upper = Inf, meaning = "dispersion: the variance is phi mu^2")
    ),
    location = "mu"
  ),
  gamma2 = law(
    discrete = FALSE,
    support = c(0, Inf),
    parameters = list(
      mu = list(lower = 0, upper = Inf, meaning = "mean"),
      sigma2 = list(lower = 0, upper = Inf, meaning = "variance")
    ),
    location = "mu"
  ),
  gaussian1 = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "mean"),
      sigma = list(lower = 0, upper = Inf, meaning = "standard deviation")
    ),
    location = "mu"
  ),
  gaussian2 = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "mean"),
      v = list(lower = 0, upper = Inf, meaning = "variance")
    ),
    location = "mu"
  ),
  gaussian3 = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "mean"),
      tau = list(lower = 0, upper = Inf, meaning = "precision, the inverse of the variance")
    ),
    location = "mu"
  ),
  geometric = law(
    discrete = TRUE,
    support = c(0, Inf),
    parameters = list(
      mu = list(lower = 0, upper = Inf, meaning = "mean")
    ),
    location = "mu",
    effects = FALSE
  ),
  gumbel = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "location, the mode"),
      sigma = list(lower = 0, upper = Inf, meaning = "scale")
    ),
    location = "mu",
    centred = FALSE
  ),
  invgauss = law(
    discrete = FALSE,
    support = c(0, Inf),
    parameters = list(
      mu = list(lower = 0, upper = Inf, meaning = "mean"),
      phi = list(lower = 0, upper = Inf, meaning = "dispersion: the variance is phi mu^3")
    ),
    location = "mu"
  ),
  laplace1 = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "location, the mean and the median"),
      sigma = list(lower = 0, upper = Inf, meaning = "scale")
    ),
    location = "mu"
  ),
  laplace2 = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "location, the mean and the median"),
      lambda = list(lower = 0, upper = Inf, meaning = "rate, the inverse of the scale")
    ),
    location = "mu"
  ),
  logistic = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "location, the mean"),
      sigma = list(lower = 0, upper = Inf, meaning = "scale")
    ),
    location = "mu"
  ),
  lognormal1 = law(
    discrete = FALSE,
    support = c(0, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "mean of the logarithm"),
      v = list(lower = 0, upper = Inf, meaning = "variance of the logarithm")
    ),
    location = "mu"
  ),
  lognormal2 = law(
    discrete = FALSE,
    support = c(0, Inf),
    parameters = list(
      m = list(lower = 0, upper = Inf, meaning = "mean"),
      v = list(lower = 0, upper = Inf, meaning = "variance")
    ),
    location = "m"
  ),
  mcp = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "location, the mode and the median"),
      lambda = list(lower = 0, upper = Inf, meaning = "rate, the slope of the penalty at the location"),
      gamma = list(lower = 0, upper = Inf, meaning = "concavity: the penalty bends up to the distance gamma lambda"),
      tail_scale = list(lower = 0, upper = Inf, meaning = "scale of the Student t tail beyond gamma lambda"),
      tail_df = list(lower = 0, upper = Inf, meaning = "degrees of freedom of the tail")
    ),
    location = "mu"
  ),
  negbin1 = law(
    discrete = TRUE,
    support = c(0, Inf),
    parameters = list(
      mu = list(lower = 0, upper = Inf, meaning = "mean"),
      theta = list(lower = 0, upper = Inf, meaning = "dispersion: the variance is mu (1 + theta)")
    ),
    location = "mu",
    effects = FALSE
  ),
  negbin2 = law(
    discrete = TRUE,
    support = c(0, Inf),
    parameters = list(
      mu = list(lower = 0, upper = Inf, meaning = "mean"),
      theta = list(lower = 0, upper = Inf, meaning = "dispersion: the variance is mu + mu^2 / theta")
    ),
    location = "mu",
    effects = FALSE
  ),
  pig = law(
    discrete = TRUE,
    support = c(0, Inf),
    parameters = list(
      mu = list(lower = 0, upper = Inf, meaning = "mean"),
      alpha = list(lower = 0, upper = Inf, meaning = "shape: the limit for large values is the Poisson")
    ),
    location = "mu",
    effects = FALSE
  ),
  poisson = law(
    discrete = TRUE,
    support = c(0, Inf),
    parameters = list(
      mu = list(lower = 0, upper = Inf, meaning = "mean")
    ),
    location = "mu",
    effects = FALSE
  ),
  powerexp = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "location, the mean and the median"),
      sigma = list(lower = 0, upper = Inf, meaning = "standard deviation"),
      p = list(lower = 0, upper = Inf, meaning = "shape, the exponent of the tails")
    ),
    location = "mu"
  ),
  pseudohuber = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "location, the mean and the median"),
      sigma = list(lower = 0, upper = Inf, meaning = "standard deviation"),
      nu = list(lower = 0, upper = Inf, meaning = "shape, from Laplace near 0 to Gaussian for large values")
    ),
    location = "mu"
  ),
  scad = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "location, the mode and the median"),
      lambda = list(lower = 0, upper = Inf, meaning = "rate, the slope of the penalty at the location"),
      a = list(lower = 1, upper = Inf, meaning = "shape: the penalty bends between the distances lambda and a lambda"),
      tail_scale = list(lower = 0, upper = Inf, meaning = "scale of the Student t tail beyond a lambda"),
      tail_df = list(lower = 0, upper = Inf, meaning = "degrees of freedom of the tail")
    ),
    location = "mu"
  ),
  skewnormal = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "mean"),
      sigma = list(lower = 0, upper = Inf, meaning = "standard deviation"),
      gamma = list(lower = -skewnormal_gamma_bound, upper = skewnormal_gamma_bound, meaning = "skewness")
    ),
    location = "mu"
  ),
  skewt = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "location"),
      sigma = list(lower = 0, upper = Inf, meaning = "scale, not the standard deviation"),
      alpha = list(lower = -Inf, upper = Inf, meaning = "shape: 0 gives the Student t"),
      nu = list(lower = 0, upper = Inf, meaning = "degrees of freedom")
    ),
    location = "mu",
    centred = FALSE
  ),
  student_t1 = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "location, the median"),
      sigma = list(lower = 0, upper = Inf, meaning = "scale, not the standard deviation"),
      nu = list(lower = 0, upper = Inf, meaning = "degrees of freedom")
    ),
    location = "mu"
  ),
  student_t2 = law(
    discrete = FALSE,
    support = c(-Inf, Inf),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "mean"),
      sigma = list(lower = 0, upper = Inf, meaning = "standard deviation"),
      nu = list(lower = 2, upper = Inf, meaning = "degrees of freedom")
    ),
    location = "mu"
  ),
  vonmises = law(
    discrete = FALSE,
    support = c(-pi, pi),
    parameters = list(
      mu = list(lower = -Inf, upper = Inf, meaning = "mean direction, an angle in radians"),
      s = list(lower = 0, upper = Inf, meaning = "circular standard deviation")
    ),
    location = "mu",
    effects = FALSE
  ),
  weibull = law(
    discrete = FALSE,
    support = c(0, Inf),
    parameters = list(
      m = list(lower = 0, upper = Inf, meaning = "mean"),
      sigma = list(lower = 0, upper = Inf, meaning = "shape, the exponent of the cumulative hazard")
    ),
    location = "m"
  )
)
