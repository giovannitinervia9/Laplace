#' Bernoulli distrib
#'
#' Builds a distrib for a Bernoulli response, a discrete variable equal to 0 or 1.
#'
#' The probability that the response \eqn{Y} equals \eqn{y} is
#' \deqn{P(Y = y) = \mu^y (1 - \mu)^{1 - y}, \quad y \in \{0, 1\}}
#' where \eqn{\mu \in (0, 1)} is the mean, which is the probability of 1.
#' The mean is \eqn{\mu}, and the variance is \eqn{\mu (1 - \mu)}.
#' The default link for `mu` is \code{\link{logit_link}}.
#'
#' @param link_mu Link for the mean `mu` (the probability of 1, in \eqn{(0, 1)}).
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{binomial_distrib}}, \code{\link{fixed_distrib}}, \code{\link{laplace_model}},
#'   \code{\link{available_distribs}}
#' @examples
#' bernoulli_distrib()
#' bernoulli_distrib(link_mu = probit_link())
#' @export
bernoulli_distrib <- function(link_mu = logit_link()) {
  exact_arguments("bernoulli_distrib")
  univariate_distrib("bernoulli", list(mu = link_mu))
}

#' Beta distrib
#'
#' Builds a distrib for a beta response, a continuous variable in the open interval \eqn{(0, 1)}.
#'
#' The probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, \phi) =
#'   \frac{\Gamma(\phi)}{\Gamma(\alpha)\Gamma(\beta)} y^{\alpha - 1} (1 - y)^{\beta - 1}, \quad y \in (0, 1)}
#' Here \eqn{\alpha = \mu \phi}, \eqn{\beta = (1 - \mu) \phi}, and \eqn{\Gamma} is the gamma function.
#' The parameter \eqn{\mu \in (0, 1)} is the mean.
#' The parameter \eqn{\phi > 0} is the precision, which shrinks the variance as it grows.
#' The mean is \eqn{\mu}, and the variance is \eqn{\mu (1 - \mu) / (\phi + 1)}.
#' This mean-precision parametrization for beta regression is described by Ferrari and Cribari-Neto (2004), Smithson
#' and Verkuilen (2006), and Cribari-Neto and Zeileis (2010).
#' The default links are \code{\link{logit_link}} for `mu` and \code{\link{log_link}} for `phi`.
#'
#' @param link_mu Link for the mean `mu` in \eqn{(0, 1)}.
#' @param link_phi Link for the precision `phi` in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' Ferrari, S. and Cribari-Neto, F. (2004). Beta regression for modelling rates and proportions. *Journal of Applied
#' Statistics*, 31(7), 799--815. \doi{10.1080/0266476042000214501}
#'
#' Smithson, M. and Verkuilen, J. (2006). A better lemon squeezer? Maximum-likelihood regression with beta-distributed
#' dependent variables. *Psychological Methods*, 11(1), 54--71. \doi{10.1037/1082-989x.11.1.54}
#'
#' Cribari-Neto, F. and Zeileis, A. (2010). Beta regression in R. *Journal of Statistical Software*, 34(2), 1--24.
#' \doi{10.18637/jss.v034.i02}
#' @seealso \code{\link{betabinom_distrib}}, \code{\link{fixed_distrib}}, \code{\link{laplace_model}},
#'   \code{\link{available_distribs}}
#' @examples
#' beta_distrib()
#' beta_distrib(link_mu = probit_link(), link_phi = identity_link())
#' @export
beta_distrib <- function(link_mu = logit_link(), link_phi = log_link()) {
  exact_arguments("beta_distrib")
  univariate_distrib("beta", list(mu = link_mu, phi = link_phi))
}

#' Beta-binomial distrib
#'
#' Builds a distrib for a beta-binomial response, a whole number from 0 to `size`.
#'
#' With \eqn{n} trials given by `size`, the probability that the response \eqn{Y} equals \eqn{y} is
#' \deqn{P(Y = y) = \binom{n}{y} \frac{B(y + a, n - y + b)}{B(a, b)}, \quad y \in \{0, 1, \dots, n\}}
#' Here \eqn{a = \mu / \sigma} and \eqn{b = (1 - \mu) / \sigma}.
#' The symbol \eqn{\binom{n}{y}} is the binomial coefficient, and \eqn{B} is the beta function.
#' The parameter \eqn{\mu \in (0, 1)} is the mean proportion.
#' The parameter \eqn{\sigma > 0} is the dispersion, which raises the variance above the binomial variance.
#' The limit as \eqn{\sigma} approaches 0 is \code{\link{binomial_distrib}}.
#' The mean is \eqn{n \mu}, and the variance is \eqn{n \mu (1 - \mu) (1 + n \sigma) / (1 + \sigma)}.
#' The beta-binomial distribution models binomial counts whose success probability varies across observations according
#' to a beta distribution (Skellam, 1948), and is used for overdispersed proportions in regression (Williams, 1975;
#' Crowder, 1978).
#' The default links are \code{\link{logit_link}} for `mu` and \code{\link{log_link}} for `sigma`.
#'
#' @param link_mu Link for the mean proportion `mu` in \eqn{(0, 1)}.
#' @param link_sigma Link for the dispersion `sigma` in \eqn{(0, \infty)}.
#' @param size Whole number of at least 1, or the unquoted name of a column in the data, equal to the number of trials
#'   \eqn{n}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' Skellam, J. G. (1948). A probability distribution derived from the binomial distribution by regarding the probability of
#' success as variable between the sets of trials. *Journal of the Royal Statistical Society Series B: Statistical
#' Methodology*, 10(2), 257--261. \doi{10.1111/j.2517-6161.1948.tb00014.x}
#'
#' Williams, D. A. (1975). The analysis of binary responses from toxicological experiments involving reproduction and
#' teratogenicity. *Biometrics*, 31(4), 949--952. \doi{10.2307/2529820}
#'
#' Crowder, M. J. (1978). Beta-binomial ANOVA for proportions. *Applied Statistics*, 27(1), 34--37.
#' \doi{10.2307/2346223}
#' @seealso \code{\link{binomial_distrib}}, \code{\link{beta_distrib}}, \code{\link{fixed_distrib}},
#'   \code{\link{laplace_model}}, \code{\link{available_distribs}}
#' @examples
#' betabinom_distrib(size = 10)
#' betabinom_distrib(link_mu = cloglog_link(), size = trials)
#' @export
betabinom_distrib <- function(link_mu = logit_link(), link_sigma = log_link(), size) {
  exact_arguments("betabinom_distrib")
  if (missing(size)) {
    stop_laplace("missing_argument", "`size` is required.", where = "`betabinom_distrib()`", argument = "size")
  }
  univariate_distrib(
    "betabinom",
    list(mu = link_mu, sigma = link_sigma),
    size = capture_size(substitute(size), parent.frame(), "betabinom_distrib")
  )
}

#' Binomial distrib
#'
#' Builds a distrib for a binomial response, a whole number from 0 to `size`.
#'
#' With \eqn{n} trials given by `size`, the probability that the response \eqn{Y} equals \eqn{y} is
#' \deqn{P(Y = y) = \binom{n}{y} \mu^y (1 - \mu)^{n - y}, \quad y \in \{0, 1, \dots, n\}}
#' where \eqn{\mu \in (0, 1)} is the mean proportion (the probability of a success) and \eqn{\binom{n}{y}} is the
#' binomial coefficient.
#' When `size` is 1, this distrib matches \code{\link{bernoulli_distrib}}.
#' The mean is \eqn{n \mu}, and the variance is \eqn{n \mu (1 - \mu)}.
#' The default link for `mu` is \code{\link{logit_link}}.
#'
#' @param link_mu Link for the mean proportion `mu` (the probability of a success, in \eqn{(0, 1)}).
#' @param size Whole number of at least 1, or the unquoted name of a column in the data, equal to the number of trials
#'   \eqn{n}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{bernoulli_distrib}}, \code{\link{betabinom_distrib}}, \code{\link{fixed_distrib}},
#'   \code{\link{laplace_model}}, \code{\link{available_distribs}}
#' @examples
#' binomial_distrib(size = 10)
#' binomial_distrib(link_mu = probit_link(), size = trials)
#' @export
binomial_distrib <- function(link_mu = logit_link(), size = 1) {
  exact_arguments("binomial_distrib")
  univariate_distrib(
    "binomial",
    list(mu = link_mu),
    size = capture_size(substitute(size), parent.frame(), "binomial_distrib")
  )
}

#' Cauchy distrib
#'
#' Builds a distrib for a Cauchy response, which can be any real number.
#'
#' The probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, \sigma) =
#'   \frac{1}{\pi \sigma \biggl(1 + \biggl(\frac{y - \mu}{\sigma}\biggr)^2\biggr)}, \quad y \in (-\infty, \infty)}
#' The parameter \eqn{\mu \in (-\infty, \infty)} is the location, which is the median.
#' The parameter \eqn{\sigma > 0} is the scale, which equals half the interquartile range:
#' \eqn{P(|Y - \mu| \le \sigma) = 1/2}.
#' A Cauchy variable has no mean and no variance.
#' The default links are \code{\link{identity_link}} for `mu` and \code{\link{log_link}} for `sigma`.
#'
#' @param link_mu Link for the location `mu` (the median, in \eqn{(-\infty, \infty)}).
#' @param link_sigma Link for the scale `sigma` in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{gaussian1_distrib}}, \code{\link{fixed_distrib}}, \code{\link{laplace_model}},
#'   \code{\link{available_distribs}}
#' @examples
#' cauchy_distrib()
#' cauchy_distrib(link_sigma = softplus_link())
#' @export
cauchy_distrib <- function(link_mu = identity_link(), link_sigma = log_link()) {
  exact_arguments("cauchy_distrib")
  univariate_distrib("cauchy", list(mu = link_mu, sigma = link_sigma))
}

#' Chi-square distrib
#'
#' Builds a distrib for a chi-square response, a positive real number.
#'
#' The probability density at a response \eqn{y} is
#' \deqn{f(y; \mu) = \frac{1}{2^{\mu / 2} \Gamma(\mu / 2)} y^{\mu / 2 - 1} e^{-y / 2}, \quad y > 0}
#' where \eqn{\mu > 0} is the degrees of freedom (equal to the mean and treated as a continuous parameter) and
#' \eqn{\Gamma} is the gamma function.
#' This distrib is a gamma distribution with shape \eqn{\mu / 2} and scale 2.
#' The mean is \eqn{\mu}, and the variance is \eqn{2 \mu}.
#' The default link for `mu` is \code{\link{log_link}}.
#'
#' @param link_mu Link for the degrees of freedom `mu` (also the mean, in \eqn{(0, \infty)}).
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{gamma1_distrib}}, \code{\link{gamma2_distrib}}, \code{\link{exponential_distrib}},
#'   \code{\link{laplace_model}}, \code{\link{available_distribs}}
#' @examples
#' chisq_distrib()
#' chisq_distrib(link_mu = sqrt_link())
#' @export
chisq_distrib <- function(link_mu = log_link()) {
  exact_arguments("chisq_distrib")
  univariate_distrib("chisq", list(mu = link_mu))
}

#' Elastic-net distrib
#'
#' Builds a distrib for an elastic-net response, which can be any real number.
#'
#' The density is the normalized product of a Laplace density and a Gaussian density that share the location \eqn{\mu},
#' so its negative logarithm is the elastic-net penalty (Zou and Hastie, 2005).
#' At a response \eqn{y}, the probability density is
#' \deqn{f(y; \mu, \lambda, \alpha) =
#'   \frac{\sqrt{c}}{2 M(x)} \exp\biggl(-a |y - \mu| - \frac{c (y - \mu)^2}{2}\biggr), \quad y \in (-\infty, \infty)}
#' Here \eqn{a = \lambda \alpha} is the Laplace rate, \eqn{c = \lambda (1 - \alpha)} is the Gaussian precision, and
#' \eqn{x = a / \sqrt{c}}.
#' The function \eqn{M(x) = \Phi(-x) / \phi(x)} is the Mills ratio, where \eqn{\Phi} and \eqn{\phi} are the cumulative
#' distribution function and density of the standard Gaussian distribution.
#' The parameter \eqn{\mu \in (-\infty, \infty)} is the location, which is both the mean and the median.
#' The parameter \eqn{\lambda > 0} is the rate, which is the weight of the penalty.
#' The parameter \eqn{\alpha \in (0, 1)} is the share of the Laplace part, while the rest is Gaussian.
#' The mean is \eqn{\mu}.
#' The variance is \eqn{\bigl(1 + x^2 - x / M(x)\bigr) / c}.
#' The default links are \code{\link{identity_link}} for `mu`, \code{\link{log_link}} for `lambda`, and
#' \code{\link{logit_link}} for `alpha`.
#'
#' @param link_mu Link for the location `mu` (the mean and the median, in \eqn{(-\infty, \infty)}).
#' @param link_lambda Link for the rate `lambda` (the weight of the penalty, in \eqn{(0, \infty)}).
#' @param link_alpha Link for the mixing share `alpha` (the share of the Laplace part, in \eqn{(0, 1)}).
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' Zou, H. and Hastie, T. (2005). Regularization and variable selection via the elastic net. *Journal of the Royal
#' Statistical Society Series B: Statistical Methodology*, 67(2), 301--320. \doi{10.1111/j.1467-9868.2005.00503.x}
#' @seealso \code{\link{gaussian1_distrib}}, \code{\link{fixed_distrib}}, \code{\link{laplace_model}},
#'   \code{\link{available_distribs}}
#' @examples
#' enet_distrib()
#' enet_distrib(link_alpha = probit_link())
#' @export
enet_distrib <- function(link_mu = identity_link(), link_lambda = log_link(), link_alpha = logit_link()) {
  exact_arguments("enet_distrib")
  univariate_distrib("enet", list(mu = link_mu, lambda = link_lambda, alpha = link_alpha))
}

#' Exponential distrib
#'
#' Builds a distrib for an exponential response, a positive real number.
#'
#' The probability density at a response \eqn{y} is
#' \deqn{f(y; \mu) = \frac{1}{\mu} e^{-y / \mu}, \quad y > 0}
#' where \eqn{\mu > 0} is the mean (the inverse of the rate).
#' The mean is \eqn{\mu}, and the variance is \eqn{\mu^2}.
#' The default link for `mu` is \code{\link{log_link}}.
#'
#' @param link_mu Link for the mean `mu` in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{gamma1_distrib}}, \code{\link{gamma2_distrib}}, \code{\link{chisq_distrib}},
#'   \code{\link{laplace_model}}, \code{\link{available_distribs}}
#' @examples
#' exponential_distrib()
#' exponential_distrib(link_mu = inverse_link())
#' @export
exponential_distrib <- function(link_mu = log_link()) {
  exact_arguments("exponential_distrib")
  univariate_distrib("exponential", list(mu = link_mu))
}

#' Gamma distrib (mean and dispersion)
#'
#' Builds a distrib for a gamma response, a positive real number, parameterized by its mean and dispersion.
#'
#' The probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, \phi) = \frac{1}{\Gamma(s) (\mu \phi)^s} y^{s - 1} e^{-y / (\mu \phi)}, \quad y > 0}
#' Here \eqn{s = 1 / \phi} is the shape, \eqn{\mu \phi} is the scale, and \eqn{\Gamma} is the gamma function.
#' The parameter \eqn{\mu > 0} is the mean, and \eqn{\phi > 0} is the dispersion.
#' The mean is \eqn{\mu}, and the variance is \eqn{\phi \mu^2}.
#' This distrib is the mean-dispersion parametrization of the gamma exponential dispersion model (Nelder and Wedderburn,
#' 1972; Jørgensen, 1987; Firth, 1988), and is one of two parametrizations of the gamma law, with
#' \code{\link{gamma2_distrib}}.
#' The default links are \code{\link{log_link}} for `mu` and \code{\link{log_link}} for `phi`.
#'
#' @param link_mu Link for the mean `mu` in \eqn{(0, \infty)}.
#' @param link_phi Link for the dispersion `phi` (so the variance is \eqn{\phi \mu^2}, in \eqn{(0, \infty)}).
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' Nelder, J. A. and Wedderburn, R. W. M. (1972). Generalized linear models. *Journal of the Royal Statistical Society.
#' Series A (General)*, 135(3), 370--384. \doi{10.2307/2344614}
#'
#' Jørgensen, B. (1987). Exponential dispersion models. *Journal of the Royal Statistical Society Series B: Statistical
#' Methodology*, 49(2), 127--145. \doi{10.1111/j.2517-6161.1987.tb01685.x}
#'
#' Firth, D. (1988). Multiplicative errors: log-normal or gamma? *Journal of the Royal Statistical Society Series B:
#' Statistical Methodology*, 50(2), 266--268. \doi{10.1111/j.2517-6161.1988.tb01725.x}
#' @seealso \code{\link{gamma2_distrib}}, \code{\link{exponential_distrib}}, \code{\link{chisq_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' gamma1_distrib()
#' gamma1_distrib(link_mu = inverse_link())
#' @export
gamma1_distrib <- function(link_mu = log_link(), link_phi = log_link()) {
  exact_arguments("gamma1_distrib")
  univariate_distrib("gamma1", list(mu = link_mu, phi = link_phi))
}

#' Gamma distrib (mean and variance)
#'
#' Builds a distrib for a gamma response, a positive real number, parameterized by its mean and variance.
#'
#' The probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, \sigma^2) = \frac{1}{\Gamma(s) (\sigma^2 / \mu)^s} y^{s - 1} e^{-\mu y / \sigma^2}, \quad y > 0}
#' Here \eqn{s = \mu^2 / \sigma^2} is the shape, \eqn{\sigma^2 / \mu} is the scale, and \eqn{\Gamma} is the gamma
#' function.
#' The parameter \eqn{\mu > 0} is the mean, and \eqn{\sigma^2 > 0} is the variance.
#' The mean is \eqn{\mu}, and the variance is \eqn{\sigma^2}.
#' This distrib is one of two parametrizations of the gamma law, with \code{\link{gamma1_distrib}}.
#' The default links are \code{\link{log_link}} for `mu` and \code{\link{log_link}} for `sigma2`.
#'
#' @param link_mu Link for the mean `mu` in \eqn{(0, \infty)}.
#' @param link_sigma2 Link for the variance `sigma2` in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{gamma1_distrib}}, \code{\link{exponential_distrib}}, \code{\link{chisq_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' gamma2_distrib()
#' gamma2_distrib(link_mu = inverse_link())
#' @export
gamma2_distrib <- function(link_mu = log_link(), link_sigma2 = log_link()) {
  exact_arguments("gamma2_distrib")
  univariate_distrib("gamma2", list(mu = link_mu, sigma2 = link_sigma2))
}

#' Gaussian distrib (mean and standard deviation)
#'
#' Builds a distrib for a Gaussian response, which can be any real number, parameterized by its mean and standard
#' deviation.
#'
#' The probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, \sigma) =
#'   \frac{1}{\sigma \sqrt{2 \pi}} \exp\biggl(-\frac{(y - \mu)^2}{2 \sigma^2}\biggr), \quad y \in (-\infty, \infty)}
#' where \eqn{\mu \in (-\infty, \infty)} is the mean and \eqn{\sigma > 0} is the standard deviation.
#' The mean is \eqn{\mu}, and the variance is \eqn{\sigma^2}.
#' This distrib is the standard deviation parametrization of the Gaussian law; \code{\link{gaussian2_distrib}} uses the
#' variance and \code{\link{gaussian3_distrib}} uses the precision.
#' The default links are \code{\link{identity_link}} for `mu` and \code{\link{log_link}} for `sigma`.
#'
#' @param link_mu Link for the mean `mu` in \eqn{(-\infty, \infty)}.
#' @param link_sigma Link for the standard deviation `sigma` in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{gaussian2_distrib}}, \code{\link{cauchy_distrib}}, \code{\link{enet_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' gaussian1_distrib()
#' gaussian1_distrib(link_sigma = softplus_link())
#' @export
gaussian1_distrib <- function(link_mu = identity_link(), link_sigma = log_link()) {
  exact_arguments("gaussian1_distrib")
  univariate_distrib("gaussian1", list(mu = link_mu, sigma = link_sigma))
}

#' Gaussian distrib (mean and variance)
#'
#' Builds a distrib for a Gaussian response, which can be any real number, parameterized by its mean and variance.
#'
#' The probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, v) =
#'   \frac{1}{\sqrt{2 \pi v}} \exp\biggl(-\frac{(y - \mu)^2}{2 v}\biggr), \quad y \in (-\infty, \infty)}
#' where \eqn{\mu \in (-\infty, \infty)} is the mean and \eqn{v > 0} is the variance.
#' The mean is \eqn{\mu}, and the variance is \eqn{v}.
#' This distrib is the variance parametrization of the Gaussian law; \code{\link{gaussian1_distrib}} uses the standard
#' deviation and \code{\link{gaussian3_distrib}} uses the precision.
#' The default links are \code{\link{identity_link}} for `mu` and \code{\link{log_link}} for `v`.
#'
#' @param link_mu Link for the mean `mu` in \eqn{(-\infty, \infty)}.
#' @param link_v Link for the variance `v` in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{gaussian1_distrib}}, \code{\link{cauchy_distrib}}, \code{\link{enet_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' gaussian2_distrib()
#' gaussian2_distrib(link_v = softplus_link())
#' @export
gaussian2_distrib <- function(link_mu = identity_link(), link_v = log_link()) {
  exact_arguments("gaussian2_distrib")
  univariate_distrib("gaussian2", list(mu = link_mu, v = link_v))
}

#' Gaussian distrib (mean and precision)
#'
#' Builds a distrib for a Gaussian response, which can be any real number, parameterized by its mean and precision.
#'
#' The probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, \tau) =
#'   \sqrt{\frac{\tau}{2 \pi}} \exp\biggl(-\frac{\tau (y - \mu)^2}{2}\biggr), \quad y \in (-\infty, \infty)}
#' where \eqn{\mu \in (-\infty, \infty)} is the mean and \eqn{\tau > 0} is the precision, which is the inverse of the
#' variance.
#' The mean is \eqn{\mu}, and the variance is \eqn{1 / \tau}.
#' This distrib is the precision parametrization of the Gaussian law; \code{\link{gaussian1_distrib}} uses the standard
#' deviation and \code{\link{gaussian2_distrib}} uses the variance.
#' The default links are \code{\link{identity_link}} for `mu` and \code{\link{log_link}} for `tau`.
#'
#' @param link_mu Link for the mean `mu` in \eqn{(-\infty, \infty)}.
#' @param link_tau Link for the precision `tau` (the inverse of the variance, in \eqn{(0, \infty)}).
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{gaussian1_distrib}}, \code{\link{gaussian2_distrib}}, \code{\link{cauchy_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' gaussian3_distrib()
#' gaussian3_distrib(link_tau = softplus_link())
#' @export
gaussian3_distrib <- function(link_mu = identity_link(), link_tau = log_link()) {
  exact_arguments("gaussian3_distrib")
  univariate_distrib("gaussian3", list(mu = link_mu, tau = link_tau))
}

#' Geometric distrib
#'
#' Builds a distrib for a geometric response, a non-negative whole number that counts the failures before the first
#' success.
#'
#' The probability that the response \eqn{Y} equals \eqn{y} is
#' \deqn{P(Y = y) = \frac{1}{1 + \mu} \biggl(\frac{\mu}{1 + \mu}\biggr)^y, \quad y \in \{0, 1, 2, \dots\}}
#' where \eqn{\mu > 0} is the mean.
#' The mean is \eqn{\mu}, and the variance is \eqn{\mu (1 + \mu)}.
#' The default link for `mu` is \code{\link{log_link}}.
#'
#' @param link_mu Link for the mean `mu` in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{negbin1_distrib}}, \code{\link{negbin2_distrib}}, \code{\link{fixed_distrib}},
#'   \code{\link{laplace_model}}, \code{\link{available_distribs}}
#' @examples
#' geometric_distrib()
#' geometric_distrib(link_mu = sqrt_link())
#' @export
geometric_distrib <- function(link_mu = log_link()) {
  exact_arguments("geometric_distrib")
  univariate_distrib("geometric", list(mu = link_mu))
}

#' Gumbel distrib
#'
#' Builds a distrib for a Gumbel (maximum) response, which can be any real number.
#'
#' With \eqn{z = (y - \mu) / \sigma}, the probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, \sigma) = \frac{1}{\sigma} \exp\bigl(-z - e^{-z}\bigr), \quad y \in (-\infty, \infty)}
#' The parameter \eqn{\mu \in (-\infty, \infty)} is the location, which is the mode.
#' The parameter \eqn{\sigma > 0} is the scale.
#' The mean is \eqn{\mu + \gamma \sigma}, and the variance is \eqn{\pi^2 \sigma^2 / 6}, where \eqn{\gamma} is Euler's
#' constant (about 0.5772).
#' The default links are \code{\link{identity_link}} for `mu` and \code{\link{log_link}} for `sigma`.
#'
#' @param link_mu Link for the location `mu` (the mode, in \eqn{(-\infty, \infty)}).
#' @param link_sigma Link for the scale `sigma` in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{logistic_distrib}}, \code{\link{gaussian1_distrib}}, \code{\link{fixed_distrib}},
#'   \code{\link{laplace_model}}, \code{\link{available_distribs}}
#' @examples
#' gumbel_distrib()
#' gumbel_distrib(link_sigma = softplus_link())
#' @export
gumbel_distrib <- function(link_mu = identity_link(), link_sigma = log_link()) {
  exact_arguments("gumbel_distrib")
  univariate_distrib("gumbel", list(mu = link_mu, sigma = link_sigma))
}

#' Inverse Gaussian distrib
#'
#' Builds a distrib for an inverse Gaussian response, a positive real number.
#'
#' The probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, \phi) =
#'   \frac{1}{\sqrt{2 \pi \phi y^3}} \exp\biggl(-\frac{(y - \mu)^2}{2 \phi \mu^2 y}\biggr), \quad y > 0}
#' The parameter \eqn{\mu > 0} is the mean, and \eqn{\phi > 0} is the dispersion.
#' The mean is \eqn{\mu}, and the variance is \eqn{\phi \mu^3}.
#' This distrib is the mean-dispersion parametrization of the inverse Gaussian exponential dispersion model (Tweedie,
#' 1957; Folks and Chhikara, 1978; Jørgensen, 1987).
#' The default links are \code{\link{log_link}} for `mu` and \code{\link{log_link}} for `phi`.
#'
#' @param link_mu Link for the mean `mu` in \eqn{(0, \infty)}.
#' @param link_phi Link for the dispersion `phi` (so the variance is \eqn{\phi \mu^3}, in \eqn{(0, \infty)}).
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' Tweedie, M. C. K. (1957). Statistical properties of inverse Gaussian distributions. I. *The Annals of Mathematical
#' Statistics*, 28(2), 362--377. \doi{10.1214/aoms/1177706964}
#'
#' Folks, J. L. and Chhikara, R. S. (1978). The inverse Gaussian distribution and its statistical application: a review.
#' *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 40(3), 263--289.
#' \doi{10.1111/j.2517-6161.1978.tb01039.x}
#'
#' Jørgensen, B. (1987). Exponential dispersion models. *Journal of the Royal Statistical Society Series B: Statistical
#' Methodology*, 49(2), 127--145. \doi{10.1111/j.2517-6161.1987.tb01685.x}
#' @seealso \code{\link{gamma1_distrib}}, \code{\link{gamma2_distrib}}, \code{\link{lognormal1_distrib}},
#'   \code{\link{lognormal2_distrib}}, \code{\link{laplace_model}}
#' @examples
#' invgauss_distrib()
#' invgauss_distrib(link_mu = inverse_sq_link())
#' @export
invgauss_distrib <- function(link_mu = log_link(), link_phi = log_link()) {
  exact_arguments("invgauss_distrib")
  univariate_distrib("invgauss", list(mu = link_mu, phi = link_phi))
}

#' Laplace distrib (location and scale)
#'
#' Builds a distrib for a Laplace (double exponential) response, which can be any real number, parameterized by its
#' location and scale.
#'
#' The probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, \sigma) =
#'   \frac{1}{2 \sigma} \exp\biggl(-\frac{|y - \mu|}{\sigma}\biggr), \quad y \in (-\infty, \infty)}
#' where \eqn{\mu \in (-\infty, \infty)} is the location (the mean and the median) and \eqn{\sigma > 0} is the scale.
#' The mean is \eqn{\mu}, and the variance is \eqn{2 \sigma^2}.
#' This distrib is one of two parametrizations of the Laplace law, with \code{\link{laplace2_distrib}}.
#' The default links are \code{\link{identity_link}} for `mu` and \code{\link{log_link}} for `sigma`.
#'
#' @param link_mu Link for the location `mu` (the mean and the median, in \eqn{(-\infty, \infty)}).
#' @param link_sigma Link for the scale `sigma` in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{laplace2_distrib}}, \code{\link{gaussian1_distrib}}, \code{\link{enet_distrib}},
#'   \code{\link{mcp_distrib}}, \code{\link{laplace_model}}
#' @examples
#' laplace1_distrib()
#' laplace1_distrib(link_sigma = softplus_link())
#' @export
laplace1_distrib <- function(link_mu = identity_link(), link_sigma = log_link()) {
  exact_arguments("laplace1_distrib")
  univariate_distrib("laplace1", list(mu = link_mu, sigma = link_sigma))
}

#' Laplace distrib (location and rate)
#'
#' Builds a distrib for a Laplace (double exponential) response, which can be any real number, parameterized by its
#' location and rate.
#'
#' The probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, \lambda) =
#'   \frac{\lambda}{2} \exp\bigl(-\lambda |y - \mu|\bigr), \quad y \in (-\infty, \infty)}
#' where \eqn{\mu \in (-\infty, \infty)} is the location (the mean and the median) and \eqn{\lambda > 0} is the rate,
#' which is the inverse of the scale.
#' The mean is \eqn{\mu}, and the variance is \eqn{2 / \lambda^2}.
#' This distrib is one of two parametrizations of the Laplace law, with \code{\link{laplace1_distrib}}.
#' The default links are \code{\link{identity_link}} for `mu` and \code{\link{log_link}} for `lambda`.
#'
#' @param link_mu Link for the location `mu` (the mean and the median, in \eqn{(-\infty, \infty)}).
#' @param link_lambda Link for the rate `lambda` (the inverse of the scale, in \eqn{(0, \infty)}).
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{laplace1_distrib}}, \code{\link{gaussian3_distrib}}, \code{\link{enet_distrib}},
#'   \code{\link{mcp_distrib}}, \code{\link{laplace_model}}
#' @examples
#' laplace2_distrib()
#' laplace2_distrib(link_lambda = softplus_link())
#' @export
laplace2_distrib <- function(link_mu = identity_link(), link_lambda = log_link()) {
  exact_arguments("laplace2_distrib")
  univariate_distrib("laplace2", list(mu = link_mu, lambda = link_lambda))
}

#' Logistic distrib
#'
#' Builds a distrib for a logistic response, which can be any real number.
#'
#' With \eqn{z = (y - \mu) / \sigma}, the probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, \sigma) = \frac{e^{-z}}{\sigma (1 + e^{-z})^2}, \quad y \in (-\infty, \infty)}
#' The parameter \eqn{\mu \in (-\infty, \infty)} is the location, which is the mean.
#' The parameter \eqn{\sigma > 0} is the scale.
#' The mean is \eqn{\mu}, and the variance is \eqn{\pi^2 \sigma^2 / 3}.
#' The default links are \code{\link{identity_link}} for `mu` and \code{\link{log_link}} for `sigma`.
#'
#' @param link_mu Link for the location `mu` (the mean, in \eqn{(-\infty, \infty)}).
#' @param link_sigma Link for the scale `sigma` in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{gaussian1_distrib}}, \code{\link{cauchy_distrib}}, \code{\link{gumbel_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' logistic_distrib()
#' logistic_distrib(link_sigma = softplus_link())
#' @export
logistic_distrib <- function(link_mu = identity_link(), link_sigma = log_link()) {
  exact_arguments("logistic_distrib")
  univariate_distrib("logistic", list(mu = link_mu, sigma = link_sigma))
}

#' Lognormal distrib (log-mean and log-variance)
#'
#' Builds a distrib for a lognormal response, a positive real number, parameterized by the mean and variance of its
#' logarithm.
#'
#' The probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, v) =
#'   \frac{1}{y \sqrt{2 \pi v}} \exp\biggl(-\frac{(\log y - \mu)^2}{2 v}\biggr), \quad y > 0}
#' where \eqn{\mu \in (-\infty, \infty)} is the mean of \eqn{\log Y} and \eqn{v > 0} is the variance of \eqn{\log Y}.
#' The mean is \eqn{e^{\mu + v / 2}}, and the variance is \eqn{e^{2 \mu + v} (e^v - 1)}.
#' This distrib is one of two parametrizations of the lognormal law, with \code{\link{lognormal2_distrib}}.
#' The default links are \code{\link{identity_link}} for `mu` and \code{\link{log_link}} for `v`.
#'
#' @param link_mu Link for the mean of the logarithm `mu` in \eqn{(-\infty, \infty)}.
#' @param link_v Link for the variance of the logarithm `v` in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{lognormal2_distrib}}, \code{\link{gamma1_distrib}}, \code{\link{gamma2_distrib}},
#'   \code{\link{invgauss_distrib}}, \code{\link{laplace_model}}
#' @examples
#' lognormal1_distrib()
#' lognormal1_distrib(link_v = softplus_link())
#' @export
lognormal1_distrib <- function(link_mu = identity_link(), link_v = log_link()) {
  exact_arguments("lognormal1_distrib")
  univariate_distrib("lognormal1", list(mu = link_mu, v = link_v))
}

#' Lognormal distrib (mean and variance)
#'
#' Builds a distrib for a lognormal response, a positive real number, parameterized by its mean and variance.
#'
#' With \eqn{s = \log(1 + v / m^2)} and \eqn{\mu = \log m - s / 2}, the probability density at a response \eqn{y} is
#' \deqn{f(y; m, v) =
#'   \frac{1}{y \sqrt{2 \pi s}} \exp\biggl(-\frac{(\log y - \mu)^2}{2 s}\biggr), \quad y > 0}
#' Here \eqn{m > 0} is the mean, \eqn{v > 0} is the variance, and \eqn{\mu} and \eqn{s} are the mean and variance of
#' \eqn{\log Y}.
#' The mean is \eqn{m}, and the variance is \eqn{v}.
#' This distrib is one of two parametrizations of the lognormal law, with \code{\link{lognormal1_distrib}}.
#' The default links are \code{\link{log_link}} for `m` and \code{\link{log_link}} for `v`.
#'
#' @param link_m Link for the mean `m` in \eqn{(0, \infty)}.
#' @param link_v Link for the variance `v` in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{lognormal1_distrib}}, \code{\link{gamma2_distrib}}, \code{\link{invgauss_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' lognormal2_distrib()
#' lognormal2_distrib(link_v = softplus_link())
#' @export
lognormal2_distrib <- function(link_m = log_link(), link_v = log_link()) {
  exact_arguments("lognormal2_distrib")
  univariate_distrib("lognormal2", list(m = link_m, v = link_v))
}

#' Properized MCP distrib
#'
#' Builds a distrib for a properized minimax concave penalty (MCP) response, which can be any real number.
#'
#' The negative logarithm of the density matches the minimax concave penalty (Zhang, 2010) up to distance
#' \eqn{k = \gamma \lambda} from \eqn{\mu}, and adds a Student t tail beyond \eqn{k} so that the density integrates to 1.
#' With \eqn{u = |y - \mu|} and knot \eqn{k = \gamma \lambda}, the probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, \lambda, \gamma, s, \nu) = \frac{1}{Z} \exp(-q(u)), \quad y \in (-\infty, \infty)}
#' where \eqn{q(u) = \lambda u - u^2 / (2 \gamma)} for \eqn{u \le k}, and
#' \deqn{q(u) = \frac{\gamma \lambda^2}{2} + \frac{\nu + 1}{2} \log\biggl(1 + \frac{(u - k)^2}{\nu s^2}\biggr)}
#' for \eqn{u > k}.
#' The normalizing constant is
#' \deqn{Z = 2 \biggl(\sqrt{2 \gamma} F\biggl(\lambda \sqrt{\gamma / 2}\biggr) + e^{-\gamma \lambda^2 / 2} T\biggr)}
#' where \eqn{F(x) = e^{-x^2} \int_0^x e^{t^2} \, dt} is Dawson's integral,
#' \eqn{T = \frac{s}{2} \sqrt{\pi \nu} \, \Gamma(\nu / 2) / \Gamma((\nu + 1) / 2)}, and \eqn{\Gamma} is the gamma
#' function.
#' The parameter \eqn{\mu \in (-\infty, \infty)} is the location, which is the mode and the median.
#' The parameter \eqn{\lambda > 0} is the rate, which is the slope of the penalty at \eqn{\mu}.
#' The parameter \eqn{\gamma > 0} is the concavity parameter: on \eqn{(0, k)} with knot \eqn{k = \gamma \lambda}, the
#' penalty has curvature \eqn{q''(u) = -1 / \gamma} and its slope falls linearly from \eqn{\lambda} at \eqn{u = 0} to
#' \eqn{0} at \eqn{u = k}.
#' The parameter \eqn{s > 0} (`tail_scale`) is the scale of the Student t tail beyond \eqn{\gamma \lambda}, and
#' \eqn{\nu > 0} (`tail_df`) is the degrees of freedom of the tail.
#' The mean is \eqn{\mu} for \eqn{\nu > 1} and does not exist for \eqn{\nu \le 1};
#' the variance is finite for \eqn{\nu > 2}, is infinite for \eqn{1 < \nu \le 2}, and does not exist for \eqn{\nu \le 1}.
#' The default links are \code{\link{identity_link}} for `mu` and \code{\link{log_link}} for `lambda`, `gamma`,
#' `tail_scale`, and `tail_df`.
#'
#' @param link_mu Link for the location `mu` (the mode and the median, in \eqn{(-\infty, \infty)}).
#' @param link_lambda Link for the rate `lambda` (the slope of the penalty at the location, in \eqn{(0, \infty)}).
#' @param link_gamma Link for the concavity `gamma` (with knot at \eqn{\gamma \lambda}, in \eqn{(0, \infty)}).
#' @param link_tail_scale Link for the scale `tail_scale` of the Student t tail beyond \eqn{\gamma \lambda} in
#'   \eqn{(0, \infty)}.
#' @param link_tail_df Link for the degrees of freedom `tail_df` of the tail in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' Zhang, C.-H. (2010). Nearly unbiased variable selection under minimax concave penalty. *The Annals of Statistics*,
#' 38(2), 894--942. \doi{10.1214/09-aos729}
#' @seealso \code{\link{laplace1_distrib}}, \code{\link{laplace2_distrib}}, \code{\link{enet_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' mcp_distrib()
#' mcp_distrib(link_gamma = softplus_link())
#' @export
mcp_distrib <- function(
    link_mu = identity_link(),
    link_lambda = log_link(),
    link_gamma = log_link(),
    link_tail_scale = log_link(),
    link_tail_df = log_link()) {
  exact_arguments("mcp_distrib")
  univariate_distrib(
    "mcp",
    list(mu = link_mu, lambda = link_lambda, gamma = link_gamma, tail_scale = link_tail_scale, tail_df = link_tail_df)
  )
}

#' Negative binomial distrib (linear variance)
#'
#' Builds a distrib for a negative binomial response, a non-negative whole number, with variance linear in the mean.
#'
#' With shape \eqn{r = \mu / \theta}, the probability that the response \eqn{Y} equals \eqn{y} is
#' \deqn{P(Y = y) = \frac{\Gamma(y + r)}{\Gamma(r) \, y!} \biggl(\frac{1}{1 + \theta}\biggr)^r
#'   \biggl(\frac{\theta}{1 + \theta}\biggr)^y, \quad y \in \{0, 1, 2, \dots\}}
#' where \eqn{\Gamma} is the gamma function.
#' The parameter \eqn{\mu > 0} is the mean, and \eqn{\theta > 0} is the dispersion.
#' The limit as \eqn{\theta} approaches 0 is the Poisson distribution.
#' The mean is \eqn{\mu}, and the variance is \eqn{\mu (1 + \theta)}.
#' This distrib is the linear-variance parametrization of the negative binomial regression model (Cameron and Trivedi,
#' 1986; Lawless, 1987), and is one of two parametrizations of the negative binomial law, with
#' \code{\link{negbin2_distrib}}.
#' The default links are \code{\link{log_link}} for `mu` and \code{\link{log_link}} for `theta`.
#'
#' @param link_mu Link for the mean `mu` in \eqn{(0, \infty)}.
#' @param link_theta Link for the dispersion `theta` (so the variance is \eqn{\mu (1 + \theta)}, in \eqn{(0, \infty)}).
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' Cameron, A. C. and Trivedi, P. K. (1986). Econometric models based on count data. Comparisons and applications of some
#' estimators and tests. *Journal of Applied Econometrics*, 1(1), 29--53. \doi{10.1002/jae.3950010104}
#'
#' Lawless, J. F. (1987). Negative binomial and mixed Poisson regression. *Canadian Journal of Statistics*, 15(3),
#' 209--225. \doi{10.2307/3314912}
#' @seealso \code{\link{negbin2_distrib}}, \code{\link{geometric_distrib}}, \code{\link{fixed_distrib}},
#'   \code{\link{laplace_model}}, \code{\link{available_distribs}}
#' @examples
#' negbin1_distrib()
#' negbin1_distrib(link_theta = softplus_link())
#' @export
negbin1_distrib <- function(link_mu = log_link(), link_theta = log_link()) {
  exact_arguments("negbin1_distrib")
  univariate_distrib("negbin1", list(mu = link_mu, theta = link_theta))
}

#' Negative binomial distrib (quadratic variance)
#'
#' Builds a distrib for a negative binomial response, a non-negative whole number, with variance quadratic in the mean.
#'
#' The probability that the response \eqn{Y} equals \eqn{y} is
#' \deqn{P(Y = y) = \frac{\Gamma(y + \theta)}{\Gamma(\theta) \, y!} \biggl(\frac{\theta}{\theta + \mu}\biggr)^\theta
#'   \biggl(\frac{\mu}{\theta + \mu}\biggr)^y, \quad y \in \{0, 1, 2, \dots\}}
#' where \eqn{\Gamma} is the gamma function.
#' The parameter \eqn{\mu > 0} is the mean, and \eqn{\theta > 0} is the dispersion.
#' The limit as \eqn{\theta} grows without bound is the Poisson distribution.
#' The mean is \eqn{\mu}, and the variance is \eqn{\mu + \mu^2 / \theta}.
#' This distrib is the quadratic-variance parametrization of the negative binomial regression model (Cameron and Trivedi,
#' 1986; Lawless, 1987), and is one of two parametrizations of the negative binomial law, with
#' \code{\link{negbin1_distrib}}.
#' The default links are \code{\link{log_link}} for `mu` and \code{\link{log_link}} for `theta`.
#'
#' @param link_mu Link for the mean `mu` in \eqn{(0, \infty)}.
#' @param link_theta Link for the dispersion `theta` (so the variance is \eqn{\mu + \mu^2 / \theta}, in
#'   \eqn{(0, \infty)}).
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' Cameron, A. C. and Trivedi, P. K. (1986). Econometric models based on count data. Comparisons and applications of some
#' estimators and tests. *Journal of Applied Econometrics*, 1(1), 29--53. \doi{10.1002/jae.3950010104}
#'
#' Lawless, J. F. (1987). Negative binomial and mixed Poisson regression. *Canadian Journal of Statistics*, 15(3),
#' 209--225. \doi{10.2307/3314912}
#' @seealso \code{\link{negbin1_distrib}}, \code{\link{geometric_distrib}}, \code{\link{fixed_distrib}},
#'   \code{\link{laplace_model}}, \code{\link{available_distribs}}
#' @examples
#' negbin2_distrib()
#' negbin2_distrib(link_theta = softplus_link())
#' @export
negbin2_distrib <- function(link_mu = log_link(), link_theta = log_link()) {
  exact_arguments("negbin2_distrib")
  univariate_distrib("negbin2", list(mu = link_mu, theta = link_theta))
}

#' Poisson-inverse Gaussian distrib
#'
#' Builds a distrib for a Poisson-inverse Gaussian response, a non-negative whole number.
#'
#' With \eqn{s = \sqrt{\mu^2 + \alpha^2}}, the probability that the response \eqn{Y} equals \eqn{y} is
#' \deqn{P(Y = y) = \sqrt{\frac{2 \alpha}{\pi}} \, e^{s - \mu} \biggl(\frac{\mu \alpha}{\mu + s}\biggr)^y
#'   \frac{K_{y - 1/2}(\alpha)}{y!}, \quad y \in \{0, 1, 2, \dots\}}
#' where \eqn{K_{y - 1/2}} is the modified Bessel function of the second kind of order \eqn{y - 1/2}.
#' The parameter \eqn{\mu > 0} is the mean.
#' The parameter \eqn{\alpha > 0} is the shape, and the limit as \eqn{\alpha} grows without bound at fixed \eqn{\mu} is
#' \code{\link{poisson_distrib}}.
#' This distrib is the mixture of a Poisson variable with mean \eqn{\mu Z} and an inverse Gaussian variable \eqn{Z} with
#' mean 1 and variance \eqn{1 / (s - \mu)} (Holla, 1967; Willmot, 1987), in the orthogonal parametrization of Heller,
#' Couturier and Heritier (2019).
#' The mean is \eqn{\mu}, and the variance is \eqn{\mu + \mu^2 / (s - \mu)}.
#' The default links are \code{\link{log_link}} for `mu` and \code{\link{log_link}} for `alpha`.
#'
#' @param link_mu Link for the mean `mu` in \eqn{(0, \infty)}.
#' @param link_alpha Link for the shape `alpha` in \eqn{(0, \infty)} (as `alpha` grows without bound at fixed `mu`, the
#'   distrib approaches \code{\link{poisson_distrib}}).
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' Holla, M. S. (1967). On a Poisson-inverse Gaussian distribution. *Metrika*, 11(1), 115--121. \doi{10.1007/bf02613581}
#'
#' Willmot, G. E. (1987). The Poisson-inverse Gaussian distribution as an alternative to the negative binomial.
#' *Scandinavian Actuarial Journal*, 1987(3-4), 113--127. \doi{10.1080/03461238.1987.10413823}
#'
#' Heller, G. Z., Couturier, D. and Heritier, S. R. (2019). Beyond mean modelling: Bias due to misspecification of
#' dispersion in Poisson-inverse Gaussian regression. *Biometrical Journal*, 61(2), 333--342.
#' \doi{10.1002/bimj.201700218}
#' @seealso \code{\link{poisson_distrib}}, \code{\link{negbin1_distrib}}, \code{\link{negbin2_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' pig_distrib()
#' pig_distrib(link_alpha = softplus_link())
#' @export
pig_distrib <- function(link_mu = log_link(), link_alpha = log_link()) {
  exact_arguments("pig_distrib")
  univariate_distrib("pig", list(mu = link_mu, alpha = link_alpha))
}

#' Poisson distrib
#'
#' Builds a distrib for a Poisson response, a non-negative whole number.
#'
#' The probability that the response \eqn{Y} equals \eqn{y} is
#' \deqn{P(Y = y) = \frac{\mu^y e^{-\mu}}{y!}, \quad y \in \{0, 1, 2, \dots\}}
#' where \eqn{\mu > 0} is the mean.
#' The mean is \eqn{\mu}, and the variance is \eqn{\mu}.
#' The default link for `mu` is \code{\link{log_link}}.
#'
#' @param link_mu Link for the mean `mu` in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{negbin1_distrib}}, \code{\link{negbin2_distrib}}, \code{\link{pig_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' poisson_distrib()
#' poisson_distrib(link_mu = sqrt_link())
#' @export
poisson_distrib <- function(link_mu = log_link()) {
  exact_arguments("poisson_distrib")
  univariate_distrib("poisson", list(mu = link_mu))
}

#' Power exponential distrib
#'
#' Builds a distrib for a power exponential response, which can be any real number.
#'
#' With \eqn{c(p) = \sqrt{\Gamma(1 / p) / \Gamma(3 / p)}}, \eqn{s = \sigma c(p)}, and \eqn{z = (y - \mu) / s}, the
#' probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, \sigma, p) = \frac{p}{2 s \Gamma(1 / p)} \exp\bigl(-|z|^p\bigr), \quad y \in (-\infty, \infty)}
#' where \eqn{\Gamma} is the gamma function.
#' The parameter \eqn{\mu \in (-\infty, \infty)} is the location, which is both the mean and the median.
#' The parameter \eqn{\sigma > 0} is the standard deviation.
#' The parameter \eqn{p > 0} is the shape, which is the exponent in \eqn{\exp(-|z|^p)}.
#' At \eqn{p = 2}, this distrib is \code{\link{gaussian1_distrib}} with standard deviation \eqn{\sigma}.
#' At \eqn{p = 1}, it is \code{\link{laplace1_distrib}} with scale \eqn{\sigma / \sqrt{2}}.
#' As \eqn{p} grows without bound, it approaches the uniform distribution on
#' \eqn{[\mu - \sigma \sqrt{3}, \mu + \sigma \sqrt{3}]}.
#' The mean is \eqn{\mu}, and the variance is \eqn{\sigma^2}.
#' This distrib reparametrizes the exponential power (generalized normal) distribution (Subbotin, 1923; Nadarajah, 2005)
#' by its mean \eqn{\mu}, standard deviation \eqn{\sigma}, and shape \eqn{p}.
#' The default links are \code{\link{identity_link}} for `mu`, \code{\link{log_link}} for `sigma`, and
#' \code{\link{log_link}} for `p`.
#'
#' @param link_mu Link for the location `mu` (the mean and the median, in \eqn{(-\infty, \infty)}).
#' @param link_sigma Link for the standard deviation `sigma` in \eqn{(0, \infty)}.
#' @param link_p Link for the shape `p` (the exponent in \eqn{\exp(-|z|^p)}, in \eqn{(0, \infty)}).
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' Subbotin, M. T. (1923). On the law of frequency of error. *Matematicheskii Sbornik*, 31(2), 296--301.
#'
#' Nadarajah, S. (2005). A generalized normal distribution. *Journal of Applied Statistics*, 32(7), 685--694.
#' \doi{10.1080/02664760500079464}
#' @seealso \code{\link{gaussian1_distrib}}, \code{\link{laplace1_distrib}}, \code{\link{pseudohuber_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' powerexp_distrib()
#' powerexp_distrib(link_p = bounded_link(lower = 1))
#' @export
powerexp_distrib <- function(link_mu = identity_link(), link_sigma = log_link(), link_p = log_link()) {
  exact_arguments("powerexp_distrib")
  univariate_distrib("powerexp", list(mu = link_mu, sigma = link_sigma, p = link_p))
}

#' Pseudo-Huber distrib
#'
#' Builds a distrib for a pseudo-Huber response, which can be any real number.
#'
#' With \eqn{z = (y - \mu) / \sigma}, \eqn{x = \sqrt{\nu}}, and \eqn{R(\nu) = x K_2(x) / K_1(x)}, the probability
#' density at a response \eqn{y} is
#' \deqn{f(y; \mu, \sigma, \nu) =
#'   \frac{\sqrt{R(\nu)}}{2 \sigma x K_1(x)} \exp\biggl(-\sqrt{\nu + R(\nu) z^2}\biggr), \quad y \in (-\infty, \infty)}
#' where \eqn{K_1} and \eqn{K_2} are the modified Bessel functions of the second kind of orders 1 and 2.
#' The parameter \eqn{\mu \in (-\infty, \infty)} is the location, which is both the mean and the median.
#' The parameter \eqn{\sigma > 0} is the standard deviation.
#' The parameter \eqn{\nu > 0} is the shape.
#' As \eqn{\nu} approaches 0, the distrib approaches \code{\link{laplace1_distrib}} with location \eqn{\mu} and scale
#' \eqn{\sigma / \sqrt{2}}.
#' As \eqn{\nu} grows without bound, it approaches \code{\link{gaussian1_distrib}} with mean \eqn{\mu} and standard
#' deviation \eqn{\sigma}.
#' The mean is \eqn{\mu}, and the variance is \eqn{\sigma^2}.
#' This distrib is the symmetric hyperbolic distribution (Barndorff-Nielsen, 1977) parameterized by its mean \eqn{\mu},
#' standard deviation \eqn{\sigma}, and shape \eqn{\nu}; its negative log-density is a smooth approximation to the
#' Huber loss (Huber, 1964).
#' The default links are \code{\link{identity_link}} for `mu`, \code{\link{log_link}} for `sigma`, and
#' \code{\link{log_link}} for `nu`.
#'
#' @param link_mu Link for the location `mu` (the mean and the median, in \eqn{(-\infty, \infty)}).
#' @param link_sigma Link for the standard deviation `sigma` in \eqn{(0, \infty)}.
#' @param link_nu Link for the shape `nu` in \eqn{(0, \infty)} (the distrib approaches Laplace with scale
#'   \eqn{\sigma / \sqrt{2}} as `nu` approaches 0 and Gaussian with standard deviation \eqn{\sigma} as `nu` grows).
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' Barndorff-Nielsen, O. (1977). Exponentially decreasing distributions for the logarithm of particle size. *Proceedings
#' of the Royal Society of London. A. Mathematical and Physical Sciences*, 353(1674), 401--419.
#' \doi{10.1098/rspa.1977.0041}
#'
#' Huber, P. J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics*, 35(1),
#' 73--101. \doi{10.1214/aoms/1177703732}
#' @seealso \code{\link{gaussian1_distrib}}, \code{\link{laplace1_distrib}}, \code{\link{powerexp_distrib}},
#'   \code{\link{student_t2_distrib}}, \code{\link{laplace_model}}
#' @examples
#' pseudohuber_distrib()
#' pseudohuber_distrib(link_nu = softplus_link())
#' @export
pseudohuber_distrib <- function(link_mu = identity_link(), link_sigma = log_link(), link_nu = log_link()) {
  exact_arguments("pseudohuber_distrib")
  univariate_distrib("pseudohuber", list(mu = link_mu, sigma = link_sigma, nu = link_nu))
}

#' Properized SCAD distrib
#'
#' Builds a distrib for a properized smoothly clipped absolute deviation (SCAD) response, which can be any real number.
#'
#' The negative logarithm of the density matches the SCAD penalty (Fan and Li, 2001) up to distance \eqn{k = a \lambda}
#' from \eqn{\mu}, and adds a Student t tail beyond \eqn{k} so that the density integrates to 1.
#' With \eqn{u = |y - \mu|}, \eqn{c = a - 1}, and second knot \eqn{k = a \lambda}, the probability density at a
#' response \eqn{y} is
#' \deqn{f(y; \mu, \lambda, a, s, \nu) = \frac{1}{Z} \exp(-q(u)), \quad y \in (-\infty, \infty)}
#' where \eqn{q(u) = \lambda u} for \eqn{u \le \lambda}, \eqn{q(u) = \lambda u - (u - \lambda)^2 / (2 c)} for
#' \eqn{\lambda < u \le k}, and
#' \deqn{q(u) = \frac{(a + 1) \lambda^2}{2} + \frac{\nu + 1}{2} \log\biggl(1 + \frac{(u - k)^2}{\nu s^2}\biggr)}
#' for \eqn{u > k}.
#' The normalizing constant is
#' \deqn{Z = 2 \biggl(\frac{1 - e^{-\lambda^2}}{\lambda} + e^{-\lambda^2} \sqrt{2 c} \,
#'   F\biggl(\lambda \sqrt{c / 2}\biggr) + e^{-(a + 1) \lambda^2 / 2} T\biggr)}
#' where \eqn{F(x) = e^{-x^2} \int_0^x e^{t^2} \, dt} is Dawson's integral,
#' \eqn{T = \frac{s}{2} \sqrt{\pi \nu} \, \Gamma(\nu / 2) / \Gamma((\nu + 1) / 2)}, and \eqn{\Gamma} is the gamma
#' function.
#' The parameter \eqn{\mu \in (-\infty, \infty)} is the location, which is the mode and the median.
#' The parameter \eqn{\lambda > 0} is the rate, which is the slope of the penalty at \eqn{\mu}.
#' The parameter \eqn{a > 1} is the shape: on \eqn{(\lambda, a \lambda)}, the penalty has curvature
#' \eqn{q''(u) = -1 / (a - 1)} and its slope falls linearly from \eqn{\lambda} at \eqn{u = \lambda} to \eqn{0} at the
#' second knot \eqn{k = a \lambda}.
#' The parameter \eqn{s > 0} (`tail_scale`) is the scale of the Student t tail beyond \eqn{a \lambda}, and
#' \eqn{\nu > 0} (`tail_df`) is the degrees of freedom of the tail.
#' The mean is \eqn{\mu} for \eqn{\nu > 1} and does not exist for \eqn{\nu \le 1};
#' the variance is finite for \eqn{\nu > 2}, is infinite for \eqn{1 < \nu \le 2}, and does not exist for \eqn{\nu \le 1}.
#' The default links are \code{\link{identity_link}} for `mu`, \code{\link{bounded_link}} with lower bound 1 for `a`,
#' and \code{\link{log_link}} for `lambda`, `tail_scale`, and `tail_df`.
#'
#' @param link_mu Link for the location `mu` (the mode and the median, in \eqn{(-\infty, \infty)}).
#' @param link_lambda Link for the rate `lambda` (the slope of the penalty at the location, in \eqn{(0, \infty)}).
#' @param link_a Link for the shape `a` (placing the second knot at \eqn{a \lambda}, in \eqn{(1, \infty)}).
#' @param link_tail_scale Link for the scale `tail_scale` of the Student t tail beyond \eqn{a \lambda} in
#'   \eqn{(0, \infty)}.
#' @param link_tail_df Link for the degrees of freedom `tail_df` of the tail in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' Fan, J. and Li, R. (2001). Variable selection via nonconcave penalized likelihood and its oracle properties. *Journal
#' of the American Statistical Association*, 96(456), 1348--1360. \doi{10.1198/016214501753382273}
#' @seealso \code{\link{mcp_distrib}}, \code{\link{laplace1_distrib}}, \code{\link{laplace2_distrib}},
#'   \code{\link{enet_distrib}}, \code{\link{laplace_model}}
#' @examples
#' scad_distrib()
#' scad_distrib(link_tail_df = bounded_link(lower = 1))
#' @export
scad_distrib <- function(
    link_mu = identity_link(),
    link_lambda = log_link(),
    link_a = bounded_link(lower = 1),
    link_tail_scale = log_link(),
    link_tail_df = log_link()) {
  exact_arguments("scad_distrib")
  univariate_distrib(
    "scad",
    list(mu = link_mu, lambda = link_lambda, a = link_a, tail_scale = link_tail_scale, tail_df = link_tail_df)
  )
}

#' Skew normal distrib
#'
#' Builds a distrib for a skew normal response, which can be any real number, in its centred parametrization.
#'
#' With \eqn{c = \mathrm{sign}(\gamma) (2 |\gamma| / (4 - \pi))^{1/3}}, \eqn{\xi = \mu - \sigma c},
#' \eqn{\omega = \sigma \sqrt{1 + c^2}}, \eqn{t = (y - \xi) / \omega}, \eqn{b = \sqrt{2 / \pi}},
#' \eqn{\kappa = \pi / 2 - 1}, and \eqn{\alpha = c / (b \sqrt{1 - \kappa c^2})}, the probability density at a
#' response \eqn{y} is
#' \deqn{f(y; \mu, \sigma, \gamma) = \frac{2}{\omega} \phi(t) \Phi(\alpha t), \quad y \in (-\infty, \infty)}
#' Here \eqn{\phi} and \eqn{\Phi} are the density and cumulative distribution function of the standard Gaussian
#' distribution.
#' The parameter \eqn{\mu \in (-\infty, \infty)} is the mean.
#' The parameter \eqn{\sigma > 0} is the standard deviation.
#' The parameter \eqn{\gamma \in (-g, g)} is the skewness, where \eqn{g = \sqrt{2} (4 - \pi) / (\pi - 2)^{3/2}} (about
#' 0.9953) is the bound on \eqn{|\gamma|}.
#' The mean is \eqn{\mu}, and the variance is \eqn{\sigma^2}.
#' This distrib uses the centred parametrization of the skew normal distribution (Azzalini, 1985; Azzalini, 2005).
#' The default links are \code{\link{identity_link}} for `mu`, \code{\link{log_link}} for `sigma`, and
#' \code{\link{bounded_link}} on \eqn{(-g, g)} for `gamma`.
#'
#' @param link_mu Link for the mean `mu` in \eqn{(-\infty, \infty)}.
#' @param link_sigma Link for the standard deviation `sigma` in \eqn{(0, \infty)}.
#' @param link_gamma Link for the skewness `gamma` in \eqn{(-g, g)}, where `skewnormal_gamma_bound` is
#'   \eqn{g = \sqrt{2} (4 - \pi) / (\pi - 2)^{3/2}} (about 0.9953).
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' Azzalini, A. (1985). A class of distributions which includes the normal ones. *Scandinavian Journal of Statistics*,
#' 12(2), 171--178.
#'
#' Azzalini, A. (2005). The skew-normal distribution and related multivariate families. *Scandinavian Journal of
#' Statistics*, 32(2), 159--188. \doi{10.1111/j.1467-9469.2005.00426.x}
#' @seealso \code{\link{gaussian1_distrib}}, \code{\link{skewt_distrib}}, \code{\link{fixed_distrib}},
#'   \code{\link{laplace_model}}, \code{\link{available_distribs}}
#' @examples
#' skewnormal_distrib()
#' skewnormal_distrib(link_sigma = softplus_link())
#' @export
skewnormal_distrib <- function(
    link_mu = identity_link(),
    link_sigma = log_link(),
    link_gamma = bounded_link(lower = -skewnormal_gamma_bound, upper = skewnormal_gamma_bound)) {
  exact_arguments("skewnormal_distrib")
  univariate_distrib("skewnormal", list(mu = link_mu, sigma = link_sigma, gamma = link_gamma))
}

#' Skew t distrib
#'
#' Builds a distrib for Azzalini's skew t response, which can be any real number, in the direct parametrization.
#'
#' With \eqn{z = (y - \mu) / \sigma} and \eqn{w = \alpha z \sqrt{(\nu + 1) / (\nu + z^2)}}, the probability density
#' at a response \eqn{y} is
#' \deqn{f(y; \mu, \sigma, \alpha, \nu) = \frac{2}{\sigma} t_\nu(z) T_{\nu + 1}(w), \quad y \in (-\infty, \infty)}
#' Here \eqn{t_\nu} is the standard Student t density with \eqn{\nu} degrees of freedom, and \eqn{T_{\nu + 1}} is the
#' standard Student t cumulative distribution function with \eqn{\nu + 1} degrees of freedom.
#' The parameter \eqn{\mu \in (-\infty, \infty)} is the location.
#' The parameter \eqn{\sigma > 0} is the scale, not the standard deviation.
#' The parameter \eqn{\alpha \in (-\infty, \infty)} is the shape, where \eqn{\alpha = 0} gives
#' \code{\link{student_t1_distrib}}.
#' The parameter \eqn{\nu > 0} is the degrees of freedom.
#' With \eqn{\delta = \alpha / \sqrt{1 + \alpha^2}},
#' \eqn{b = \sqrt{\nu / \pi} \, \Gamma((\nu - 1) / 2) / \Gamma(\nu / 2)}, and \eqn{\Gamma} the gamma function, the mean
#' is \eqn{\mu + \sigma b \delta} for \eqn{\nu > 1} and does not exist for \eqn{\nu \le 1}.
#' The variance is \eqn{\sigma^2 (\nu / (\nu - 2) - b^2 \delta^2)} for \eqn{\nu > 2}, is infinite for
#' \eqn{1 < \nu \le 2}, and does not exist for \eqn{\nu \le 1}.
#' This distrib uses the direct parametrization of Azzalini's skew t distribution (Azzalini and Capitanio, 2003).
#' The default links are \code{\link{identity_link}} for `mu`, \code{\link{log_link}} for `sigma`,
#' \code{\link{identity_link}} for `alpha`, and \code{\link{log_link}} for `nu`.
#'
#' @param link_mu Link for the location `mu` in \eqn{(-\infty, \infty)}.
#' @param link_sigma Link for the scale `sigma` (not the standard deviation, in \eqn{(0, \infty)}).
#' @param link_alpha Link for the shape `alpha` (where 0 gives \code{\link{student_t1_distrib}}, in
#'   \eqn{(-\infty, \infty)}).
#' @param link_nu Link for the degrees of freedom `nu` in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' Azzalini, A. and Capitanio, A. (2003). Distributions generated by perturbation of symmetry with emphasis on a
#' multivariate skew t-distribution. *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 65(2),
#' 367--389. \doi{10.1111/1467-9868.00391}
#' @seealso \code{\link{student_t1_distrib}}, \code{\link{student_t2_distrib}}, \code{\link{skewnormal_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' skewt_distrib()
#' skewt_distrib(link_nu = bounded_link(lower = 2))
#' @export
skewt_distrib <- function(
    link_mu = identity_link(),
    link_sigma = log_link(),
    link_alpha = identity_link(),
    link_nu = log_link()) {
  exact_arguments("skewt_distrib")
  univariate_distrib("skewt", list(mu = link_mu, sigma = link_sigma, alpha = link_alpha, nu = link_nu))
}

#' Student t distrib (location and scale)
#'
#' Builds a distrib for a Student t response, which can be any real number, parameterized by its location, scale, and
#' degrees of freedom.
#'
#' The probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, \sigma, \nu) =
#'   \frac{\Gamma((\nu + 1) / 2)}{\sigma \sqrt{\nu \pi} \, \Gamma(\nu / 2)}
#'   \biggl(1 + \frac{(y - \mu)^2}{\nu \sigma^2}\biggr)^{-(\nu + 1)/2}, \quad y \in (-\infty, \infty)}
#' where \eqn{\Gamma} is the gamma function.
#' The parameter \eqn{\mu \in (-\infty, \infty)} is the location, which is the median.
#' The parameter \eqn{\sigma > 0} is the scale, not the standard deviation.
#' The parameter \eqn{\nu > 0} is the degrees of freedom.
#' The mean is \eqn{\mu} for \eqn{\nu > 1} and does not exist for \eqn{\nu \le 1}.
#' The variance is \eqn{\sigma^2 \nu / (\nu - 2)} for \eqn{\nu > 2}, is infinite for \eqn{1 < \nu \le 2}, and does not
#' exist for \eqn{\nu \le 1}.
#' This distrib is the location-scale Student t regression model (Lange, Little and Taylor, 1989), and is one of two
#' parametrizations of the Student t law, with \code{\link{student_t2_distrib}}.
#' The default links are \code{\link{identity_link}} for `mu`, \code{\link{log_link}} for `sigma`, and
#' \code{\link{log_link}} for `nu`.
#'
#' @param link_mu Link for the location `mu` (the median, in \eqn{(-\infty, \infty)}).
#' @param link_sigma Link for the scale `sigma` (not the standard deviation, in \eqn{(0, \infty)}).
#' @param link_nu Link for the degrees of freedom `nu` in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' Lange, K. L., Little, R. J. A. and Taylor, J. M. G. (1989). Robust statistical modeling using the t distribution.
#' *Journal of the American Statistical Association*, 84(408), 881--896. \doi{10.1080/01621459.1989.10478852}
#' @seealso \code{\link{student_t2_distrib}}, \code{\link{skewt_distrib}}, \code{\link{cauchy_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' student_t1_distrib()
#' student_t1_distrib(link_nu = bounded_link(lower = 2))
#' @export
student_t1_distrib <- function(link_mu = identity_link(), link_sigma = log_link(), link_nu = log_link()) {
  exact_arguments("student_t1_distrib")
  univariate_distrib("student_t1", list(mu = link_mu, sigma = link_sigma, nu = link_nu))
}

#' Student t distrib (mean and standard deviation)
#'
#' Builds a distrib for a Student t response, which can be any real number, parameterized by its mean, standard
#' deviation, and degrees of freedom.
#'
#' With scale \eqn{s = \sigma \sqrt{(\nu - 2) / \nu}}, the probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, \sigma, \nu) =
#'   \frac{\Gamma((\nu + 1) / 2)}{s \sqrt{\nu \pi} \, \Gamma(\nu / 2)}
#'   \biggl(1 + \frac{(y - \mu)^2}{\nu s^2}\biggr)^{-(\nu + 1)/2}, \quad y \in (-\infty, \infty)}
#' where \eqn{\Gamma} is the gamma function.
#' The parameter \eqn{\mu \in (-\infty, \infty)} is the mean.
#' The parameter \eqn{\sigma > 0} is the standard deviation.
#' The parameter \eqn{\nu > 2} is the degrees of freedom.
#' The mean is \eqn{\mu}, and the variance is \eqn{\sigma^2}.
#' This distrib is one of two parametrizations of the Student t law, with \code{\link{student_t1_distrib}}.
#' The default links are \code{\link{identity_link}} for `mu`, \code{\link{log_link}} for `sigma`, and
#' \code{\link{bounded_link}} with lower bound 2 for `nu`.
#'
#' @param link_mu Link for the mean `mu` in \eqn{(-\infty, \infty)}.
#' @param link_sigma Link for the standard deviation `sigma` in \eqn{(0, \infty)}.
#' @param link_nu Link for the degrees of freedom `nu` in \eqn{(2, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @seealso \code{\link{student_t1_distrib}}, \code{\link{skewt_distrib}}, \code{\link{gaussian1_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' student_t2_distrib()
#' student_t2_distrib(link_sigma = softplus_link())
#' @export
student_t2_distrib <- function(
    link_mu = identity_link(),
    link_sigma = log_link(),
    link_nu = bounded_link(lower = 2)) {
  exact_arguments("student_t2_distrib")
  univariate_distrib("student_t2", list(mu = link_mu, sigma = link_sigma, nu = link_nu))
}

#' von Mises distrib
#'
#' Builds a distrib for a von Mises response, an angle on the circle represented in \eqn{[-\pi, \pi]}.
#'
#' Let \eqn{z = y - \mu} be wrapped into \eqn{(-\pi, \pi]}.
#' Let the concentration \eqn{\kappa > 0} satisfy \eqn{I_1(\kappa) / I_0(\kappa) = \exp(-s^2 / 2)}, so that \eqn{s^2}
#' is approximately \eqn{1 / \kappa} when the law is concentrated.
#' The probability density at a response \eqn{y} is
#' \deqn{f(y; \mu, s) = \frac{\exp(\kappa \cos z)}{2 \pi I_0(\kappa)}, \quad y \in [-\pi, \pi]}
#' where \eqn{I_0} and \eqn{I_1} are the modified Bessel functions of the first kind of orders 0 and 1.
#' The parameter \eqn{\mu \in (-\infty, \infty)} is the mean direction, an angle in radians that is periodic with
#' period \eqn{2 \pi}.
#' The parameter \eqn{s > 0} is the circular standard deviation, so the mean resultant length is
#' \eqn{\rho = \exp(-s^2 / 2)}.
#' This distrib is the von Mises distribution (von Mises, 1918; Mardia and Jupp, 2000) parameterized by its circular
#' standard deviation \eqn{s} (Mardia and Jupp, 2000), which is the standard deviation of the wrapped normal distribution
#' with the same mean resultant length.
#' The default links are \code{\link{identity_link}} for `mu` and \code{\link{log_link}} for `s`.
#'
#' @param link_mu Link for the mean direction `mu` (an angle in radians, in \eqn{(-\infty, \infty)}).
#' @param link_s Link for the circular standard deviation `s` in \eqn{(0, \infty)}.
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' von Mises, R. (1918). Über die “Ganzzahligkeit” der Atomgewichte und verwandte Fragen. *Physikalische Zeitschrift*, 19,
#' 490--500.
#'
#' Mardia, K. V. and Jupp, P. E. (2000). Directional Statistics. Wiley. \doi{10.1002/9780470316979}
#' @seealso \code{\link{gaussian1_distrib}}, \code{\link{fixed_distrib}}, \code{\link{laplace_model}},
#'   \code{\link{available_distribs}}
#' @examples
#' vonmises_distrib()
#' vonmises_distrib(link_s = softplus_link())
#' @export
vonmises_distrib <- function(link_mu = identity_link(), link_s = log_link()) {
  exact_arguments("vonmises_distrib")
  univariate_distrib("vonmises", list(mu = link_mu, s = link_s))
}

#' Weibull distrib
#'
#' Builds a distrib for a Weibull response, a positive real number.
#'
#' With scale \eqn{b = m / \Gamma(1 + 1 / \sigma)}, the probability density at a response \eqn{y} is
#' \deqn{f(y; m, \sigma) =
#'   \frac{\sigma}{b} \biggl(\frac{y}{b}\biggr)^{\sigma - 1} \exp\biggl(-\biggl(\frac{y}{b}\biggr)^\sigma\biggr),
#'   \quad y > 0}
#' where \eqn{\Gamma} is the gamma function.
#' The parameter \eqn{m > 0} is the mean.
#' The parameter \eqn{\sigma > 0} is the shape, which is the exponent of the cumulative hazard
#' \eqn{-\log(1 - F(y)) = (y / b)^\sigma}, where \eqn{F} is the cumulative distribution function.
#' The mean is \eqn{m}, and the variance is \eqn{m^2 (\Gamma(1 + 2 / \sigma) / \Gamma(1 + 1 / \sigma)^2 - 1)}.
#' This distrib reparametrizes the Weibull distribution (Weibull, 1951) by its mean \eqn{m} and shape \eqn{\sigma}
#' (Gómez et al., 2024).
#' The default links are \code{\link{log_link}} for `m` and \code{\link{log_link}} for `sigma`.
#'
#' @param link_m Link for the mean `m` in \eqn{(0, \infty)}.
#' @param link_sigma Link for the shape `sigma` (the exponent of the cumulative hazard, in \eqn{(0, \infty)}).
#'
#' @return A distrib for \code{\link{laplace_model}}.
#' @references
#' Weibull, W. (1951). A statistical distribution function of wide applicability. *Journal of Applied Mechanics*, 18(3),
#' 293--297. \doi{10.1115/1.4010337}
#'
#' Gómez, Y. M., Gallardo, D. I., Marchant, C., Sánchez, L. and Bourguignon, M. (2024). An in-depth review of the
#' Weibull model with a focus on various parameterizations. *Mathematics*, 12(1), 56. \doi{10.3390/math12010056}
#' @seealso \code{\link{exponential_distrib}}, \code{\link{gamma1_distrib}}, \code{\link{gamma2_distrib}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' weibull_distrib()
#' weibull_distrib(link_m = identity_link())
#' @export
weibull_distrib <- function(link_m = log_link(), link_sigma = log_link()) {
  exact_arguments("weibull_distrib")
  univariate_distrib("weibull", list(m = link_m, sigma = link_sigma))
}

#' Hold parameters of a distrib at fixed values
#'
#' Fixes one or more parameters of a distrib to known numbers so that they are not estimated and do not receive an
#' equation.
#'
#' @param distrib A distrib or a copula. For a distrib of several responses or a copula, only a shape parameter can be
#'   held: `nu` (for \code{\link{mvstudent_t1_distrib}}, \code{\link{mvstudent_t2_distrib}}, and
#'   \code{\link{student_t_copula}}), `beta` (for \code{\link{mvpowerexp1_distrib}} and
#'   \code{\link{mvpowerexp2_distrib}}), or `phi` (for \code{\link{dirichlet_distrib}}).
#'   \code{\link{mvgaussian1_distrib}}, \code{\link{mvgaussian2_distrib}}, \code{\link{multinomial_distrib}},
#'   \code{\link{ordinal_distrib}}, and \code{\link{gaussian_copula}} have no parameter that `fixed_distrib()` can
#'   hold.
#' @param values Named numeric vector (or named list of numbers) with the fixed values on the parameter scale. In a
#'   mixture or hidden Markov distrib, `"mu[1]"` fixes `mu` in the first component or state, and `"mu"` fixes `mu` in
#'   every component or state. Parameters that the distrib does not have, parameters that are already held, and values
#'   outside the parameter domain are refused.
#'
#' @return A distrib with the parameters in `values` held, or a copula with them held when `distrib` is a copula.
#' @seealso \code{\link{laplace_model}}, \code{\link{mixture_distrib}}, \code{\link{gaussian_copula}},
#'   \code{\link{student_t_copula}}, \code{\link{available_distribs}}
#' @examples
#' fixed_distrib(distrib = student_t1_distrib(), values = c(nu = 5))
#' fixed_distrib(distrib = gamma1_distrib(), values = c(mu = 1))
#' fixed_distrib(
#'   distrib = mixture_distrib(distrib = gaussian1_distrib(), components = 2),
#'   values = c("mu[1]" = 0)
#' )
#' @export
fixed_distrib <- function(distrib, values) {
  exact_arguments("fixed_distrib")
  where <- "`fixed_distrib()`"
  check_required(missing(distrib), "distrib", where)
  check_required(missing(values), "values", where)
  if (!S7::S7_inherits(distrib, copula_class)) {
    check_object(distrib, distrib_class, "distrib", where, "gaussian1_distrib()")
  }
  vals <- check_values(values, "values", where)
  table <- if (has_several_responses(distrib) || distrib@name == "ordinal") {
    shape_parameters(distrib, names(vals), where)
  } else {
    distrib_parameters(distrib)
  }
  distrib@held <- c(distrib@held, hold_parameters(table, vals, where))
  distrib
}

# Of a distrib of several responses, whose columns are not known here, only the shape can be held.
shape_parameters <- function(distrib, wanted, where) {
  is_copula <- S7::S7_inherits(distrib, copula_class)
  links <- if (is_copula) list(nu = distrib@values$link_nu) else distrib@links
  links <- links[intersect(c("nu", "beta", "phi"), names(Filter(Negate(is.null), links)))]
  others <- c(
    if (is_copula) names(correlation_parameters(distrib@values$correlation, c("a", "b", "c"))) else "mu",
    if (!is_copula && is_vector_distrib(distrib)) names(matrix_parameters(distrib, c("a", "b", "c")))
  )
  for (nm in setdiff(wanted, names(links))) {
    if (sub("\\[.*$", "", nm) %in% sub("\\[.*$", "", others)) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`", nm, "` cannot be held in `", distrib@name, "`."),
        where = where,
        argument = "values"
      )
    }
  }
  with_held(
    name_entries(lapply(names(links), function(p) described_parameter(p, link_text(links[[p]]), 0, Inf))),
    distrib@held
  )
}

univariate_distrib <- function(name, links, size = NULL) {
  where <- paste0("`", name, "_distrib()`")
  for (nm in names(links)) {
    check_object(links[[nm]], link_class, paste0("link_", nm), where, "log_link()")
  }
  distrib_class(name = name, links = links, held = numeric(0), size = size, matrix = list())
}

capture_size <- function(expr, env, fn) {
  where <- paste0("`", fn, "()`")
  if (is.symbol(expr) && nzchar(as.character(expr))) {
    return(list(expression = expr, environment = env))
  }
  is_signed_num <- is.call(expr) &&
    length(expr) == 2L &&
    (identical(expr[[1L]], quote(`-`)) || identical(expr[[1L]], quote(`+`))) &&
    is.numeric(expr[[2L]])
  if (is.numeric(expr) || is_signed_num) {
    val <- eval(expr, env)
    return(check_number(val, "size", where, lower = 1, whole = TRUE, closed = TRUE))
  }
  stop_laplace(
    code = "invalid_value",
    sentence = paste0(
      "`size` must be a whole number of at least 1 or the name of a column, not `",
      paste(deparse(expr, width.cutoff = 500L), collapse = " "),
      "`."
    ),
    where = where,
    argument = "size"
  )
}

check_domain <- function(name, value, lower, upper, where) {
  if (value > lower && value < upper) {
    return(invisible(value))
  }
  if (is.finite(lower) && is.finite(upper)) {
    ask <- paste0("must be between ", format(lower), " and ", format(upper))
  } else if (is.finite(lower)) {
    ask <- paste0("must be greater than ", format(lower))
  } else {
    ask <- paste0("must be less than ", format(upper))
  }
  stop_laplace(
    code = "invalid_value",
    sentence = paste0("`", name, "` ", ask, ", not ", format(value), "."),
    where = where
  )
}
