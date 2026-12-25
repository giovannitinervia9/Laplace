// The univariate laws of include/laplace/distrib/ in the catalogue of laplace::model, with the meaning of their
// parameters. The laws are entered when the program starts, by the object at the end of the file; the unit belongs to
// an object library, so a program that links Laplace::catalogue always contains it.
#include <laplace/model/make_catalogue_entry.hpp>

#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/beta.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/cauchy.hpp>
#include <laplace/distrib/chisq.hpp>
#include <laplace/distrib/enet.hpp>
#include <laplace/distrib/exponential.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gamma2.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/gaussian2.hpp>
#include <laplace/distrib/gaussian3.hpp>
#include <laplace/distrib/geometric.hpp>
#include <laplace/distrib/gumbel.hpp>
#include <laplace/distrib/invgauss.hpp>
#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/laplace2.hpp>
#include <laplace/distrib/logistic.hpp>
#include <laplace/distrib/lognormal1.hpp>
#include <laplace/distrib/lognormal2.hpp>
#include <laplace/distrib/mcp.hpp>
#include <laplace/distrib/negbin1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/pig.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/powerexp.hpp>
#include <laplace/distrib/pseudohuber.hpp>
#include <laplace/distrib/scad.hpp>
#include <laplace/distrib/skewnormal.hpp>
#include <laplace/distrib/skewt.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/student_t2.hpp>
#include <laplace/distrib/vonmises.hpp>
#include <laplace/distrib/weibull.hpp>

namespace laplace::model {
namespace {

using namespace laplace::distrib;

template <class D>
void enter(const char* name, const parameter_meanings& meanings) {
  distrib_catalogue().add(make_catalogue_entry<D>(name, meanings));
}

bool enter_univariate_laws() {
  // continuous
  enter<beta_distrib>("beta", {{"mu", "mean"}, {"phi", "precision"}});
  enter<cauchy_distrib>("cauchy", {{"mu", "location, the median"}, {"sigma", "scale"}});
  enter<chisq_distrib>("chisq", {{"mu", "degrees of freedom, the mean"}});
  enter<exponential_distrib>("exponential", {{"mu", "mean"}});
  enter<gamma1_distrib>("gamma1", {{"mu", "mean"}, {"phi", "dispersion: the variance is phi mu^2"}});
  enter<gamma2_distrib>("gamma2", {{"mu", "mean"}, {"sigma2", "variance"}});
  enter<gaussian1_distrib>("gaussian1", {{"mu", "mean"}, {"sigma", "standard deviation"}});
  enter<gaussian2_distrib>("gaussian2", {{"mu", "mean"}, {"v", "variance"}});
  enter<gaussian3_distrib>("gaussian3", {{"mu", "mean"}, {"tau", "precision, the inverse of the variance"}});
  enter<gumbel_distrib>("gumbel", {{"mu", "location, the mode"}, {"sigma", "scale"}});
  enter<invgauss_distrib>("invgauss", {{"mu", "mean"}, {"phi", "dispersion: the variance is phi mu^3"}});
  enter<laplace1_distrib>("laplace1", {{"mu", "location, the mean and the median"}, {"sigma", "scale"}});
  enter<laplace2_distrib>("laplace2",
                          {{"mu", "location, the mean and the median"}, {"lambda", "rate, the inverse of the scale"}});
  enter<logistic_distrib>("logistic", {{"mu", "location, the mean"}, {"sigma", "scale"}});
  enter<lognormal1_distrib>("lognormal1",
                            {{"mu", "mean of the logarithm"}, {"v", "variance of the logarithm"}});
  enter<lognormal2_distrib>("lognormal2", {{"m", "mean"}, {"v", "variance"}});
  enter<powerexp_distrib>("powerexp", {{"mu", "location, the mean and the median"},
                                       {"sigma", "standard deviation"},
                                       {"p", "shape, the exponent of the tails"}});
  enter<pseudohuber_distrib>("pseudohuber", {{"mu", "location, the mean and the median"},
                                             {"sigma", "standard deviation"},
                                             {"nu", "shape, from Laplace near 0 to Gaussian for large values"}});
  enter<skewnormal_distrib>("skewnormal",
                            {{"mu", "mean"}, {"sigma", "standard deviation"}, {"gamma", "skewness"}});
  enter<skewt_distrib>("skewt", {{"mu", "location"},
                                 {"sigma", "scale, not the standard deviation"},
                                 {"alpha", "shape: 0 gives the Student t"},
                                 {"nu", "degrees of freedom"}});
  enter<student_t1_distrib>("student_t1", {{"mu", "location, the median"},
                                           {"sigma", "scale, not the standard deviation"},
                                           {"nu", "degrees of freedom"}});
  enter<student_t2_distrib>("student_t2",
                            {{"mu", "mean"}, {"sigma", "standard deviation"}, {"nu", "degrees of freedom"}});
  enter<vonmises_distrib>("vonmises", {{"mu", "mean direction, an angle in radians"},
                                       {"s", "circular standard deviation"}});
  enter<weibull_distrib>("weibull", {{"m", "mean"}, {"sigma", "shape, the exponent of the cumulative hazard"}});

  // discrete
  enter<bernoulli_distrib>("bernoulli", {{"mu", "mean, the probability of 1"}});
  enter<betabinom_distrib>("betabinom", {{"mu", "mean proportion"},
                                         {"sigma", "dispersion: the limit at 0 is the binomial"}});
  enter<binomial_distrib>("binomial", {{"mu", "mean proportion, the probability of a success"}});
  enter<geometric_distrib>("geometric", {{"mu", "mean"}});
  enter<negbin1_distrib>("negbin1", {{"mu", "mean"}, {"theta", "dispersion: the variance is mu (1 + theta)"}});
  enter<negbin2_distrib>("negbin2", {{"mu", "mean"}, {"theta", "dispersion: the variance is mu + mu^2 / theta"}});
  enter<pig_distrib>("pig", {{"mu", "mean"}, {"alpha", "shape: the limit for large values is the Poisson"}});
  enter<poisson_distrib>("poisson", {{"mu", "mean"}});

  // penalties
  enter<enet_distrib>("enet", {{"mu", "location, the mean and the median"},
                               {"lambda", "rate, the weight of the penalty"},
                               {"alpha", "share of the Laplace part, the rest being Gaussian"}});
  enter<mcp_distrib<>>("mcp", {{"mu", "location, the mode and the median"},
                               {"lambda", "rate, the slope of the penalty at the location"},
                               {"gamma", "concavity: the penalty bends up to the distance gamma lambda"},
                               {"tail_scale", "scale of the Student t tail beyond gamma lambda"},
                               {"tail_df", "degrees of freedom of the tail"}});
  enter<scad_distrib<>>("scad", {{"mu", "location, the mode and the median"},
                                 {"lambda", "rate, the slope of the penalty at the location"},
                                 {"a", "shape: the penalty bends between the distances lambda and a lambda"},
                                 {"tail_scale", "scale of the Student t tail beyond a lambda"},
                                 {"tail_df", "degrees of freedom of the tail"}});
  return true;
}

[[maybe_unused]] const bool univariate_laws_entered = enter_univariate_laws();

}  // namespace
}  // namespace laplace::model
