// The latent-class outer passes of the p3 mixture and the outer passes of its list, instantiated once for the
// latent-class tests (latent_class_common.hpp).
#include "latent_class_common.hpp"

LAPLACE_TEST_LATENT_OUTER(, latent_class_test::p3_mixture)
LAPLACE_TEST_LATENT_LIST_OUTER(, latent_class_test::latent_list<latent_class_test::p3_mixture>, 4)
