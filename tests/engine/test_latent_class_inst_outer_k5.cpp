// The latent-class outer passes of the k5 mixture and the outer passes of its list, instantiated once for the
// latent-class tests (latent_class_wide.hpp).
#include "latent_class_wide.hpp"

LAPLACE_TEST_LATENT_OUTER(, latent_class_test::k5_mixture)
LAPLACE_TEST_LATENT_LIST_OUTER(, latent_class_test::latent_list<latent_class_test::k5_mixture>, 4)
LAPLACE_TEST_PLAIN_OUTER_ALL(latent_class_test::k5_mixture, LAPLACE_TEST_NOT_COMPILED)
