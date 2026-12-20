// The inner latent-class passes of the p2 mixture and the row kernels of its list, instantiated once for the
// latent-class tests (latent_class_common.hpp).
#include "latent_class_common.hpp"

LAPLACE_TEST_LATENT_PASSES(, latent_class_test::p2_mixture)
LAPLACE_TEST_LATENT_LIST(, latent_class_test::latent_list<latent_class_test::p2_mixture>)
