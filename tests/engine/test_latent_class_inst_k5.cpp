// The inner latent-class passes of the k5 mixture and the row kernels of its list, instantiated once for the
// latent-class tests (latent_class_wide.hpp).
#include "latent_class_wide.hpp"

LAPLACE_TEST_LATENT_PASSES(, latent_class_test::k5_mixture)
LAPLACE_TEST_LATENT_LIST(, latent_class_test::latent_list<latent_class_test::k5_mixture>)
LAPLACE_TEST_PLAIN_ROWS_ALL(latent_class_test::k5_mixture, LAPLACE_TEST_NOT_COMPILED)
