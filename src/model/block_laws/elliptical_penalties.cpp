// The penalties of the elliptical laws over the matrix structures. The unit is compiled once per law and group of
// structures: LAPLACE_BLOCK_LAW is 0 to 5 and LAPLACE_BLOCK_GROUP a structure_group, of which 4 is for the
// laws 1, 3 and 5 only (see CMakeLists.txt).
#include "penalty_units.hpp"
#include "structure_types.hpp"

#include <laplace/penalty/distrib_penalty.hpp>
#include <laplace/penalty/independent_product_penalty.hpp>

namespace laplace::model::detail_block {
namespace {

template <class S>
#if LAPLACE_BLOCK_LAW == 0
using block_distrib = distrib::mvgaussian1_distrib<S>;
#elif LAPLACE_BLOCK_LAW == 1
using block_distrib = distrib::mvgaussian2_distrib<S>;
#elif LAPLACE_BLOCK_LAW == 2
using block_distrib = distrib::mvpowerexp1_distrib<S>;
#elif LAPLACE_BLOCK_LAW == 4
using block_distrib = distrib::mvstudent_t1_distrib<S>;
#elif LAPLACE_BLOCK_LAW == 5
using block_distrib = distrib::mvstudent_t2_distrib<S>;
#else
using block_distrib = distrib::mvpowerexp2_distrib<S>;
#endif

}  // namespace

template <>
penalty_pointer elliptical_penalty<LAPLACE_BLOCK_LAW, LAPLACE_BLOCK_GROUP>(const structure_description& s,
                                                                           const shared_numbers& n) {
  return with_structure_of<static_cast<structure_group>(LAPLACE_BLOCK_GROUP)>(s, n->size, [&]<class S>(const S& matrix) {
    return erased(penalty::distrib_penalty<block_distrib<S>>(block_distrib<S>(matrix), n->location_or_null()), n);
  });
}

}  // namespace laplace::model::detail_block
