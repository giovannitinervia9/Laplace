// True where the library is built without the component for formulas (SymEngine): the cases that need it are skipped.
#ifndef LAPLACE_TESTS_MODEL_WITHOUT_FORMULA_HPP
#define LAPLACE_TESTS_MODEL_WITHOUT_FORMULA_HPP

#ifdef LAPLACE_TEST_HAS_FORMULA
inline constexpr bool without_formula = false;
#else
inline constexpr bool without_formula = true;
#endif

#endif
