// test_taylm_det - Taylm det: the determinant of a square matrix of models
//
// A 2 x 2 matrix gives a d - b c, a 3 x 3 matrix of constants its determinant, a 1 x 1 matrix its
// entry. A matrix that is not square, an empty one and models of other variables are refused.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/det.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "testing.h"

#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The constant model c in two variables.
Taylm aux_c(double c) { return Taylm::constant(c, 2); }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. a d - b c of a 2 x 2 matrix of models
    const std::vector<Taylm> x = Taylm::from_interval(Interval(vec({1.0, -1.0}), vec({2.0, 3.0})));
    const Taylm D = Taylm::det({{x[0], x[1]}, {aux_c(2.0), x[0]}});
    const Taylm E = x[0].times(x[0]).minus(x[1].times(2.0));
    check(D.get_coef() == E.get_coef(), "det: a d - b c");

    // 2. constants: det [[2, 0, 1], [1, 3, 2], [1, 1, 1]] = 2 (3 - 2) + 1 (1 - 3) = 0
    const Taylm C = Taylm::det({{aux_c(2.0), aux_c(0.0), aux_c(1.0)},
                                {aux_c(1.0), aux_c(3.0), aux_c(2.0)},
                                {aux_c(1.0), aux_c(1.0), aux_c(1.0)}});
    check(close(C.bounds()[0], 0.0) && close(C.bounds()[1], 0.0), "det: a 3 x 3 matrix");
    check(Taylm::det({{x[1]}}).get_coef() == x[1].get_coef(), "det: a 1 x 1 matrix");

    // 3. invalid inputs
    check(test::raises([&] { Taylm::det({{x[0], x[1]}}); }, Error::dimension_mismatch),
          "det: not square");
    check(test::raises([] { Taylm::det({}); }, Error::wrong_value), "det: empty");
    check(test::raises([&] { Taylm::det({{x[0], Taylm::constant(1.0, 5)}, {x[0], x[1]}}); },
                       Error::dimension_mismatch),
          "det: other variables");

    // 4. the checks off
    ChecksScope off(false);
    check(Taylm::det({{x[0]}}).num_vars() == 2, "det: valid with checks off");
    return test::finish("taylm det");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
