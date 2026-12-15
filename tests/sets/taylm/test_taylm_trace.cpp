// test_taylm_trace - Taylm trace: the sum of the diagonal of a square matrix of models
//
// The trace of a 2 x 2 matrix is the sum of its diagonal models; a matrix that is not square and
// models of other variables are refused.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@taylm/trace.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "testing.h"

#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. the sum of the diagonal
    const std::vector<Taylm> x = Taylm::from_interval(Interval(vec({1.0, -1.0}), vec({2.0, 3.0})));
    const Taylm S = Taylm::trace({{x[0], x[1]}, {x[1], x[1].times(x[1])}});
    check(S.get_coef() == x[0].plus(x[1].times(x[1])).get_coef(), "trace: the diagonal");

    // 2. invalid inputs
    check(test::raises([&] { Taylm::trace({{x[0]}, {x[1]}}); }, Error::dimension_mismatch),
          "trace: not square");
    check(test::raises([&] { Taylm::trace({{x[0], x[1]}, {x[1], Taylm::constant(1.0, 4)}}); },
                       Error::dimension_mismatch),
          "trace: other variables");

    // 3. the checks off
    ChecksScope off(false);
    check(Taylm::trace({{x[0]}}).num_vars() == 2, "trace: valid with checks off");
    return test::finish("taylm trace");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
