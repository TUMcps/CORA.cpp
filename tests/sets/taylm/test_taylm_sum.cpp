// test_taylm_sum - Taylm sum: the sum of a list of models
//
// The sum of three models is that of plus from the first to the last; one model is itself. An empty
// list and models of other variables are refused.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/sum.m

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
    // 1. three models, and one
    const std::vector<Taylm> x = Taylm::from_interval(Interval(vec({1.0, -1.0}), vec({2.0, 3.0})));
    const Taylm S = Taylm::sum({x[0], x[1], x[0]});
    const Taylm E = x[0].plus(x[1]).plus(x[0]);
    check(S.get_coef() == E.get_coef() && S.remainder() == E.remainder(),
          "sum: from the first to the last");
    check(Taylm::sum({x[1]}).get_coef() == x[1].get_coef(), "sum: one model");

    // 2. invalid inputs
    check(test::raises([] { Taylm::sum({}); }, Error::wrong_value), "sum: no model");
    check(test::raises([&] { Taylm::sum({x[0], Taylm::constant(1.0, 5)}); },
                       Error::dimension_mismatch),
          "sum: other variables");

    // 3. the checks off
    ChecksScope off(false);
    check(Taylm::sum({x[0], x[1]}).num_vars() == 2, "sum: valid with checks off");
    return test::finish("taylm sum");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
