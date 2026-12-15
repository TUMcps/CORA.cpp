// test_taylm_prod - Taylm prod: the product of a list of models
//
// The product of three models is that of times from the first to the last; one model is itself. An
// empty list and models of other variables are refused.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/prod.m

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
    const Taylm S = Taylm::prod({x[0], x[1], x[0]});
    const Taylm E = x[0].times(x[1]).times(x[0]);
    check(S.get_coef() == E.get_coef() && S.remainder() == E.remainder(),
          "prod: from the first to the last");
    check(Taylm::prod({x[1]}).get_coef() == x[1].get_coef(), "prod: one model");

    // 2. invalid inputs
    check(test::raises([] { Taylm::prod({}); }, Error::wrong_value), "prod: no model");
    check(test::raises([&] { Taylm::prod({x[0], Taylm::constant(1.0, 5)}); },
                       Error::dimension_mismatch),
          "prod: other variables");

    // 3. the checks off
    ChecksScope off(false);
    check(Taylm::prod({x[0], x[1]}).num_vars() == 2, "prod: valid with checks off");
    return test::finish("taylm prod");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
