// test_con_poly_zono_exact_plus - the sum over the same factors holds 2 x0

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/exactPlus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace test::cpz;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &bk) {
        const ConPolyZono S = known();
        const std::vector<double> x0 = point(S, kA0, {kBeta0});
        check(in_box(S.exact_plus(S), {2 * x0[0], 2 * x0[1]}), bk + ": exact_plus");
    });
    check(
        test::raises([] { (void)known().exact_plus(ConPolyZono::origin(2)); }, Error::wrong_value),
        "exact_plus: an invalid operand");
    {
        ChecksScope off(false);
        (void)known().exact_plus(known());
    }
    return test::finish("con_poly_zono exact_plus");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
