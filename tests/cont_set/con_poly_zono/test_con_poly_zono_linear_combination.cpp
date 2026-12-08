// test_con_poly_zono_linear_combination - the linear combination with itself holds x0

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/linComb.m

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
        check(in_box(S.linear_combination(S), x0), bk + ": linear_combination");
    });
    check(test::raises([] { (void)known().linear_combination(ConPolyZono::origin(3)); },
                       Error::dimension_mismatch),
          "linear_combination: an invalid operand");
    {
        ChecksScope off(false);
        (void)known().linear_combination(known());
    }
    return test::finish("con_poly_zono linear_combination");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
