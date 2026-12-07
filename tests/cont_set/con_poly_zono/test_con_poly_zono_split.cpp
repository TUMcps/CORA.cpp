// test_con_poly_zono_split - one of the halves holds x0

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/split.m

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
        const auto [lo, hi] = S.split(0);
        check(in_box(lo, x0) || in_box(hi, x0), bk + ": split covers x0");
    });
    check(test::raises([] { (void)known().split(2); }, Error::wrong_value),
          "split: an invalid operand");
    {
        ChecksScope off(false);
        (void)known().split(1);
    }
    return test::finish("con_poly_zono split");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
