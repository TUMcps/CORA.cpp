// test_con_poly_zono_intersect - the intersection with itself holds x0

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/and_.m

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
        check(in_box(S.intersect(S), x0), bk + ": intersect");
        check(S.dependent().independent_generators().shape()[0] == 0, bk + ": dependent");
    });
    check(test::raises([] { (void)known().intersect(ConPolyZono::origin(3)); },
                       Error::dimension_mismatch),
          "intersect: an invalid operand");
    {
        ChecksScope off(false);
        (void)known().intersect(known());
    }
    return test::finish("con_poly_zono intersect");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
