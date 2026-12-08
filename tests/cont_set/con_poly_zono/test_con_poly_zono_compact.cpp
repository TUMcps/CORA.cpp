// test_con_poly_zono_compact - compact keeps the point at every factor point

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/compact_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace test::cpz;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &bk) {
        const ConPolyZono S = known();
        const std::vector<double> x0 = point(S, kA0, {kBeta0});
        check(close(Tensor::from_data(point(S.compact(), kA0, {kBeta0}), {2}), x0, 1e-12),
              bk + ": compact keeps the points");
    });
    check(test::raises([] { (void)known().compact("states"); }, Error::no_specific_alg),
          "compact: an invalid operand");
    {
        ChecksScope off(false);
        (void)known().compact();
    }
    return test::finish("con_poly_zono compact");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
