// test_poly_zonotope_origin - PolyZonotope origin: the set {0}

// Authors:       Claude Opus 5.5
// Written:       22-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polyZonotope/origin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <string>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // the center is 0 and there are no generators
        const PolyZonotope P = PolyZonotope::origin(3);
        check(P.dim() == 3 && close(P.center(), {0.0, 0.0, 0.0}, 0), b + ": the origin of R^3");
        check(P.num_dependent() == 0 && P.independent_generators().size(0) == 0,
              b + ": no generators");
    });

    // the dimension is positive
    check(test::raises([] { static_cast<void>(PolyZonotope::origin(0)); }, Error::wrong_value),
          "origin: the dimension");
    ChecksScope off(false);
    check(PolyZonotope::origin(2).dim() == 2, "origin: valid with the checks off");
    return test::finish("poly_zonotope origin");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
