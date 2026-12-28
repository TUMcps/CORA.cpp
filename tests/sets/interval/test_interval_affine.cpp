// test_interval_affine - Interval affine
//
// One affine model per coordinate, whose range is the coordinate.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/affine.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "testing.h"

#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    const Interval I(Tensor({1.0, -2.0}), Tensor({3.0, 0.0}));
    const std::vector<Taylm> x = I.affine();
    check(x.size() == 2, "one model per coordinate");
    check(test::raises([] { Interval::unbounded(2).affine(); }, Error::wrong_value),
          "affine: an unbounded interval");
    // the options: the default method, the others refused by name
    check(I.affine(std::nullopt, "int").size() == 2, "affine: int");
    for (const char *method : {"bnb", "bnbAdv"}) {
        check(test::raises([&] { I.affine(std::nullopt, method); }, Error::not_supported),
              std::string("affine: ") + method);
    }
    check(test::raises([&] { I.affine(std::nullopt, "linQuad"); }, Error::wrong_value),
          "affine: linQuad is not one of its methods");
    check(test::raises([&] { I.affine("a"); }, Error::not_supported), "affine: a name");
    check(test::raises([&] { I.affine(std::nullopt, "int", 0.001); }, Error::not_supported),
          "affine: eps");
    check(test::raises([&] { I.affine(std::nullopt, "int", std::nullopt, 1e-8); },
                       Error::not_supported),
          "affine: tolerance");
    ChecksScope off(false);
    check(I.affine().size() == 2, "affine with the checks off");
    return test::finish("interval affine");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
