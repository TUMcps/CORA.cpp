// test_poly_zonotope_volume - volumes by the Jacobian determinant

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/volume_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The polynomial zonotope of the generators G (rows) and exponents E about 0.
PolyZonotope of(const Tensor &G, const Exponents &E) {
    return {vec({0.0, 0.0}), G, Tensor::zeros({0, 2}), E, {1, 2}};
}

/// The volume as a number.
double volume(const PolyZonotope &pz) { return pz.volume().data()[0]; }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Exponents unit = {{1, 0}, {0, 1}};
        check(test::close(volume(of(Tensor({{2.0, 0.0}, {0.0, 1.0}}), unit)), 8.0), b + ": a box");
        check(test::close(volume(of(Tensor({{0.0, 1.0}, {1.0, 0.0}}), unit)), 4.0),
              b + ": mirrored, still positive");
        const PolyZonotope bent =
            of(Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.0, 0.5}}), {{1, 0}, {0, 1}, {2, 0}});
        check(test::close(volume(bent), 4.0), b + ": sheared along a parabola");
        check(volume(of(Tensor({{1.0, 1.0}}), {{1, 1}})) >= 0.0, b + ": one generator");
    });
    const PolyZonotope folded = of(Tensor({{1.0, 0.0}, {0.0, 1.0}}), {{2, 0}, {0, 1}});
    check(test::raises([&] { volume(folded); }, Error::not_supported), "a sign change");
    check(test::raises([&] { folded.volume("reduce"); }, Error::not_supported), "another method");
    ChecksScope off(false);
    check(test::close(volume(of(Tensor({{1.0, 0.0}, {0.0, 1.0}}), {{1, 0}, {0, 1}})), 4.0),
          "with the checks off");
    return test::finish("poly zonotope volume");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
