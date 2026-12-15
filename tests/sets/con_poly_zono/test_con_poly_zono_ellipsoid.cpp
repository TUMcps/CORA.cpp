// test_con_poly_zono_ellipsoid - ConPolyZono ellipsoid: an enclosing ellipsoid
//
// Every method gives an ellipsoid that contains points of the known set; an unknown method is
// refused.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/ellipsoid.m
// PROPERTY: contSet/@conPolyZono/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// 27 random points of test::cpz::known(): a1 in [0.2, 1], a2 = 2 a1 - 1.4, b in {-1, 0, 1}.
Tensor aux_points(const ConPolyZono &S) {
    Rng rng(4);
    std::vector<double> rows;
    for (int i = 0; i <= 8; ++i) {
        const double a1 = rng.uniform(0.2, 1.0);
        for (const double b : {-1.0, 0.0, 1.0}) {
            const std::vector<double> x = test::cpz::point(S, {a1, 2.0 * a1 - 1.4}, {b});
            rows.insert(rows.end(), x.begin(), x.end());
        }
    }
    return Tensor::from_data(rows, {int64_t(rows.size() / 2), 2});
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const ConPolyZono S = test::cpz::known();
        const Tensor pts = aux_points(S);
        for (const std::string m : {"split", "interval", "bnb", "bnbAdv", "bernstein"}) {
            check(S.ellipsoid(m).contains(pts, "exact", 1e-8).all(), b + ": " + m + " encloses");
        }
        check(test::raises([&] { S.ellipsoid("quadProg"); }, Error::wrong_value), b + ": a method");
    });
    ChecksScope off(false);
    check(test::cpz::known().ellipsoid().dim() == 2, "ellipsoid: checks off");
    return test::finish("con_poly_zono ellipsoid");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
