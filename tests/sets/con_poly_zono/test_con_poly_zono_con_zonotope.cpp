// test_con_poly_zono_con_zonotope - ConPolyZono con_zonotope: the enclosing constrained zonotopes
//
// Every method and contraction gives a constrained zonotope that contains points of the known set;
// without constraints it is the zonotope; unknown methods are refused.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/conZonotope.m
// PROPERTY: contSet/@conPolyZono/conZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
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
        for (const std::string m : {"all", "extend", "linearize"}) {
            for (const std::string c : {"linearize", "forwardBackward", "none"}) {
                const ConZonotope cz = S.con_zonotope(m, c);
                check(cz.polytope().contains(pts, "exact", 1e-8).all(),
                      b + ": " + m + " with " + c + " encloses");
            }
        }
        const ConPolyZono F(S.poly_part());
        check(F.con_zonotope().dim() == 2, b + ": no constraint");
        check(test::raises([&] { S.con_zonotope("x"); }, Error::wrong_value), b + ": a method");
        check(test::raises([&] { S.con_zonotope("all", "x"); }, Error::wrong_value),
              b + ": a contraction");
    });
    ChecksScope off(false);
    check(test::cpz::known().con_zonotope().dim() == 2, "con_zonotope: checks off");
    return test::finish("con_poly_zono con_zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
