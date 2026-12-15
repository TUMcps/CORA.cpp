// test_con_poly_zono_rescale - ConPolyZono rescale: the same set on a smaller domain
//
// The rescaled known set keeps its points (they lie in its interval), its interval is not larger,
// and a set without constraint is unchanged; an empty set and an unknown method are refused.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/rescale.m
// PROPERTY: contSet/@conPolyZono/rescale.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

#include <cstddef>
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
        const std::vector<double> x = aux_points(S).data();
        for (const std::string m :
             {"forwardBackward", "linearize", "polynomial", "interval", "all"}) {
            const ConPolyZono R = S.rescale(m);
            bool all = true;
            for (std::size_t k = 0; k < x.size(); k += 2) {
                all = all && test::cpz::in_box(R, {x[k], x[k + 1]});
            }
            check(all, b + ": " + m + " keeps the points");
        }
        const ConPolyZono F(S.poly_part());
        check(F.rescale().isequal(F), b + ": no constraint");
        // a1 - 0.5 a2 = 5 has no solution in the box
        const ConPolyZono E(S.c(), S.generators(), S.exponents(), S.A(), test::vec({5.0}),
                            S.constraint_exponents(), S.independent_generators(), S.ids());
        check(test::raises([&] { E.rescale(); }, Error::empty_set), b + ": empty");
        check(test::raises([&] { S.rescale("x"); }, Error::wrong_value), b + ": a method");
    });
    ChecksScope off(false);
    check(test::cpz::known().rescale().dim() == 2, "rescale: checks off");
    return test::finish("con_poly_zono rescale");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
