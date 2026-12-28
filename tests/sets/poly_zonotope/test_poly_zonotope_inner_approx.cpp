// test_poly_zonotope_inner_approx - the zonotopes lie in the set and cover most of it
//
// Every point of every zonotope is a point of the set (checked against the factors of a
// set whose inverse is known), and the union covers the inner part of the set.
//
// Syntax:
//           ctest -R test_poly_zonotope_inner_approx

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/innerApprox.m
// PROPERTY: contSet/@polyZonotope/innerApprox.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The set {(a1, a2 + 0.5 a1^2) : a in [-1, 1]^2}: |x| <= 1 and |y - 0.5 x^2| <= 1.
PolyZonotope aux_set() {
    return PolyZonotope(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.0, 0.5}}),
                        Tensor::zeros({0, 2}), {{1, 0}, {0, 1}, {2, 0}}, {1, 2});
}


// The properties ----------------------------------------------------------------------------------

void inside_and_covering() {
    const std::vector<Zonotope> boxes = aux_set().inner_approx(0.05);
    check(!boxes.empty(), "something is proven");
    Rng rng(2);
    for (const Zonotope &Z : boxes) {
        const std::vector<double> p = Z.rand_point(20, rng).data();
        bool ok = true;
        for (std::size_t i = 0; i < p.size(); i += 2) {
            ok = ok && std::abs(p[i]) <= 1 && std::abs(p[i + 1] - 0.5 * p[i] * p[i]) <= 1;
        }
        check(ok, "a box lies in the set");
    }
    // random points of the inner part
    int covered = 0;
    for (int i = 0; i < 100; ++i) {
        const std::vector<double> a = rng.uniform(2, -0.8, 0.8);
        const Tensor p = vec({a[0], a[1] + 0.5 * a[0] * a[0]});
        bool in = false;
        for (const Zonotope &Z : boxes) {
            in = in || Z.contains(p).all();
        }
        covered += in ? 1 : 0;
    }
    check(covered >= 95, "the inner part is covered: " + std::to_string(covered) + "/100");
}

void independent_and_refusals() {
    const PolyZonotope poly(vec({0.0}), Tensor({{1.0}}), Tensor({{0.5}}), {{1}}, {1});
    // the box of the dependent part, the independent generator added
    const std::vector<Zonotope> boxes = poly.inner_approx(0.1);
    check(!boxes.empty(), "with independent generators");
    for (const Zonotope &Z : boxes) {
        const double reach =
            std::abs(Z.center().data()[0]) + 0.5 + std::abs(Z.generators().data()[0]);
        check(reach <= 1.5 + 1e-12, "inside [-1.5, 1.5]");
    }
    const PolyZonotope flat(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}), Tensor::zeros({0, 2}), {{1}},
                            {1});
    check(test::raises([&] { (void)flat.inner_approx(); }, Error::not_supported),
          "fewer factors than dimensions");
    check(test::raises([&] { (void)aux_set().inner_approx(0.0); }, Error::wrong_value), "tol");
    // the checks off
    ChecksScope off(false);
    check(!aux_set().inner_approx(0.1).empty(), "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    inside_and_covering();
    independent_and_refusals();
    return test::finish("inner approximation");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
