// test_poly_zonotope_reduce - PolyZonotope reduce: fewer generators, a superset

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/reduce.m
// PROPERTY: contSet/@polyZonotope/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "poly_zonotope_testing.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// pZ = {(1, 0) + a (1, 1) + a b (0, 2) + (0, 1) t}: generators on a and a b, one independent.
PolyZonotope known() {
    return {vec({1.0, 0.0}),
            Tensor::from_data({1, 1, 0, 2}, {2, 2}),
            Tensor::from_data({0, 1}, {1, 2}),
            {{1, 0}, {1, 1}},
            {1, 2}};
}

/// Stated property: the reduced set has at most order * n generators and holds the points.
void reduce_property(const std::string &b) {
    Rng rng(17);
    for (int k = 0; k < 5; ++k) {
        const PolyZonotope P = test::random_poly(rng, 2);
        const PolyZonotope R = P.reduce(2);
        check(R.num_dependent() + R.independent_generators().shape()[0] <= 4,
              b + ": at most 2 n generators");
        check(test::inside(R.zonotope(), test::sample(P, rng, 40)), b + ": the points are inside");
    }
}

/// PROPERTY: with every method of the boxed part the points stay inside.
void reduce_by_method(const std::string &b) {
    Rng rng(19);
    for (const char *method : {"girard", "combastel", "pca"}) {
        for (int k = 0; k < 3; ++k) {
            const PolyZonotope P = test::random_poly(rng, 2);
            const PolyZonotope R = P.reduce(method, 1.5);
            check(test::inside(R.zonotope(), test::sample(P, rng, 40)),
                  b + ": " + method + ": the points are inside");
        }
    }
    check(known().reduce("girard", 0.5).num_dependent() == 0, b + ": order below 1 boxes all");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const PolyZonotope P = known();
        check(P.reduce(5).num_dependent() == P.num_dependent(),
              b + ": below the order nothing changes");
        const PolyZonotope R = P.reduce(1);
        check(R.num_dependent() == 0 && R.independent_generators().shape()[0] == 2,
              b + ": order 1: a box");
        reduce_property(b);
        reduce_by_method(b);
    });
    check(test::raises([] { known().reduce(0); }, Error::wrong_value), "reduce: the order");
    check(test::raises([] { (void)known().reduce("approxdep_girard", 2); }, Error::not_supported),
          "reduce: approxdep_ drops the independent part");
    check(test::raises([] { (void)known().reduce("girard", -1); }, Error::wrong_value),
          "reduce: a negative order");
    check(test::raises([] { (void)known().reduce("adaptive", 1); }, Error::not_supported),
          "reduce: adaptive is refused");
    ChecksScope off(false);
    check(known().reduce(2).dim() == 2, "reduce: valid with the checks off");
    return test::finish("poly_zonotope reduce");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
