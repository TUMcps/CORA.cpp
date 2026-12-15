// test_poly_zonotope_split - PolyZonotope split: both halves of the box enclosure
//
// The halves of split(dim) are the polynomial zonotopes of the two halves of the zonotope
// enclosure along dim: together they contain the set. split() gives one pair per dimension.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/split.m
// PROPERTY: contSet/@polyZonotope/split.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "poly_zonotope_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(7);
        const PolyZonotope P = test::random_poly(rng, 2);
        const Tensor pts = test::sample(P, rng, 40);
        for (int64_t dim = 0; dim < 2; ++dim) {
            const auto [P1, P2] = P.split(dim);
            const Tensor in1 = P1.zonotope().contains(pts, "exact", 1e-8).tensor();
            const Tensor in2 = P2.zonotope().contains(pts, "exact", 1e-8).tensor();
            check(Mask(in1.maximum(in2)).all(), b + ": the halves cover the set");
            check(P1.independent_generators().shape()[0] == 0 && P2.dim() == 2,
                  b + ": the halves are zonotopes on new factors");
        }
        check(P.split().size() == 2, b + ": one pair per dimension");
        check(test::raises([&] { P.split(2); }, Error::wrong_value), b + ": dim out of range");
    });
    const PolyZonotope P = test::sample_poly();
    ChecksScope off(false);
    check(P.split(0).first.dim() == 2, "split: valid, checks off");
    return test::finish("poly_zonotope split");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
