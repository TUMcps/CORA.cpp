// test_poly_zonotope_compact - PolyZonotope compact: the canonical form

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/compact_.m
// CORA: contSet/@polyZonotope/private/priv_removeZeroExponents.m
// PROPERTY: contSet/@polyZonotope/private/priv_removeZeroExponents.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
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

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // the factor 2 has no generator but the independent one: it goes
        const PolyZonotope P(vec({0.0}), Tensor::from_data({1.0, 0.0}, {2, 1}),
                             Tensor::zeros({0, 1}), {{1, 0}, {0, 0}}, {1, 2});
        const PolyZonotope C = P.compact();
        check(C.num_factors() == 1 && C.num_dependent() == 1,
              b + ": unused identifiers and zero generators go");
        // a constant generator moves to the center
        const PolyZonotope K(vec({1.0}), Tensor::from_data({2.0}, {1, 1}), Tensor::zeros({0, 1}),
                             {{0}}, {1});
        check(close(K.compact().center(), {3.0}, 0) && K.compact().num_dependent() == 0,
              b + ": a constant joins c");
        // random sets: no generator without a factor is left, and its sum is in the center
        Rng rng(4);
        for (int k = 0; k < 5; ++k) {
            const PolyZonotope R = PolyZonotope::generate_random(rng, 2, std::nullopt, 4, 3);
            Tensor expected = R.center();
            for (std::size_t j = 0; j < R.exponents().size(); ++j) {
                if (std::all_of(R.exponents()[j].begin(), R.exponents()[j].end(),
                                [](int e) { return e == 0; })) {
                    expected =
                        expected + R.generators().slice(0, int64_t(j), int64_t(j) + 1).reshape({2});
                }
            }
            const PolyZonotope packed = R.compact();
            bool none = true;
            for (const std::vector<int> &row : packed.exponents()) {
                none = none && std::any_of(row.begin(), row.end(), [](int e) { return e != 0; });
            }
            check(none && close(packed.center(), expected, 1e-12),
                  b + ": the constants are in the center");
        }
    });

    // "states" drops zero generators and unused factors and merges nothing; "exponentMatrix" merges
    const PolyZonotope R(Tensor({0.0}), Tensor({{1.0}, {2.0}, {0.0}}), Tensor({{0.0}}),
                         {{1, 0}, {1, 0}, {0, 1}}, {1, 2}, cora::sets::detail::Verbatim{});
    const PolyZonotope states = R.compact("states");
    check(states.num_dependent() == 2 && states.ids() == std::vector<int64_t>{1} &&
              states.independent_generators().shape()[0] == 0,
          "compact: states");
    check(R.compact("exponentMatrix").num_dependent() == 1, "compact: exponentMatrix");

    // no other method
    check(test::raises([&] { known().compact("fast"); }, Error::no_specific_alg),
          "compact: another method");
    ChecksScope off(false);
    check(known().compact().dim() == 2, "compact: valid with the checks off");
    return test::finish("poly_zonotope compact");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
