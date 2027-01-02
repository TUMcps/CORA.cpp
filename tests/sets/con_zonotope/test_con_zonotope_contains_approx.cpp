// test_con_zonotope_contains_approx - ConZonotope::contains of sets by "approx" and "exact"

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/contains_.m
// CORA: contSet/@conZonotope/private/priv_AHpolytope.m
// PROPERTY: contSet/@conZonotope/private/priv_AHpolytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The zonotope of (1, 0), (0, 1), (1, 1) whose factors sum to zero.
ConZonotope cut_set() {
    return ConZonotope(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}),
                       Tensor({{1.0, 1.0, 1.0}}), vec({0.0}));
}

/// Held and not held sets of the three classes.
void known(const std::string &b) {
    const ConZonotope cz = cut_set();
    const ConZonotope square(vec({0.0, 0.0}), Tensor({{2.0, 0.0}, {0.0, 2.0}}));
    for (const std::string method : {"exact", "approx"}) {
        check(square.contains(cz, method), b + ": " + method + ", the cut set in a square");
        check(!cz.contains(square, method), b + ": " + method + ", not the square in it");
        check(cz.contains(cz, method, 1e-9), b + ": " + method + ", in itself");
        check(square.contains(Interval(vec({-1.0, -1.0}), vec({1.0, 2.0})), method),
              b + ": " + method + ", an interval");
        check(!square.contains(Zonotope(vec({1.5, 0.0}), Tensor({{1.0, 0.0}})), method),
              b + ": " + method + ", a zonotope that leaves it");
    }
    // a zonotope of more generators than the corners can be tested for
    const Zonotope many(vec({0.0, 0.0}),
                        Tensor::like(square.c(), std::vector<double>(40, 0.05), {20, 2}));
    check(square.contains(many, "approx"), b + ": 20 generators");
    check(square.contains(vec({0.0, 0.0}), "approx").all(), b + ": a point");
}

/// Empty sets: held by every set, and holding the empty sets only.
void empty_sets(const std::string &b) {
    const ConZonotope none(vec({0.0, 0.0}), Tensor({{1.0, 0.0}}), Tensor({{1.0}}), vec({3.0}));
    const ConZonotope cz = cut_set();
    for (const std::string method : {"exact", "approx"}) {
        check(cz.contains(none, method), b + ": " + method + ", the empty set is held");
        check(!none.contains(cz, method), b + ": " + method + ", the empty set holds none");
    }
}

/// Wherever "approx" says yes, the vertices are in the set.
void sufficient(const std::string &b) {
    Rng rng(83);
    int held = 0;
    for (int trial = 0; trial < 10; ++trial) {
        const Zonotope Z = Zonotope::generate_random(rng, 2, std::nullopt, 4);
        const ConZonotope outer(Z.center(), Z.generators());
        const Zonotope inner = (Z - Z.center()) * (0.1 * (trial + 1)) + Z.center();
        const ConZonotope S(inner.center(), inner.generators(), Tensor({{1.0, -1.0, 0.0, 0.0}}),
                            vec({0.0}));
        const bool approx = outer.contains(S, "approx", 1e-9);
        held += approx ? 1 : 0;
        check(!approx || outer.contains(S, "exact", 1e-8), b + ": approx is sufficient");
    }
    check(held >= 5, b + ": approx holds the shrunk sets");
}

/// Wrong operands.
void refusals() {
    const ConZonotope cz = cut_set();
    const ConZonotope line(vec({0.0}), Tensor({{1.0}}));
    check(test::raises([&] { cz.contains(line); }, Error::dimension_mismatch), "another dimension");
    check(test::raises([&] { cz.contains(vec({0.0, 0.0}), "approx:st"); }, Error::no_specific_alg),
          "approx:st for points");
    ChecksScope off(false);
    check(cz.contains(cz, "approx", 1e-9), "with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        known(b);
        empty_sets(b);
        sufficient(b);
    });
    refusals();
    return test::finish("con_zonotope contains approx");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
