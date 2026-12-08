// test_zonotope_capsule - Zonotope::capsule: a capsule that holds a zonotope

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/capsule.m
// PROPERTY: contSet/@zonotope/capsule.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The capsule holds the zonotope, for fewer and more generators than dimensions, as the
/// constructor does; a zonotope with one generator gives a segment.
void holds_the_zonotope(const std::string &b) {
    cora::Rng rng(131);
    for (const int generators : {1, 2, 3, 7}) {
        std::vector<double> G(static_cast<std::size_t>(3 * generators));
        rng.normal(G.data(), G.size(), 1.0);
        const Zonotope Z(vec({1.0, -1.0, 0.5}),
                         Tensor::from_data(G, {3, generators}).matrix_transpose());
        const Capsule C = Z.capsule();
        check(C.contains(Z) && Capsule(Z).isequal(C),
              b + ": the capsule of " + std::to_string(generators) + " generators holds Z");
    }
    const Zonotope segment(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
    check(close(segment.capsule().r(), {0}, 1e-12), b + ": one generator gives a segment");
}

/// A batch is refused; with the checks off a valid call is the same.
void checks_and_their_switch() {
    const Zonotope batch(Tensor::zeros({2, 2}), Tensor::zeros({2, 1, 2}));
    check(test::raises([&] { batch.capsule(); }, Error::not_supported), "capsule: a batch");
    const Zonotope Z(vec({0.0, 1.0}), Tensor({{1.0, 0.5}, {0.0, 2.0}}));
    const Capsule on = Z.capsule();
    ChecksScope off(false);
    check(Z.capsule().isequal(on), "capsule: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { holds_the_zonotope(b); });
    checks_and_their_switch();
    return test::finish("zonotope capsule");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
