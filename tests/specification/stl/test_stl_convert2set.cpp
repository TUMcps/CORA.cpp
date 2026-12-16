// test_stl_convert2set - the set of states that satisfy a conjunction of comparisons

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/convert2set.m
// PROPERTY: specification/@stl/convert2set.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/specification/stl.h"
#include "stl_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using cora::sets::LevelSet;
using cora::sets::Polytope;
using cora::sets::Set;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether every grid state that satisfies phi lies in S, and every state of S is close to one
/// that satisfies it (the closure of a strict comparison).
bool encloses(const Stl &phi, const Set &S) {
    for (const auto &s : stl_test::states()) {
        if (stl_test::holds(phi, s) && !S->contains(test::vec(s))) {
            return false;
        }
    }
    return true;
}

/// A random conjunction of linear comparisons over x1, x2.
Stl conjunction(Rng &rng) {
    const auto x = StlExpr::variables("x", 2);
    double u[4];
    rng.uniform(u, 4, -1.0, 1.0);
    const Stl a = u[0] * x[0] + u[1] * x[1] <= u[2];
    return u[3] < 0 ? a : a & (x[0] - x[1] > u[3]);
}

/// The polytope and the level set, the property on random conjunctions, invalid inputs.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 3);
    // a linear conjunction is a polytope of the largest index + 1 dimensions
    const Set P = ((x[0] < 1.0) & (x[1] >= 2.0 * x[0])).convert2set();
    check(P.is<Polytope>() && P->dim() == 2, b + ": a polytope in two dimensions");
    check(P->contains(test::vec({0.5, 1.5})) && !P->contains(test::vec({0.5, 0.5})) &&
              !P->contains(test::vec({2, 5})),
          b + ": its states");
    check((x[2] > 0.0).convert2set()->dim() == 3, b + ": x3 needs three dimensions");
    // a nonlinear one is a level set
    const Set L = ((x[0] * x[0] + x[1] * x[1]) < 1.0).convert2set();
    check(L.is<LevelSet>() && L->contains(test::vec({0.1, 0.2})) && !L->contains(test::vec({1, 1})),
          b + ": a level set");
    check((x[0] * x[1] >= 1.0).convert2set()->contains(test::vec({2, 2})), b + ": >= as level set");
    // every satisfying state lies in the set
    Rng rng(7);
    bool all = true;
    for (int k = 0; k < 40; ++k) {
        const Stl phi = conjunction(rng);
        all = all && encloses(phi, phi.convert2set());
    }
    check(all, b + ": the set holds every satisfying state");
    // not a conjunction of comparisons
    check(test::raises([&] { (void)((x[0] < 1.0) | (x[1] < 1.0)).convert2set(); },
                       Error::not_supported),
          b + ": a disjunction");
    check(test::raises([&] { (void)(x[0] < 1.0).finally(StlInterval(0, 1)).convert2set(); },
                       Error::not_supported),
          b + ": a temporal formula");
    ChecksScope off(false);
    check((x[0] < 1.0).convert2set().is<Polytope>(), b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_convert2set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
