// test_polytope_level_set - the level set of a polytope

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Maximilian Perschl
// CORA: contSet/@polytope/levelSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-checked: the functions are A x - b, an equality row from both sides; a vertex form.
void known_values(const std::string &b) {
    const Polytope P(Tensor({{1.0, 2.0}}), Tensor({3.0}), Tensor({{1.0, -1.0}}), Tensor({0.5}));
    const LevelSet ls = P.level_set();
    check(ls.num_equations() == 3 && ls.dim() == 2, b + ": three functions of two states");
    check(close(ls.fun_han(Tensor({1.0, 1.0})), {0.0, -0.5, 0.5}), b + ": their values");
    const LevelSet line = Polytope(Tensor({{1.0}, {3.0}})).level_set();
    check(line.contains(Tensor({{2.0}})).all() && !line.contains(Tensor({{4.0}})).all(),
          b + ": the interval [1, 3] from its vertices");
}

/// Wrong inputs are refused.
void wrong_calls_are_refused(const std::string &b) {
    check(test::raises([&] { Polytope::inf(2).level_set(); }, Error::not_supported),
          b + ": the whole space has no row");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        known_values(b);
        wrong_calls_are_refused(b);
    });
    ChecksScope off(false);
    check(Polytope(Tensor({{1.0}}), Tensor({1.0})).level_set().dim() == 1, "with the checks off");
    return test::finish("polytope level_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
