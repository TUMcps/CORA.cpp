// test_level_set_generate_random - random level sets

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@levelSet/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/level_set/level_set.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(7);
    const LevelSet one = LevelSet::generate_random(rng, 3, 1, {CompOp::eq});
    check(one.dim() == 3 && one.num_equations() == 1 && one.comp_ops()[0] == CompOp::eq,
          "the sizes and the comparison");
    const LevelSet any = LevelSet::generate_random(rng);
    check(any.dim() >= 2 && any.dim() <= 10 && any.num_equations() >= 2 && any.num_equations() <= 5,
          "random sizes");
    for (const CompOp op : any.comp_ops()) {
        check(op != CompOp::eq, "no equality by default");
    }
    check(test::raises([&] { LevelSet::generate_random(rng, 2, 2, {CompOp::eq}); },
                       Error::wrong_value),
          "two equalities");
    check(test::raises([&] { LevelSet::generate_random(rng, 0); }, Error::wrong_value), "n = 0");
    ChecksScope off(false);
    check(LevelSet::generate_random(rng, 2, 2).num_equations() == 2, "with the checks off");
    return test::finish("level set generate random");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
