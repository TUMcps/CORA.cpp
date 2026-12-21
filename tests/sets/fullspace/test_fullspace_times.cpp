// test_fullspace_times - the whole space scaled by a number, from either side
//
// A nonzero number leaves the whole space as it is (every point is s times a point); scaling from
// the left or the right is the same.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/set.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The whole space times a nonzero number is the whole space, from either side.
void scaling(const std::string &b) {
    const Fullspace F(3);
    for (const double s : {2.0, -0.5}) {
        const Set left = s * F, right = F * s;
        check(left.is<Fullspace>() && right.is<Fullspace>() && left->dim() == 3 &&
                  right->dim() == 3,
              b + ": the whole space scaled by " + std::to_string(s));
        check(left->contains(vec({1e6, -1e6, 3.0})).all() &&
                  right->contains(vec({0.0, 0.0, 0.0})).all(),
              b + ": it holds every point");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(scaling);
    return test::finish("fullspace times");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
