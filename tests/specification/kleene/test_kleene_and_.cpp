// test_kleene_and_ - the conjunction of Kleene values

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/kleene.m:and
// PROPERTY: specification/kleene.m:and

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/kleene.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


/// The truth table of the conjunction (CORA's test), and the minimum of the order false < unknown <
/// true.
void run(const std::string &b) {
    const Kleene tt = Kleene::true_, uu = Kleene::unknown, ff = Kleene::false_;
    check(and_(tt, tt) == tt && and_(tt, uu) == uu && and_(tt, ff) == ff, b + ": true and");
    check(and_(uu, tt) == uu && and_(uu, uu) == uu && and_(uu, ff) == ff, b + ": unknown and");
    check(and_(ff, tt) == ff && and_(ff, uu) == ff && and_(ff, ff) == ff, b + ": false and");
    Rng rng(11);
    const std::vector<double> u = rng.uniform(40, 0.0, 3.0);
    for (std::size_t k = 0; k + 1 < u.size(); k += 2) {
        const auto x = static_cast<Kleene>(static_cast<int>(u[k])),
                   y = static_cast<Kleene>(static_cast<int>(u[k + 1]));
        check(and_(x, y) == std::min(x, y) && and_(x, y) == and_(y, x),
              b + ": the minimum, commutative");
    }
    // an invalid input is refused
    check(test::raises([] { and_(Kleene::true_, static_cast<Kleene>(3)); }, Error::wrong_value),
          b + ": no Kleene value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(and_(tt, uu) == uu, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_kleene_and_");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
