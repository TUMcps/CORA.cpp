// test_four_valued_or_ - the disjunction of four-valued values

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/fourValued.m:or
// PROPERTY: specification/fourValued.m:or

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


/// The truth table of CORA's test, and De Morgan's law.
void run(const std::string &b) {
    const FourValued tt = FourValued::true_, uu = FourValued::unknown, ff = FourValued::false_,
                     ii = FourValued::inconclusive;
    check(or_(tt, tt) == tt && or_(tt, uu) == tt && or_(tt, ff) == tt && or_(tt, ii) == tt,
          b + ": true or");
    check(or_(uu, tt) == tt && or_(uu, uu) == uu && or_(uu, ff) == uu && or_(uu, ii) == ii,
          b + ": unknown or");
    check(or_(ff, tt) == tt && or_(ff, uu) == uu && or_(ff, ff) == ff && or_(ff, ii) == ii,
          b + ": false or");
    check(or_(ii, tt) == tt && or_(ii, uu) == ii && or_(ii, ff) == ii && or_(ii, ii) == ii,
          b + ": inconclusive or");
    Rng rng(14);
    const std::vector<double> u = rng.uniform(40, 0.0, 4.0);
    for (std::size_t k = 0; k + 1 < u.size(); k += 2) {
        const auto x = static_cast<FourValued>(static_cast<int>(u[k]));
        const auto y = static_cast<FourValued>(static_cast<int>(u[k + 1]));
        check(or_(x, y) == not_(and_(not_(x), not_(y))), b + ": De Morgan");
    }
    // an invalid input is refused
    check(test::raises([] { or_(static_cast<FourValued>(7), FourValued::true_); },
                       Error::wrong_value),
          b + ": no four-valued value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(or_(ii, tt) == tt, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_four_valued_or_");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
