// test_four_valued_and_ - the conjunction of four-valued values

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/fourValued.m:and
// PROPERTY: specification/fourValued.m:and

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


/// The truth table of CORA's test, and agreement with the Kleene conjunction on Kleene values.
void run(const std::string &b) {
    const FourValued tt = FourValued::true_, uu = FourValued::unknown, ff = FourValued::false_,
                     ii = FourValued::inconclusive;
    check(and_(tt, tt) == tt && and_(tt, uu) == uu && and_(tt, ff) == ff && and_(tt, ii) == ii,
          b + ": true and");
    check(and_(uu, tt) == uu && and_(uu, uu) == uu && and_(uu, ff) == ff && and_(uu, ii) == ii,
          b + ": unknown and");
    check(and_(ff, tt) == ff && and_(ff, uu) == ff && and_(ff, ff) == ff && and_(ff, ii) == ff,
          b + ": false and");
    check(and_(ii, tt) == ii && and_(ii, uu) == ii && and_(ii, ff) == ff && and_(ii, ii) == ii,
          b + ": inconclusive and");
    Rng rng(13);
    const std::vector<double> u = rng.uniform(40, 0.0, 3.0);
    for (std::size_t k = 0; k + 1 < u.size(); k += 2) {
        const auto x = static_cast<Kleene>(static_cast<int>(u[k])),
                   y = static_cast<Kleene>(static_cast<int>(u[k + 1]));
        check(and_(from_kleene(x), from_kleene(y)) == from_kleene(and_(x, y)),
              b + ": extends the Kleene and");
    }
    // an invalid input is refused
    check(test::raises([] { and_(FourValued::true_, static_cast<FourValued>(4)); },
                       Error::wrong_value),
          b + ": no four-valued value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(and_(ii, ff) == ff, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_four_valued_and_");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
