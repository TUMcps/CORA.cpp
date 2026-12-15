// test_kleene_or_ - the disjunction of Kleene values

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/kleene.m:or
// PROPERTY: specification/kleene.m:or

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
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


/// The truth table of the disjunction (CORA's test), and the dual of the conjunction.
void run(const std::string &b) {
    const Kleene tt = Kleene::true_, uu = Kleene::unknown, ff = Kleene::false_;
    check(or_(tt, tt) == tt && or_(tt, uu) == tt && or_(tt, ff) == tt, b + ": true or");
    check(or_(uu, tt) == tt && or_(uu, uu) == uu && or_(uu, ff) == uu, b + ": unknown or");
    check(or_(ff, tt) == tt && or_(ff, uu) == uu && or_(ff, ff) == ff, b + ": false or");
    Rng rng(12);
    const std::vector<double> u = rng.uniform(40, 0.0, 3.0);
    for (std::size_t k = 0; k + 1 < u.size(); k += 2) {
        const auto x = static_cast<Kleene>(static_cast<int>(u[k])),
                   y = static_cast<Kleene>(static_cast<int>(u[k + 1]));
        check(or_(x, y) == not_(and_(not_(x), not_(y))), b + ": De Morgan");
    }
    // an invalid input is refused
    check(test::raises([] { or_(static_cast<Kleene>(5), Kleene::true_); }, Error::wrong_value),
          b + ": no Kleene value");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(or_(ff, uu) == uu, b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_kleene_or_");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
