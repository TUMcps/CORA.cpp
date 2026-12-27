// test_zoo_minus - Zoo minus: differences and the negation

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@zoo/minus.m
// CORA: contSet/@zoo/uminus.m
// CORA: contSet/@zoo/private/priv_zooComputation.m
// PROPERTY: contSet/@zoo/minus.m
// PROPERTY: contSet/@zoo/uminus.m
// PROPERTY: contSet/@zoo/private/priv_zooComputation.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zoo/zoo.h"
#include "testing.h"
#include "zoo_testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The value [1, 3] as an interval and as a model.
Zoo z() { return test::zoos({1}, {3}, {"interval", "taylm(int)"})[0]; }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(4);
        // i - i without the dependency: [-2, 2]; the model gives 0
        const Interval J(vec({-1.0}), vec({2.0}));
        const Zoo i = test::zoos({1}, {3}, {"interval"})[0];
        const Zoo &same = i;
        check(close(test::zoo_lo(i - same), -2.0) && close(test::zoo_hi(z() - z()), 0.0),
              b + ": the model keeps the dependency");
        check(close(test::zoo_lo(z().minus(1.0)), 0.0) && close(test::zoo_hi(z().minus(J)), 4.0) &&
                  close(test::zoo_lo(-z()), -3.0) && close(test::zoo_hi(z().uminus()), -1.0),
              b + ": by hand");
        // stated property: the range holds the values at random points
        check(test::zoo_encloses(
                  rng, [](const std::vector<Zoo> &v) { return v[0] - v[1] - (-v[0]); },
                  [](const std::vector<double> &v) { return v[0] - v[1] - (-v[0]); }, {0.4, 0.5},
                  {0.9, 2}),
              b + ": the range encloses");
    });
    check(test::raises([] { z().minus(Interval::unbounded(1)); }, Error::wrong_value),
          "refused: an unbounded interval");
    ChecksScope off(false);
    check(close(test::zoo_hi(z().minus(1.0)), 2.0), "valid with checks off");
    return test::finish("zoo minus");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
