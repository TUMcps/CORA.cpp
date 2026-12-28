// test_zoo_plus - Zoo plus: sums with zoos, numbers and intervals, and the methods in common

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@zoo/plus.m
// CORA: contSet/@zoo/private/priv_combineZooObjects.m
// PROPERTY: contSet/@zoo/plus.m
// PROPERTY: contSet/@zoo/private/priv_combineZooObjects.m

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
        const Interval J(vec({-1.0}), vec({2.0}));
        check(close(test::zoo_hi(z() + z()), 6.0) && close(test::zoo_lo(z().plus(1.0)), 2.0) &&
                  close(test::zoo_lo(z().plus(J)), 0.0) && close(test::zoo_hi(z().plus(J)), 5.0),
              b + ": by hand");
        // a method that only one operand has is dropped
        const Zoo a = test::zoos({0}, {1}, {"taylm(int)", "affine(int)"})[0];
        check((z() + a).methods() == std::vector<std::string>({"taylm(int)"}), b + ": in common");
        check(test::zoo_encloses(
                  rng, [](const std::vector<Zoo> &v) { return v[0] + v[1] + v[0]; },
                  [](const std::vector<double> &v) { return v[0] + v[1] + v[0]; }, {0.4, 0.5},
                  {0.9, 2}),
              b + ": the range encloses");
    });
    check(test::raises([] { z().plus(Interval::unbounded(1)); }, Error::wrong_value),
          "refused: an unbounded interval");
    ChecksScope off(false);
    check(close(test::zoo_hi(z().plus(1.0)), 4.0), "valid with checks off");
    return test::finish("zoo plus");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
