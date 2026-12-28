// test_zoo_times - Zoo times: products, that of two zoos as well (CORA's fails)

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@zoo/times.m
// CORA: contSet/@zoo/mtimes.m
// PROPERTY: contSet/@zoo/times.m
// PROPERTY: contSet/@zoo/mtimes.m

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
        check(close(test::zoo_lo(z().times(z())), 1.0) && close(test::zoo_hi(z() * z()), 9.0) &&
                  close(test::zoo_hi(2.0 * z()), 6.0) && close(test::zoo_lo(z().times(J)), -3.0),
              b + ": by hand");
        check(test::zoo_encloses(
                  rng, [](const std::vector<Zoo> &v) { return v[0] * v[1] * v[0]; },
                  [](const std::vector<double> &v) { return v[0] * v[1] * v[0]; }, {0.4, 0.5},
                  {0.9, 2}),
              b + ": the range encloses");
    });
    check(test::raises([] { z().times(Interval::unbounded(1)); }, Error::wrong_value),
          "refused: an unbounded interval");
    ChecksScope off(false);
    check(close(test::zoo_hi(z().times(1.0)), 3.0), "valid with checks off");
    return test::finish("zoo times");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
