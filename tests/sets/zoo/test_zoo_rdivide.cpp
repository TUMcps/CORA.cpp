// test_zoo_rdivide - Zoo rdivide: quotients, that of two zoos as well (CORA's fails)

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@zoo/rdivide.m
// CORA: contSet/@zoo/mrdivide.m
// PROPERTY: contSet/@zoo/rdivide.m
// PROPERTY: contSet/@zoo/mrdivide.m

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
        const Interval J(vec({1.0}), vec({2.0}));
        // x / x on [1, 1.2]: [1 / 1.2, 1.2] for the interval, nearly 1 for the model
        const Zoo n = test::zoos({1}, {1.2}, {"interval", "taylm(int)"})[0];
        const Zoo &same = n;
        check(test::zoo_lo(n / same) <= 1.0 && test::zoo_hi(n / same) >= 1.0 &&
                  test::zoo_hi(n / same) < 1.001 && test::zoo_lo(n / same) > 0.999,
              b + ": the quotient of two zoos");
        check(close(test::zoo_hi(z().rdivide(2.0)), 1.5) &&
                  close(test::zoo_hi(z().rdivide(J)), 3.0) &&
                  close(test::zoo_lo(Zoo::rdivide(1.0, z())), 1.0 / 3.0),
              b + ": by hand");
        check(test::zoo_encloses(
                  rng, [](const std::vector<Zoo> &v) { return v[0] / v[1] / v[0]; },
                  [](const std::vector<double> &v) { return v[0] / v[1] / v[0]; }, {0.4, 0.5},
                  {0.9, 2}),
              b + ": the range encloses");
    });
    // a divisor that holds 0
    const Zoo w = test::zoos({-1}, {1}, {"interval", "taylm(int)"})[0];
    const Zoo t = test::zoos({-1}, {1}, {"taylm(int)"})[0];
    check(test::raises([&] { z().rdivide(w); }, Error::out_of_domain) &&
              test::raises([&] { t.rdivide(t); }, Error::out_of_domain) &&
              test::raises([&] { z().rdivide(0.0); }, Error::out_of_domain) &&
              test::raises([&] { Zoo::rdivide(1.0, w); }, Error::out_of_domain),
          "refused: a divisor that holds 0");
    check(test::raises([] { z().rdivide(Interval::unbounded(1)); }, Error::wrong_value),
          "refused: an unbounded interval");
    ChecksScope off(false);
    check(close(test::zoo_hi(z().rdivide(1.0)), 3.0), "valid with checks off");
    return test::finish("zoo rdivide");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
