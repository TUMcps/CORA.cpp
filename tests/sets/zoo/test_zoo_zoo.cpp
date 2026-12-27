// test_zoo_zoo - Zoo: the members of the coordinates of an interval, and the refused inputs

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@zoo/zoo.m
// CORA: contSet/@zoo/uplus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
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

/// Whether from_interval refuses the options.
void refused(const std::vector<std::string> &methods, int max_order, double eps,
             const std::string &what) {
    const Interval I(vec({-1.0}), vec({1.0}));
    check(test::raises([&] { Zoo::from_interval(I, methods, max_order, eps); }, Error::wrong_value),
          "refused: " + what);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const std::vector<Zoo> x = test::zoos({1, 0}, {3, 2}, {"taylm(int)", "interval"});
        check(x.size() == 2 &&
                  x[0].methods() == std::vector<std::string>({"interval", "taylm(int)"}),
              b + ": the methods are sorted");
        check(close(test::zoo_lo(x[0]), 1.0) && close(test::zoo_hi(x[1].uplus()), 2.0) &&
                  x[0].eps() == Taylm::kDefaultEps,
              b + ": the coordinates");
        // affine is of order 1, whatever max_order is
        const Zoo a = test::zoos({-1}, {1}, {"affine(int)"})[0];
        check(std::get<Taylm>(a.members()[0].object).max_order() == 1, b + ": affine arithmetic");
        // a point
        check(close(test::zoo_lo(test::zoos({2}, {2}, test::kZooMethods)[0]), 2.0),
              b + ": a point");
    });
    refused({}, 6, 1e-3, "no method");
    refused({"taylm"}, 6, 1e-3, "an unknown method");
    refused({"interval", "interval"}, 6, 1e-3, "a method twice");
    refused({"interval"}, 0, 1e-3, "max_order 0");
    refused({"interval"}, 6, 0.0, "eps 0");
    check(test::raises([] { Zoo::from_interval(Interval::unbounded(1), {"interval"}); },
                       Error::wrong_value),
          "refused: an unbounded interval");
    ChecksScope off(false);
    check(test::zoos({1}, {3}, {"interval"}).size() == 1, "valid with checks off");
    return test::finish("zoo zoo");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
