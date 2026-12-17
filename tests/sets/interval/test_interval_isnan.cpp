// test_interval_isnan - Interval::isnan: a NaN bound

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/isnan.m
// PROPERTY: contSet/@interval/isnan.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        check(!Interval(vec({0.0, 1.0}), vec({1.0, 2.0})).isnan(), b + ": no NaN");
        // random intervals have none
        Rng rng(4);
        check(!Interval::generate_random(rng, 3).isnan(), b + ": a random interval");
        check(Interval(vec({0.0, std::nan("")}), vec({1.0, 2.0})).isnan(),
              b + ": a NaN lower bound");
        check(Interval(vec({0.0, 1.0}), vec({std::nan(""), 2.0})).isnan(),
              b + ": a NaN upper bound");
    });
    {
        ChecksScope off(false);
        check(!Interval(vec({0.0}), vec({1.0})).isnan(), "isnan: the same with the checks off");
    }
    return test::finish("interval isnan");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
