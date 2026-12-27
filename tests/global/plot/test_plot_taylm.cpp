// test_plot_taylm - the set of Taylor models

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "testing.h"

#include <algorithm>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::plotting;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    Figure fig;
    plot(fig, Taylm::from_interval(Interval(vec({0.0, 0.0}), vec({2.0, 1.0}))));
    double top = 0;
    for (const auto &p : fig.layers()[0].polygons) {
        for (const auto &v : p) {
            top = std::max(top, v[0]);
        }
    }
    check(fig.layers().size() == 1 && test::close(top, 2.0), "the box of the models");
    check(test::raises([&] { plot(fig, std::vector<Taylm>{}); }, Error::wrong_value), "no model");
    ChecksScope off(false);
    plot(fig, Taylm::from_interval(Interval(vec({0.0, 0.0}), vec({1.0, 1.0}))));
    check(fig.layers().size() == 2, "with the checks off");
    return test::finish("plot taylm");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
