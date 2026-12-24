// test_lean_verify_time - the removal of verified times against the CORALean oracle
//
// priv_verify_setdiff on exact times is CORALean's LinearSys.verifyTimeSetdiff
// (`global.timeSetdiff`), pair for pair: what [t0, t1] leaves of the unverified times, nothing
// dropped. Random removals one after the other, on a grid that makes ends meet and on doubles
// whose differences are tiny.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/global/verify_time

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/exact_time.h"
#include "dynamics/linear_sys/private/priv_verify_time.h"
#include "global/exact_time.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::oracle::Random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Times = std::vector<std::pair<double, double>>;

/// The removal of [t0, t1] from mine and from the oracle's doubles, pair for pair.
void aux_remove(ExactIntervals &mine, Times &doubles, double t0, double t1) {
    const auto theirs = lean::time_setdiff(doubles, t0, t1);
    priv_verify_setdiff(mine, ExactTime(t0), ExactTime(t1));
    test::check(mine.size() == theirs.size(), "setdiff: the number of pairs");
    doubles.clear();
    for (std::size_t i = 0; i < mine.size() && i < theirs.size(); ++i) {
        test::check(mine[i][0].text() == theirs[i].first && mine[i][1].text() == theirs[i].second,
                    "setdiff: the pair " + std::to_string(i));
        // the ends are ends of the inputs, so doubles
        doubles.emplace_back(mine[i][0].nearest(), mine[i][1].nearest());
    }
}

/// Removals of random times from [0, end], the times drawn by draw.
template <class Draw>
void aux_run(double end, const Draw &draw) {
    ExactIntervals mine = {{ExactTime(0.0), ExactTime(end)}};
    Times doubles = {{0.0, end}};
    for (int k = 0; k < 12; ++k) {
        const double a = draw(), b = draw();
        aux_remove(mine, doubles, std::min(a, b), std::max(a, b));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("global.timeSetdiff", [](Random &rnd) {
        // a pair of width 0 at the end of the removed times: it stays
        ExactIntervals point = {{ExactTime(1.0), ExactTime(1.0)}};
        Times doubles = {{1.0, 1.0}};
        aux_remove(point, doubles, 0.0, 1.0);
        for (int rep = 0; rep < 4; ++rep) {
            // 1. times on a grid: removals that touch the ends of the pairs
            aux_run(4.0, [&] { return std::floor(rnd.uniform(0.0, 33.0)) * 0.125; });
            // 2. times a few units of 2^-50 apart: slivers, which stay
            aux_run(1.0, [&] { return 0.5 + std::floor(rnd.uniform(-8.0, 8.0)) * 0x1p-50; });
        }
    });
    return test::finish("lean verify time");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
