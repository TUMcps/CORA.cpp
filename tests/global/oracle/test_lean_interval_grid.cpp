// test_lean_interval_grid - Interval::grid_points
//
// CORALean runs the same formula generic in the scalar and proves at the reals that every point of
// the grid lies in the box (`Interval.gridPoints_mem`). Bit for bit; a certificate of the kind
// `reals`.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/gridPoints.m [reals]


// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The grid of CORA.cpp against the points of the reply, bit for bit.
void aux_compare(const Interval &I, const std::vector<int64_t> &segments) {
    const lean::Reply reply =
        lean::ask("interval.gridPoints", {{"I", lean::Interval(I)}, {"segments", segments}});
    const auto theirs = reply.get<std::vector<std::vector<std::string>>>("points");
    std::vector<double> flat;
    for (const auto &point : theirs) {
        for (const std::string &x : point) {
            flat.push_back(lean::Tensor::decode(x));
        }
    }
    const Tensor mine = I.grid_points(segments);
    test::check(mine.size(0) == int64_t(theirs.size()), "gridPoints: as many points");
    test::check(mine.data() == flat, "gridPoints: the points");
}

void aux_grid(oracle::Random &rnd) {
    for (const std::vector<int64_t> &segments :
         {std::vector<int64_t>{7}, std::vector<int64_t>{3, 1, 5}}) {
        const Tensor c = rnd.point(3), r = rnd.point(3).abs();
        aux_compare(Interval(c - r, c + r), segments);
    }
    // a dimension without width has one value
    aux_compare(Interval(Tensor({0.1, -0.3}), Tensor({0.1, 0.7})), {4});
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("interval.gridPoints")) {
        return test::finish("lean interval grid");
    }
    oracle::run("interval.gridPoints", aux_grid);
    return test::finish("lean interval grid");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
