// test_partition_intersecting_cells - the cells that a set may meet
//
// Values by hand on a 2 x 3 grid, dimension 1 and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/@partition/intersectingCells.m
// PROPERTY: discrDynamics/@partition/intersectingCells.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The square [0, 2] x [0, 3] cut into 2 x 3 cells of size 1.
Partition aux_grid() { return {Interval(Tensor({0.0, 0.0}), Tensor({2.0, 3.0})), {2, 3}}; }

using Cells = std::vector<int64_t>;
using Rows = std::vector<std::vector<int64_t>>;

/// By hand: inside, on a divider, leaving the state space, and far away.
void aux_boxes() {
    const Partition C = aux_grid();
    const auto a = C.intersecting_cells(Interval(Tensor({0.2, 0.2}), Tensor({1.5, 0.7})));
    check(a.cells == Cells{0, 1} && a.segments == Rows{{0, 0}, {1, 0}} && !a.error, "two cells");
    check(C.intersecting_cells(Tensor({1.0, 1.0})).cells == Cells{0, 1, 2, 3}, "on dividers");
    const auto b = C.intersecting_cells(Interval(Tensor({1.5, 2.5}), Tensor({3.0, 2.7})));
    check(b.cells == Cells{5, -1} && b.segments.back() == Cells{-1, -1}, "leaving the space");
    const auto far = C.intersecting_cells(Tensor({9.0, 1.5}));
    check(far.cells == Cells{-1} && far.error, "far away");
    const Zonotope Z(Tensor({0.5, 0.5}), Tensor({{0.1, 0.1}}));
    check(C.intersecting_cells(Z).cells == Cells{0}, "a zonotope through its interval");
    check(C.intersecting_cells(Polytope(Z)).cells == Cells{0}, "a polytope");
}

/// Every cell that holds a point of the set is returned.
void aux_outer() {
    Rng rng(6);
    const Partition C = aux_grid();
    for (int trial = 0; trial < 20; ++trial) {
        const Zonotope Z(Tensor({rng.uniform(0.0, 2.0), rng.uniform(0.0, 3.0)}),
                         Tensor({{rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)}}));
        const Tensor x = Z.rand_point(1, "standard", rng).squeeze(0);
        const Cells of_set = C.intersecting_cells(Z).cells;
        for (const int64_t k : C.intersecting_cells(x).cells) {
            check(std::find(of_set.begin(), of_set.end(), k) != of_set.end(), "a cell is missing");
        }
    }
}

/// The refused inputs.
void aux_errors() {
    const Partition C = aux_grid();
    check(raises([&] { C.intersecting_cells(Tensor({1.0})); }, Error::dimension_mismatch),
          "a short point");
    check(raises([&] { C.intersecting_cells(Interval(Tensor({0.0}), Tensor({1.0}))); },
                 Error::dimension_mismatch),
          "a set of another dimension");
    check(raises([&] { C.intersecting_cells(Interval::empty(2)); }, Error::not_supported),
          "the empty set");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_boxes();
        aux_outer();
        aux_errors();
    });
    ChecksScope off(false);
    check(aux_grid().intersecting_cells(Tensor({0.5, 0.5})).cells == Cells{0},
          "the same with the checks off");
    return test::finish("partition intersecting_cells");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
