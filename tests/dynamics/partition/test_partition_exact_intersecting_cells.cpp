// test_partition_exact_intersecting_cells - the share of a set in every cell
//
// Values by hand on a 2 x 3 grid, dimension 1 and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/@partition/exactIntersectingCells.m
// PROPERTY: discrDynamics/@partition/exactIntersectingCells.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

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

/// Half of a box in a cell, half outside; a flat set counts as outside.
void aux_shares() {
    const Partition C = aux_grid();
    const auto a = C.exact_intersecting_cells(Interval(Tensor({-1.0, 0.0}), Tensor({1.0, 1.0})));
    check(a.cells == Cells{-1, 0} && a.shares.size() == 7 && test::close(a.shares[0], 0.5) &&
              test::close(a.shares[1], 0.5) && a.shares[2] == 0.0,
          "half outside");
    const Zonotope Z(Tensor({1.0, 1.0}), Tensor({{0.5, 0.0}, {0.0, 0.5}}));
    const auto b = C.exact_intersecting_cells(Z);
    check(b.cells == Cells{-1, 0, 1, 2, 3} && test::close(b.shares[0], 0.0) &&
              test::close(b.shares[4], 0.25),
          "a quarter in each of four cells");
    const auto flat = C.exact_intersecting_cells(Interval(Tensor({0.5, 0.5}), Tensor({0.5, 0.7})));
    check(flat.cells == Cells{-1} && flat.shares.size() == 7 && flat.shares[0] == 1.0, "no volume");
    const auto all = C.exact_intersecting_cells(Polytope(Z));
    check(all.cells == b.cells, "a polytope");
}

/// The refused inputs.
void aux_errors() {
    const Partition C = aux_grid();
    check(raises([&] { C.exact_intersecting_cells(Interval(Tensor({0.0}), Tensor({1.0}))); },
                 Error::dimension_mismatch),
          "a set of another dimension");
    check(raises([&] { C.exact_intersecting_cells(Ellipsoid(Tensor({{1.0, 0.0}, {0.0, 1.0}}))); },
                 Error::not_supported),
          "a set without a polytope");
}

/// Random inputs from a fixed seed.
void aux_random() {
    Rng rng(4);
    const Partition C = aux_grid();
    for (int trial = 0; trial < 5; ++trial) {
        const Zonotope Z(Tensor({rng.uniform(0.0, 2.0), rng.uniform(0.0, 3.0)}),
                         Tensor({{rng.uniform(0.1, 0.5), 0.0}, {0.0, rng.uniform(0.1, 0.5)}}));
        double sum = 0.0;
        for (const double share : C.exact_intersecting_cells(Z).shares) {
            sum += share;
        }
        check(test::close(sum, 1.0), "the shares add up to 1");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_shares();
        aux_errors();
    });
    test::for_each_backend([](const std::string &) { aux_random(); });
    ChecksScope off(false);
    check(aux_grid()
                  .exact_intersecting_cells(Interval(Tensor({0.0, 0.0}), Tensor({1.0, 1.0})))
                  .cells.size() == 2,
          "the same with the checks off");
    return test::finish("partition exact_intersecting_cells");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
