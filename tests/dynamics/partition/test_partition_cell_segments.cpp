// test_partition_cell_segments - the segments of cells
//
// Values by hand on a 2 x 3 grid, dimension 1 and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/@partition/cellSegments.m
// PROPERTY: discrDynamics/@partition/cellSegments.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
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

/// The first dimension runs fastest.
void aux_rows() {
    const Partition C = aux_grid();
    check(C.cell_segments({0, 1, 2, 5}) == Rows{{0, 0}, {1, 0}, {0, 1}, {1, 2}}, "segments");
    Cells all;
    for (int64_t k = 0; k < C.nr_of_cells(); ++k) {
        all.push_back(k);
    }
    check(C.cell_indices(C.cell_segments(all)) == all, "cell_indices inverts it");
    check(raises([&] { C.cell_segments({6}); }, Error::wrong_value), "no cell");
    check(raises([&] { C.cell_segments({-1}); }, Error::wrong_value), "the outside");
}

/// Random inputs from a fixed seed.
void aux_random() {
    Rng rng(4);
    const Partition C = aux_grid();
    for (int trial = 0; trial < 20; ++trial) {
        const auto k = int64_t(rng.uniform(0.0, 6.0));
        check(C.cell_indices(C.cell_segments({k})) == Cells{k}, "there and back");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_rows(); });
    test::for_each_backend([](const std::string &) { aux_random(); });
    ChecksScope off(false);
    check(aux_grid().cell_segments({0}).size() == 1, "the same with the checks off");
    return test::finish("partition cell_segments");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
