// test_partition_cell_indices - the numbers of the cells of segments
//
// Values by hand on a 2 x 3 grid, dimension 1 and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/@partition/cellIndices.m
// PROPERTY: discrDynamics/@partition/cellIndices.m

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

/// -1 out of range.
void aux_numbers() {
    const Partition C = aux_grid();
    check(C.cell_indices({{1, 2}, {0, 0}, {2, 0}, {0, -1}}) == Cells{5, 0, -1, -1}, "numbers");
    check(raises([&] { C.cell_indices({{1}}); }, Error::dimension_mismatch), "a short row");
}

/// Random inputs from a fixed seed.
void aux_random() {
    Rng rng(4);
    const Partition C = aux_grid();
    for (int trial = 0; trial < 20; ++trial) {
        const auto i = int64_t(rng.uniform(0.0, 2.0)), j = int64_t(rng.uniform(0.0, 3.0));
        check(C.cell_indices({{i, j}}) == Cells{i + 2 * j}, "the first dimension fastest");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_numbers(); });
    test::for_each_backend([](const std::string &) { aux_random(); });
    ChecksScope off(false);
    check(aux_grid().cell_indices({{1, 0}}) == Cells{1}, "the same with the checks off");
    return test::finish("partition cell_indices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
