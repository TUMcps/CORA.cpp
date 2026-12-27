// test_partition_nr_of_cells - the number of cells, with the segments and the state space
//
// Values by hand on a 2 x 3 grid, dimension 1 and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/@partition/nrOfCells.m
// PROPERTY: discrDynamics/@partition/nrOfCells.m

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
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The square [0, 2] x [0, 3] cut into 2 x 3 cells of size 1.
Partition aux_grid() { return {Interval(Tensor({0.0, 0.0}), Tensor({2.0, 3.0})), {2, 3}}; }

using Cells = std::vector<int64_t>;
using Rows = std::vector<std::vector<int64_t>>;

/// The sizes of the grid.
void aux_sizes() {
    const Partition C = aux_grid();
    check(C.dim() == 2 && C.nr_of_cells() == 6 && C.nr_of_segments() == Cells{2, 3}, "sizes");
    check(close(C.intervals().sup(), Tensor({2.0, 3.0})), "the state space");
}

/// Random inputs from a fixed seed.
void aux_random() {
    Rng rng(4);
    for (int trial = 0; trial < 20; ++trial) {
        const auto a = int64_t(rng.uniform(1.0, 6.0)), b = int64_t(rng.uniform(1.0, 6.0));
        const Partition C(Interval(Tensor({0.0, 0.0}), Tensor({1.0, 1.0})), {a, b});
        check(C.nr_of_cells() == a * b && C.nr_of_segments() == Cells{a, b}, "product");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_sizes(); });
    test::for_each_backend([](const std::string &) { aux_random(); });
    check(test::raises([] { Partition({{1.0, 0.0}}).nr_of_cells(); },
                       Error::wrong_input_in_constructor),
          "no partition");
    ChecksScope off(false);
    check(aux_grid().dim() == 2, "the same with the checks off");
    return test::finish("partition nr_of_cells");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
