// test_partition_cell_center - the centers of cells
//
// Values by hand on a 2 x 3 grid, dimension 1 and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/@partition/cellCenter.m
// PROPERTY: discrDynamics/@partition/cellCenter.m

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

/// The midpoints; none if a number is no cell.
void aux_centers() {
    const Partition C = aux_grid();
    const std::vector<Tensor> centers = C.cell_center({0, 5});
    check(centers.size() == 2 && close(centers[0], Tensor({0.5, 0.5})) &&
              close(centers[1], Tensor({1.5, 2.5})),
          "centers");
    check(C.cell_center({0, 6}).empty(), "a number that is no cell");
}

/// Random inputs from a fixed seed.
void aux_random() {
    Rng rng(4);
    const Partition C = aux_grid();
    for (int trial = 0; trial < 20; ++trial) {
        const auto k = int64_t(rng.uniform(0.0, 6.0));
        const Tensor center = C.cell_center({k})[0];
        check(C.cell_intervals({{k}})[0].contains(center).all(), "the center is in the box");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_centers(); });
    test::for_each_backend([](const std::string &) { aux_random(); });
    check(test::raises([] { Partition({{1.0, 0.0}}).cell_center({0}); },
                       Error::wrong_input_in_constructor),
          "no partition");
    ChecksScope off(false);
    check(aux_grid().cell_center({1}).size() == 1, "the same with the checks off");
    return test::finish("partition cell_center");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
