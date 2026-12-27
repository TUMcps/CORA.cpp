// test_partition_cell_intervals - the boxes of cells
//
// Values by hand on a 2 x 3 grid, dimension 1 and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/@partition/cellIntervals.m
// PROPERTY: discrDynamics/@partition/cellIntervals.m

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

/// The boxes by hand, all of them, and numbers that are no cell.
void aux_boxes() {
    const Partition C = aux_grid();
    const std::vector<Interval> one = C.cell_intervals({{3}});
    check(one.size() == 1 && close(one[0].inf(), Tensor({1.0, 1.0})) &&
              close(one[0].sup(), Tensor({2.0, 2.0})),
          "the box of cell 3");
    check(C.cell_intervals().size() == 6, "all cells by default");
    check(C.cell_intervals({{-1, 2, 6}}).size() == 1, "out of range is left out");
    check(C.cell_intervals({Cells{}}).empty(), "no cell");
}

/// The boxes cover the state space.
void aux_cover() {
    Rng rng(2);
    const Partition C = aux_grid();
    for (int trial = 0; trial < 50; ++trial) {
        const Tensor x = Tensor({rng.uniform(0.0, 2.0), rng.uniform(0.0, 3.0)});
        bool covered = false;
        for (const Interval &box : C.cell_intervals()) {
            covered = covered || box.contains(x).all();
        }
        check(covered, "a point lies in a cell");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_boxes();
        aux_cover();
    });
    check(test::raises([] { Partition({{1.0, 0.0}}).cell_intervals(); },
                       Error::wrong_input_in_constructor),
          "no partition");
    ChecksScope off(false);
    check(aux_grid().cell_intervals({{0}}).size() == 1, "the same with the checks off");
    return test::finish("partition cell_intervals");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
