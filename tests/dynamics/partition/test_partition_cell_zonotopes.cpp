// test_partition_cell_zonotopes - the boxes of cells as zonotopes
//
// Values by hand on a 2 x 3 grid, dimension 1 and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/@partition/cellZonotopes.m
// PROPERTY: discrDynamics/@partition/cellZonotopes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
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

/// Each zonotope holds the corners of its box.
void aux_sets() {
    const Partition C = aux_grid();
    const std::vector<Zonotope> sets = C.cell_zonotopes({{5, 0}});
    check(sets.size() == 2 && sets[0].contains(Tensor({2.0, 3.0}), "exact", 1e-9).all() &&
              sets[1].contains(Tensor({0.0, 0.0}), "exact", 1e-9).all(),
          "the corners");
    check(C.cell_zonotopes().size() == 6, "all cells by default");
}

/// Random inputs from a fixed seed.
void aux_random() {
    Rng rng(4);
    const Partition C = aux_grid();
    for (int trial = 0; trial < 20; ++trial) {
        const auto k = int64_t(rng.uniform(0.0, 6.0));
        const Tensor x = C.cell_intervals({{k}})[0].rand_point(1, "standard", rng).squeeze(0);
        check(C.cell_zonotopes({{k}})[0].contains(x, "exact", 1e-9).all(), "a point of the box");
    }
    check(
        raises([] { Partition({{1.0, 0.0}}).cell_zonotopes(); }, Error::wrong_input_in_constructor),
        "no partition, no sets");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_sets(); });
    test::for_each_backend([](const std::string &) { aux_random(); });
    ChecksScope off(false);
    check(aux_grid().cell_zonotopes({{0}}).size() == 1, "the same with the checks off");
    return test::finish("partition cell_zonotopes");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
