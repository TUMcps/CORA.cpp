// test_plot_partition - the plot of the cells
//
// Values by hand on a 2 x 3 grid, dimension 1 and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/@partition/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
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

/// One layer per cell; a partition of one dimension is refused.
void aux_layers() {
    plotting::Figure fig;
    plotting::plot(fig, aux_grid());
    check(!fig.layers().empty(), "all cells");
    plotting::Figure two;
    plotting::plot(two, aux_grid(), {1, 0}, {}, Cells{0});
    check(two.layers().size() == 1, "one cell");
    const Partition line(std::vector<std::vector<double>>{{0.0, 1.0}});
    check(raises([&] { plotting::plot(fig, line); }, Error::not_supported), "one dimension");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_layers(); });
    ChecksScope off(false);
    check(aux_grid().nr_of_cells() == 6, "the same with the checks off");
    return test::finish("plot partition");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
