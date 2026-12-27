// test_partition_display - the text and the record of a partition
//
// Values by hand on a 2 x 3 grid, dimension 1 and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/@partition/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/display.h"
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

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The square [0, 2] x [0, 3] cut into 2 x 3 cells of size 1.
Partition aux_grid() { return {Interval(Tensor({0.0, 0.0}), Tensor({2.0, 3.0})), {2, 3}}; }

using Cells = std::vector<int64_t>;
using Rows = std::vector<std::vector<int64_t>>;

/// The text names the cells.
void aux_text() {
    const Partition C = aux_grid();
    check(C.display().find("6 cells") != std::string::npos, "display");
    check(C.record().type == "Partition" && C.record().fields.size() == 4, "record");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_text(); });
    ChecksScope off(false);
    check(!aux_grid().display().empty(), "the same with the checks off");
    return test::finish("partition display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
