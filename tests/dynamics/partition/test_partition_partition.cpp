// test_partition_partition - the constructors of Partition
//
// Values by hand on a 2 x 3 grid, dimension 1 and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/@partition/partition.m
// PROPERTY: discrDynamics/@partition/partition.m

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

/// The even cut of an interval, of bounds, and given dividers.
void aux_cuts() {
    const Partition C = aux_grid();
    check(C.dividers() == std::vector<std::vector<double>>{{0, 1, 2}, {0, 1, 2, 3}}, "dividers");
    const Partition B(Tensor({{0.0, 2.0}, {0.0, 3.0}}), {2, 3});
    check(B.dividers() == C.dividers(), "bounds (n, 2)");
    const Partition D(std::vector<std::vector<double>>{{-1.0, 0.5, 4.0}});
    check(D.dim() == 1 && D.nr_of_cells() == 2, "dividers given");
    check(Partition(D).dividers() == D.dividers(), "a copy");
    // the last divider is the upper bound, also where the cut rounds
    Rng rng(1);
    for (int trial = 0; trial < 20; ++trial) {
        const double lo = rng.uniform(-3.0, 0.0), hi = rng.uniform(0.1, 3.0);
        const Partition R(Interval(Tensor({lo}), Tensor({hi})), {7});
        check(R.dividers()[0].front() == lo && R.dividers()[0].back() == hi, "the ends");
    }
}

/// The refused inputs.
void aux_errors() {
    const auto bad = [](auto make) { return raises(make, Error::wrong_input_in_constructor); };
    const Interval I(Tensor({0.0, 0.0}), Tensor({1.0, 1.0}));
    check(bad([&] { Partition(I, {2}); }), "one number per dimension");
    check(raises([&] { Partition(I, {0, 1}); }, Error::wrong_value), "no segment");
    check(bad([] { Partition(Interval::empty(1), {1}); }), "empty state space");
    check(bad([] { Partition(Interval::unbounded(1), {1}); }), "unbounded state space");
    check(bad([] { Partition(Tensor({1.0, 2.0}), {1}); }), "bounds must be (n, 2)");
    check(bad([] { Partition(std::vector<std::vector<double>>{{0.0}}); }), "one divider");
    check(bad([] { Partition(std::vector<std::vector<double>>{{1.0, 0.0}}); }), "decreasing");
    check(bad([] { Partition(std::vector<std::vector<double>>{}); }), "no dimension");
    check(raises([&] { Partition(I, {100000, 100000}); }, Error::out_of_memory), "too many cells");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_cuts();
        aux_errors();
    });
    ChecksScope off(false);
    check(aux_grid().nr_of_cells() == 6, "the same with the checks off");
    return test::finish("partition partition");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
