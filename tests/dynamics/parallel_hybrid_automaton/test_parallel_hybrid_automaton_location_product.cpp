// test_parallel_hybrid_automaton_location_product - the location of a location tuple
//
// The products of the thermostats equal the locations of the flat automaton built by hand: the
// same flow, offset and targets.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Johann Schoepfer, Niklas Kochdumper, Mark Wetzlinger, Maximilian Perschl
// CORA: hybridDynamics/@parallelHybridAutomaton/locationProduct.m
// PROPERTY: hybridDynamics/@parallelHybridAutomaton/locationProduct.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "parallel_hybrid_automaton_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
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

/// Every product equals the flat location of the same index.
void product_equals_flat() {
    const ParallelHybridAutomaton P = test::thermostats();
    const HybridAutomaton F = test::flat();
    Rng rng(4);
    // random tuples (each index drawn from the four)
    for (const double draw : rng.uniform(8, 0.0, 4.0)) {
        const auto i = std::min<int64_t>(int64_t(draw), 3);
        const Location L = P.location_product(P.location_tuple(i));
        const Location &G = F.locations()[std::size_t(i)];
        const auto &sys = std::get<LinearSys>(L.flow());
        check(close(sys.A(), std::get<LinearSys>(G.flow()).A(), 0) && close(L.c(), G.c(), 0) &&
                  L.transitions().size() == 2 &&
                  L.transitions()[0].target() == G.transitions()[0].target() &&
                  L.transitions()[1].target() == G.transitions()[1].target(),
              "locationProduct: the flow and the targets of the flat location");
    }
}


/// The product of nonlinear flows is a location with the merged nonlinear flow: x' = -x^2 and
/// y' = -y + x (x the output of the first), as the flow of a location of the product.
void nonlinear_product() {
    using tensor::Expr;
    const NonlinearSys nl(
        [](const std::vector<Expr> &x) { return std::vector<Expr>{Expr(-1.0) * x[0] * x[0]}; }, 1);
    const HybridAutomaton H1("H1", {Location("l", test::half({1}, 5), {}, nl)});
    const HybridAutomaton H2(
        "H2", {Location("l", test::half({1}, 5), {}, LinearSys(test::m1(-1), test::m1(1)))});
    const ParallelHybridAutomaton P("p", {H1, H2}, {{}, {InputBind{0, 0}}});
    const Location L = P.location_product({0, 0});
    const NonlinearSys &sys = std::get<NonlinearSys>(L.flow());
    Rng rng(5);
    bool same = true;
    for (int k = 0; k < 10; ++k) {
        const std::vector<double> x = rng.uniform(2, -2.0, 2.0);
        same = same && close(sys.dynamics(test::vec({x[0], x[1]})),
                             test::vec({-x[0] * x[0], -x[1] + x[0]}), 1e-14);
    }
    check(same, "locationProduct: the nonlinear flow of the product");
}

/// A tuple out of range is refused; with the checks off a valid one gives the same location.
void checks() {
    const ParallelHybridAutomaton P = test::thermostats();
    check(test::raises([&] { (void)P.location_product({2, 0}); }, Error::wrong_value),
          "locationProduct: a tuple out of range");
    ChecksScope off(false);
    check(P.location_product({1, 1}).transitions().size() == 2,
          "locationProduct: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    product_equals_flat();
    nonlinear_product();
    checks();
    return test::finish("parallel hybrid automaton: locationProduct");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
