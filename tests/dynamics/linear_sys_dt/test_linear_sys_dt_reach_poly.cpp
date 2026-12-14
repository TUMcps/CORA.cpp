// test_linear_sys_dt_reach_poly - linearSysDT reach from a polynomial zonotope: the sets stay
//
// polynomial zonotopes with the factors of the initial set; unreduced, they enclose what the
// zonotope run encloses; mapped points of the initial set lie in them

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSysDT/reach.m
// PROPERTY: contDynamics/@linearSysDT/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstddef>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x(k+1) = [0.9 0.2; -0.2 0.9] x + [0.1; 0.2] u.
LinearSysDT aux_system() {
    return LinearSysDT(Tensor({{0.9, 0.2}, {-0.2, 0.9}}), Tensor({{0.1}, {0.2}}), std::nullopt,
                       std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, 0.1);
}

/// The box of radius 0.1 around (1, 0.5).
Zonotope aux_box() { return Zonotope(test::vec({1.0, 0.5}), Tensor({{0.1, 0.0}, {0.0, 0.1}})); }

/// The class survives, the sets equal those of the zonotope run when nothing is reduced, and the
/// points of X0 mapped without input lie in the sets.
void the_class_survives_and_encloses(const std::string &b) {
    const LinearSysDT sys = aux_system();
    const PolyZonotope X0(aux_box());
    const Zonotope U(test::vec({0.0}), Tensor({{0.1}}));
    const alg::DiscreteStandard alg{.zonotope_order = 100};
    const ReachSet<PolyZonotope> R = sys.reach(
        ReachProblem<PolyZonotope>{.initial_set = X0, .input_set = U, .t_final = 0.5}, alg);
    const ReachSet<> Z = sys.reach({.initial_set = aux_box(), .input_set = U, .t_final = 0.5}, alg);
    check(R.time_point.size() == 6 && R.time_point.back().ids() == X0.ids(),
          b + ": six polynomial zonotopes with the factors of X0");
    bool same = true;
    for (std::size_t k = 0; k < R.time_point.size(); ++k) {
        const Interval P = R.time_point[k].interval(), Q = Z.time_point[k].interval();
        same = same && test::close(P.inf(), Q.inf(), 1e-12) && test::close(P.sup(), Q.sup(), 1e-12);
    }
    check(same, b + ": the boxes of the zonotope run");
    // points of X0 under u = 0 (a point of U)
    Rng rng(2);
    Tensor x = X0.rand_point(30, rng);
    bool inside = true;
    for (const PolyZonotope &S : R.time_point) {
        inside = inside && Zonotope(S).contains(x, "exact", 1e-9).all();
        x = x.matmul(sys.A().matrix_transpose());
    }
    check(inside, b + ": the mapped points lie in the sets");
    // by name, the same sets
    const ReachSet<PolyZonotope> N =
        sys.reach(ReachProblem<PolyZonotope>{.initial_set = X0, .input_set = U, .t_final = 0.5},
                  "standard", {{"zonotope_order", 100}});
    check(test::close(N.time_point.back().generators(), R.time_point.back().generators(), 0),
          b + ": the algorithm by name");
}

/// A set of the wrong dimension is refused; with the checks off the sets are the same.
void refusals_and_the_switch() {
    const LinearSysDT sys = aux_system();
    const PolyZonotope X1(Zonotope(test::vec({1.0}), Tensor({{0.1}})));
    check(test::raises(
              [&] {
                  sys.reach(ReachProblem<PolyZonotope>{.initial_set = X1, .t_final = 0.2},
                            alg::DiscreteStandard{});
              },
              Error::dimension_mismatch),
          "reach: a set of the wrong dimension");
    const ReachProblem<PolyZonotope> problem{.initial_set = PolyZonotope(aux_box()),
                                             .t_final = 0.3};
    const ReachSet<PolyZonotope> on = sys.reach(problem, alg::DiscreteStandard{});
    ChecksScope off(false);
    const ReachSet<PolyZonotope> no = sys.reach(problem, alg::DiscreteStandard{});
    check(test::close(no.time_point.back().center(), on.time_point.back().center(), 0),
          "reach: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { the_class_survives_and_encloses(b); });
    refusals_and_the_switch();
    return test::finish("linearSysDT reach from a polynomial zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
