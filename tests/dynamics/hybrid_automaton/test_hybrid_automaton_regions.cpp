// test_hybrid_automaton_regions - the regions of a hybrid automaton and its accessors
//
// Seeded properties of the lift and the intersection of invariants and guards: a lifted region
// holds a point of the joint state if the bound coordinates are in the region, an intersection
// holds the points that both regions hold, a level set stays a level set, and only a polytope
// without rows is the full space; the automaton names its locations and its dimension, and the
// problem of reach lists its fields.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       21-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA lifts and intersects any contSet; here the two classes of a Region
// PROPERTY: coracpp/hybridAutomaton/regions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "dynamics/hybrid_automaton/private/priv_regions.h"
#include "hybrid_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::tensor::Expr;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of random points per check.
constexpr int64_t kPoints = 200;

/// The box [-1, 1] x [-1, 2] as a polytope.
Polytope box() {
    return Polytope(Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
                    test::vec({1.0, 1.0, 2.0, 1.0}));
}

/// The line x0 + x1 = 0.5 as a polytope (one equation, no inequalities).
Polytope line() {
    return Polytope(Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor({{1.0, 1.0}}),
                    test::vec({0.5}));
}

/// The unit disc x0^2 + x1^2 - 1 <= 0 as a level set.
LevelSet disc() {
    return LevelSet(Expr::var(0) * Expr::var(0) + Expr::var(1) * Expr::var(1) - Expr(1.0), 2,
                    CompOp::le);
}

/// Random points (kPoints, n) with standard normal entries.
Tensor points(Rng &rng, int64_t n) {
    std::vector<double> x(std::size_t(kPoints * n));
    rng.normal(x.data(), x.size(), 1.0);
    return Tensor::from_data(x, {kPoints, n});
}

/// The mask of the points that a region holds.
std::vector<bool> holds(const Region &R, const Tensor &P) {
    const auto mask =
        std::visit([&](const auto &S) { return S.contains(P, std::string("exact"), 1e-12); }, R);
    const std::vector<double> flags = mask.tensor().data();
    std::vector<bool> out(flags.size());
    for (std::size_t i = 0; i < flags.size(); ++i) {
        out[i] = flags[i] != 0.0;
    }
    return out;
}

/// The columns cols of P (N, n) as a tensor (N, cols).
Tensor columns(const Tensor &P, const std::vector<int64_t> &cols) {
    const std::vector<double> x = P.data();
    const std::size_t n = std::size_t(P.shape()[1]);
    std::vector<double> y;
    for (int64_t i = 0; i < P.shape()[0]; ++i) {
        for (const int64_t c : cols) {
            y.push_back(x[std::size_t(i) * n + std::size_t(c)]);
        }
    }
    return Tensor::from_data(y, {P.shape()[0], int64_t(cols.size())});
}

/// A lifted polytope and a lifted level set hold a joint point iff the bound coordinates are in the
/// region.
void lift() {
    Rng rng(11);
    const std::vector<int64_t> bind = {2, 0};
    const Tensor P = points(rng, 3);
    const Tensor inner = columns(P, {2, 0});
    for (const Region &R : {Region(box()), Region(disc())}) {
        const Region L = priv_region_lift(R, 3, bind);
        check(region_dim(L) == 3, "the lifted region has the joint dimension");
        check(holds(L, P) == holds(R, inner),
              "a lifted region holds the points of its bound coordinates");
    }
}

/// The intersection of two polytopes is a polytope, any with a level set is a level set; both hold
/// the points that both regions hold.
void intersect() {
    Rng rng(5);
    const Tensor P = points(rng, 2);
    const std::vector<Region> regions = {Region(box()), Region(line()), Region(disc())};
    for (const Region &A : regions) {
        for (const Region &B : regions) {
            const Region C = priv_region_intersect(A, B);
            const bool polytopes =
                std::holds_alternative<Polytope>(A) && std::holds_alternative<Polytope>(B);
            check(std::holds_alternative<Polytope>(C) == polytopes, "the class of an intersection");
            check(region_dim(C) == 2, "the dimension of an intersection");
            const std::vector<bool> a = holds(A, P), b = holds(B, P), c = holds(C, P);
            bool ok = true;
            for (std::size_t i = 0; i < a.size(); ++i) {
                ok = ok && (c[i] == (a[i] && b[i]));
            }
            check(ok, "an intersection holds the points of both regions");
        }
    }
    // the points of the line inside the box are held by the intersection, which has an equation
    const Region BL = priv_region_intersect(Region(disc()), Region(line()));
    const Tensor on = Tensor({{0.25, 0.25}, {0.5, 0.0}, {1.5, -1.0}});
    const std::vector<bool> m = holds(BL, on);
    check(m[0] && m[1] && !m[2], "a level set with a line: the points on the line inside the disc");
}

/// Only a polytope without rows is the full space.
void fullspace() {
    const Polytope all(Tensor::zeros({0, 2}), Tensor::zeros({0}));
    check(priv_region_is_fullspace(Region(all)), "a polytope without rows is the full space");
    check(!priv_region_is_fullspace(Region(box())), "a box is not");
    check(!priv_region_is_fullspace(Region(line())), "a polytope with an equation is not");
    check(!priv_region_is_fullspace(Region(disc())), "a level set is not");
}

/// The name, the locations and the dimension of an automaton, and the fields of reach's problem.
void accessors() {
    const HybridAutomaton ball = test::hybrid::ball();
    check(ball.name() == "ball" && ball.locations().size() == 1 && ball.dim() == 2,
          "the ball: its name, one location, two states");
    const HybridAutomaton room = test::hybrid::room_heating();
    check(room.name() == "roomHeating" && room.locations().size() == 4 && room.dim() == 2,
          "the room: its name, four locations, two states");
    check(std::tuple_size_v<decltype(HybridReachProblem::fields())> == 7,
          "seven fields of the problem");
    // read through a volatile pointer: a call the compiler cannot evaluate runs, and is measured
    auto *volatile read = &HybridReachProblem::fields;
    const auto fields = read();
    check(std::string(std::get<0>(fields).name) == "initial_set" &&
              std::string(std::get<6>(fields).name) == "final_locations",
          "the names of the fields");
    HybridReachProblem problem;
    problem.t_final = 2.0;
    check(problem.*(std::get<4>(fields).member) == 2.0, "a field reads the member");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        lift();
        intersect();
        fullspace();
        accessors();
    });
    return test::finish("hybrid automaton regions");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
