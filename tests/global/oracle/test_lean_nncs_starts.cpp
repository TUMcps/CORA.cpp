// test_lean_nncs_starts - the witnesses of the falsification of verify against CORALean
//
// priv_in_initial_set, which decides whether a sampled start may be a witness, against the exact
// containment of CORALean (zonotope.containsBox, containsFacets), and priv_is_its_zonotope, which
// decides the same for a polynomial zonotope, against polyZonotope.isItsZonotope: where it holds,
// the set is its zonotope (PolyZonotope.toSet_of_isZonotopeExponents). The sampled starts only
// suggest: every one is asked by the exact test.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neurNetContrSys/falsify_runs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/neur_net_contr_sys/private/priv_starts.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using tensor::Expr;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

std::vector<Expr> aux_field(const std::vector<Expr> &x, const std::vector<Expr> &u) {
    return {x[1], u[0] - x[0]};
}

/// The exact test of CORA.cpp against the oracle's for one point; whether it holds it.
bool aux_compare(const Zonotope &X0, const Tensor &point, bool box, const std::string &what) {
    const Zonotope P(point, point.zeros_like({0, X0.dim()}));
    const bool mine = priv_in_initial_set(X0, point);
    const bool theirs = box ? lean::Zonotope(X0).contains_box(lean::Zonotope(P))
                            : lean::Zonotope(X0).contains_facets(lean::Zonotope(P));
    test::check(mine == theirs,
                what + ": " + std::to_string(mine) + " against " + std::to_string(theirs));
    return mine;
}

/// The sampled starts of a box and of a tilted set, moved inwards, and points off the sets.
void aux_starts(oracle::Random &rnd) {
    // a plant and a controller that only give the sizes
    const NonlinearSys plant(aux_field, 2, 1);
    const nn::NeuralNetwork net{
        nn::detail::Pairs{}, {{rnd.matrix(1, 2), rnd.point(1)}}, {nn::Activation::identity}};
    const NeurNetContrSys sys(plant, net, 0.1);
    Rng rng(5);
    int inside = 0, total = 0;
    for (const bool box : {true, false}) {
        const Tensor c = rnd.point(2);
        const Zonotope X0(c, box ? Tensor({{0.25, 0.0}, {0.0, 0.5}})
                                 : Tensor({{0.25, 0.125}, {-0.125, 0.5}, {0.25, 0.25}}));
        const auto [x0, u] = priv_random_starts(sys, X0, std::nullopt, 8, 0.5, rng);
        const Tensor y = priv_inward_starts(X0, x0);
        for (int64_t j = 0; j < 8; ++j) {
            const Tensor p = y.slice(0, j, j + 1).squeeze(0);
            const std::string what =
                std::string(box ? "box" : "tilted") + " start " + std::to_string(j);
            inside += aux_compare(X0, p, box, what) ? 1 : 0;
            aux_compare(X0, c + (p - c) * 1.5, box, what + " pushed out");
            ++total;
        }
    }
    test::check(inside == total, "every start moved inwards is in its set");
}

/// Polynomial zonotopes of distinct factors, of a product, a square and a repeated factor.
void aux_exponents() {
    const std::vector<Exponents> cases{{{1, 0}, {0, 1}},
                                       {{0, 1}, {1, 0}},
                                       {{1, 0}, {1, 1}},
                                       {{2, 0}, {0, 1}},
                                       {{1, 0}, {1, 0}},
                                       {{0, 0}, {0, 1}},
                                       {}};
    int holds = 0;
    for (const Exponents &E : cases) {
        const auto h = static_cast<int64_t>(E.size());
        // generators that differ, so that none is merged or dropped
        std::vector<double> g;
        g.reserve(std::size_t(2 * h));
        for (int64_t k = 0; k < 2 * h; ++k) {
            g.push_back(double(k + 1) / 8);
        }
        const PolyZonotope X(Tensor({0.0, 0.0}), Tensor::from_data(g, {h, 2}),
                             Tensor::zeros({0, 2}), E, {0, 1});
        const bool mine = priv_is_its_zonotope(X);
        test::check(mine == lean::PolyZonotope::is_its_zonotope(2, X.exponents()),
                    "is_its_zonotope of " + std::to_string(h) + " generators");
        holds += mine ? 1 : 0;
    }
    test::check(holds > 0 && holds < static_cast<int>(cases.size()), "both outcomes");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("zonotope.containsFacets", aux_starts);
    oracle::run("polyZonotope.isItsZonotope", [](oracle::Random &) { aux_exponents(); });
    return test::finish("lean nncs starts");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
