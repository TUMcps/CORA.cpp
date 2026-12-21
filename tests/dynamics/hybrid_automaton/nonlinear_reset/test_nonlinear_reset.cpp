// test_nonlinear_reset - NonlinearReset: construction, evaluate, jacobian, lift, synchronize
//
// On random states, inputs and sets (fixed seeds): points map by f exactly; the image of random
// points of a zonotope under random inputs of an input set lies in the enclosure of evaluate; the
// Jacobians agree with the analytic ones; lift, synchronize and resolve agree with evaluating f on
// the blocks and the bound inputs directly.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Maximilian Perschl
// CORA: hybridDynamics/@nonlinearReset/nonlinearReset.m
// CORA: hybridDynamics/@nonlinearReset/evaluate.m
// CORA: hybridDynamics/@nonlinearReset/derivatives.m
// CORA: hybridDynamics/@nonlinearReset/lift.m
// CORA: hybridDynamics/@nonlinearReset/synchronize.m
// CORA: hybridDynamics/@nonlinearReset/resolve.m
// PROPERTY: hybridDynamics/@nonlinearReset/nonlinearReset.m
// PROPERTY: hybridDynamics/@nonlinearReset/evaluate.m
// PROPERTY: hybridDynamics/@nonlinearReset/derivatives.m
// PROPERTY: hybridDynamics/@nonlinearReset/lift.m
// PROPERTY: hybridDynamics/@nonlinearReset/synchronize.m
// PROPERTY: hybridDynamics/@nonlinearReset/resolve.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::tensor::Expr;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// f(x, u) = [x0 x1 + u0, sin(x0)].
NonlinearReset aux_reset() {
    return NonlinearReset(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[0] * x[1] + u[0], tensor::sin(x[0])};
        },
        2, 1, 2);
}

/// f by hand.
std::vector<double> aux_f(double x0, double x1, double u0) { return {x0 * x1 + u0, std::sin(x0)}; }

/// A random vector (n) with entries in [lo, hi].
Tensor aux_vector(Rng &rng, int64_t n, double lo = -1.0, double hi = 1.0) {
    return Tensor::from_data(rng.uniform(std::size_t(n), lo, hi), {n});
}

/// The constructor, its checks and the evaluation of points.
void construction_and_points() {
    const NonlinearReset r = aux_reset();
    check(r.pre_state_dim() == 2 && r.post_state_dim() == 2 && r.input_dim() == 1,
          "nonlinearReset: the dimensions");
    Rng rng(11);
    for (int k = 0; k < 10; ++k) {
        const Tensor x = aux_vector(rng, 2), u = aux_vector(rng, 1);
        const std::vector<double> xv = x.data();
        check(close(r.evaluate(x, u), aux_f(xv[0], xv[1], u.data()[0]), 1e-14),
              "evaluate: points map by f");
    }
    // a batch of points with one input for all
    const Tensor X = Tensor::from_data({0.1, 0.2, 0.3, 0.4}, {2, 2});
    check(close(r.evaluate(X, vec({1.0})).reshape({4}),
                {0.02 + 1, std::sin(0.1), 0.12 + 1, std::sin(0.3)}, 1e-14),
          "evaluate: a batch of points");
    check(test::raises(
              [] {
                  (void)NonlinearReset(
                      [](const std::vector<Expr> &x, const std::vector<Expr> &) { return x; }, 2, 0,
                      3);
              },
              Error::wrong_input_in_constructor),
          "nonlinearReset: q must be the number of components");
    check(test::raises([] { (void)NonlinearReset({Expr::var(3)}, 2, 1); },
                       Error::wrong_input_in_constructor),
          "nonlinearReset: a variable beyond x and u");
}

/// evaluate of sets encloses the images of random points and inputs.
void sets_enclose_the_images() {
    Rng rng(12);
    const NonlinearReset r = aux_reset();
    for (int k = 0; k < 10; ++k) {
        const Zonotope X(aux_vector(rng, 2), Tensor::from_data(rng.uniform(6, -0.2, 0.2), {3, 2}));
        const Zonotope U(aux_vector(rng, 1), Tensor::from_data(rng.uniform(1, 0.0, 0.1), {1, 1}));
        const Zonotope Y = r.evaluate(X, U);
        const Tensor P = X.rand_point(50, rng), V = U.rand_point(50, rng);
        check(Y.contains(r.evaluate(P, V)).all(), "evaluate: the enclosure holds the images");
    }
    // without inputs the input is 0
    const Zonotope X(vec({0.5, 0.5}), Tensor::from_data({0.1, 0.0, 0.0, 0.1}, {2, 2}));
    check(r.evaluate(X).contains(r.evaluate(X.rand_point(50, rng))).all(),
          "evaluate: no input set, the input 0");
}

/// evaluate of a polynomial zonotope, a bundle and an interval encloses the images of their points,
/// and the wrong shapes are refused.
void other_sets_and_refusals() {
    Rng rng(15);
    const NonlinearReset r = aux_reset();
    const Zonotope Z(vec({0.5, 0.25}), Tensor({{0.1, 0.0}, {0.0, 0.05}}));
    const Zonotope Z2(vec({0.55, 0.3}), Tensor({{0.05, 0.1}, {0.1, 0.0}}));
    const std::vector<std::pair<std::string, Set>> sets = {
        {"a polynomial zonotope", PolyZonotope(Z)},
        {"a bundle", ZonoBundle({Z, Z2})},
        {"an interval", Interval(vec({0.4, 0.2}), vec({0.6, 0.3}))}};
    const Zonotope U(vec({0.0}), Tensor({{0.1}}));
    for (const auto &[name, S] : sets) {
        const Zonotope Y = r.evaluate(*S, U);
        const Tensor P = S->rand_point(50, rng), V = U.rand_point(50, rng);
        check(Y.contains(r.evaluate(P, V), "exact", 1e-9).all(),
              "evaluate: the image of " + name + " holds f of its points");
    }
    // the shapes: points, inputs, the set and the input set
    check(test::raises([&] { (void)r.evaluate(Tensor::zeros({3})); }, Error::dimension_mismatch),
          "evaluate: points of the wrong width");
    check(test::raises([&] { (void)r.evaluate(Tensor::zeros({4, 2}), Tensor::zeros({4, 3})); },
                       Error::dimension_mismatch),
          "evaluate: inputs of the wrong width");
    check(test::raises([&] { (void)r.evaluate(Zonotope(vec({1.0}), Tensor({{1.0}})), U); },
                       Error::dimension_mismatch),
          "evaluate: a set of the wrong dimension");
    check(test::raises([&] { (void)r.evaluate(Z, Zonotope(vec({0.0, 0.0}), Tensor::eye(2))); },
                       Error::dimension_mismatch),
          "evaluate: an input set of the wrong dimension");
    // a reset without inputs has no columns in the Jacobian of u
    const NonlinearReset autonomous(
        [](const std::vector<Expr> &x, const std::vector<Expr> &) {
            return std::vector<Expr>{x[0] * x[1], x[0] + x[1]};
        },
        2, 0, 2);
    const Jacobians J = autonomous.jacobian(vec({2.0, 3.0}));
    check(J.u.shape()[1] == 0 && close(J.x.reshape({4}), {3.0, 2.0, 1.0, 1.0}, 1e-14),
          "derivatives: no input columns, the Jacobian of x");
}

/// The Jacobians agree with the analytic ones.
void jacobians_are_exact() {
    Rng rng(13);
    const NonlinearReset r = aux_reset();
    for (int k = 0; k < 10; ++k) {
        const Tensor x = aux_vector(rng, 2), u = aux_vector(rng, 1);
        const std::vector<double> xv = x.data();
        const Jacobians J = r.jacobian(x, u);
        check(close(J.x.reshape({4}), {xv[1], xv[0], std::cos(xv[0]), 0.0}, 1e-14) &&
                  close(J.u.reshape({2}), {1.0, 0.0}, 0),
              "derivatives: the Jacobians");
    }
}

/// lift, synchronize and resolve agree with evaluating f on the blocks directly.
void compositions_agree() {
    Rng rng(14);
    const NonlinearReset r = aux_reset();
    const NonlinearReset s = LinearReset(Tensor::ones({1, 1}) * 2.0, Tensor::ones({1, 1}))
                                 .nonlinear_reset(); // x+ = 2 x + u
    const NonlinearReset kept = r.lift(4, 2, {2, 0}, {1}, true);
    const NonlinearReset sync = NonlinearReset::synchronize(
        {r.lift(4, 2, {2, 0}, {1}, false), s.lift(4, 2, {3}, {0}, false)}, {1});
    for (int k = 0; k < 20; ++k) {
        const Tensor x = aux_vector(rng, 4), u = aux_vector(rng, 2);
        const std::vector<double> xv = x.data(), uv = u.data();
        const std::vector<double> fb = aux_f(xv[2], xv[0], uv[1]);
        check(close(kept.evaluate(x, u), {fb[1], xv[1], fb[0], xv[3]}, 1e-14),
              "lift: the block by f, the rest kept");
        check(close(sync.evaluate(x, u), {fb[1], xv[1], fb[0], 2 * xv[3] + uv[0]}, 1e-14),
              "synchronize: each block by its reset, the identity state kept");
        // resolve: slot 0 reads output 0 of component 1 (3 x3), slot 1 the global input 0
        const NonlinearReset res = sync.resolve({{Expr::var(2)}, {Expr(3.0) * Expr::var(3)}},
                                                {{InputBind{1, 0}}, {InputBind{-1, 0}}});
        const Tensor g = aux_vector(rng, 1);
        check(close(res.evaluate(x, g), sync.evaluate(x, vec({3 * xv[3], g.data()[0]})), 1e-14),
              "resolve: the bound output and the global input");
    }
    check(test::raises([&] { (void)r.lift(4, 2, {0}, {1}, true); }, Error::wrong_value),
          "lift: one bind per state");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    construction_and_points();
    sets_enclose_the_images();
    other_sets_and_refusals();
    jacobians_are_exact();
    compositions_agree();
    return test::finish("nonlinear reset");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
