// test_neural_network_verify_confirm - "sat" holds for the property as given, not for its rounding
//
// The search runs in float32, and the nearest float32 of an interval's end can lie outside it. The
// network y = x and its square, on the point interval lo = hi = 0.1 (float32: above) or 0.7
// (below): a property that only the float32 value violates is not "sat", and where the point moved
// into the interval violates it too, verify returns the moved point and its output. A point beside
// several cases is moved into each of them, in their order. A confirm function of the caller gets
// the float32 point and decides alone.

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the check of verify's counterexamples (CORA searches in the property's dtype)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;

/// The network y = x of one input, or y = x^2.
NeuralNetwork aux_network(bool square) {
    const Layer one{Tensor({{1.0}}), Tensor({0.0})};
    return {cora::nn::detail::Pairs{},
            {one, one},
            {square ? Activation::square : Activation::identity, Activation::identity}};
}

/// The cases [lo_k, hi_k], each with the unsafe set a_k y <= b_k.
NnProperty aux_property(const Vec &lo, const Vec &hi, const Vec &a, const Vec &b) {
    const auto n = int64_t(lo.size());
    NnProperty p;
    p.lo = Tensor::from_data(lo, {n, 1});
    p.hi = Tensor::from_data(hi, {n, 1});
    p.A = Tensor::from_data(a, {n, 1, 1});
    p.b = Tensor::from_data(b, {n, 1});
    for (int64_t k = 0; k < n; ++k) {
        p.poly_case.push_back(k);
    }
    return p;
}

/// The confirm check of the point x, and the point that it accepted.
std::pair<std::optional<Vec>, Vec> aux_confirm(const NeuralNetwork &nn, const NnProperty &p,
                                               double x, const ConfirmFn &confirm = {}) {
    NnProblem problem(nn, p, NnVerifyOptions(), confirm);
    auto y = problem.confirm(Tensor::from_data({x}, {1}));
    return {std::move(y), problem.confirmed};
}


// The checks --------------------------------------------------------------------------------------

/// Only the float32 value beside the interval violates the property: no counterexample.
void only_the_rounded_point_violates() {
    const NeuralNetwork nn = aux_network(false);
    // 0.1 as float32 is above it, 0.7 below it: the unsafe set begins 1e-9 beyond the interval
    const std::vector<std::pair<std::string, NnProperty>> properties{
        {"0.1", aux_property({0.1}, {0.1}, {-1.0}, {-(0.1 + 1e-9)})},
        {"0.7", aux_property({0.7}, {0.7}, {1.0}, {0.7 - 1e-9})}};
    for (const auto &[name, p] : properties) {
        const double x = double(float(p.lo.item()));
        check(p.A.item() * x <= p.b.item(), name + ": the float32 value violates the property");
        check(!aux_confirm(nn, p, x).first.has_value(), name + ": the point is not accepted");
        for (const char *refinement : {"zonotack", "crown-bab", "relu-bab"}) {
            NnVerifyOptions o;
            o.refinement_method = refinement;
            check(nn.verify(p, 5.0, o).status != "sat", name + " " + refinement + ": not sat");
        }
    }
}

/// The point moved into the interval violates the property too: it is returned, with its output.
void the_moved_point_is_returned() {
    for (const bool square : {false, true}) {
        const NeuralNetwork nn = aux_network(square);
        for (const double v : {0.1, 0.7}) {
            const NnProperty p = aux_property({v}, {v}, {-1.0}, {-0.001});
            const std::string name = std::to_string(v) + (square ? " squared" : "");
            const double out = nn.evaluate(Tensor({{v}})).item();
            const auto [y, x] = aux_confirm(nn, p, double(float(v)));
            check(y && *y == Vec{out} && x == Vec{v}, name + ": the moved point and its output");
            // the same from verify
            const NnVerifyResult r = nn.verify(p, 5.0);
            check(r.status == "sat" && r.x == Vec{v} && r.y == Vec{out}, name + ": verify's point");
        }
    }
}

/// A point beside several cases: moved into each, the first case that it violates decides.
void several_cases() {
    const NeuralNetwork nn = aux_network(false);
    const double rounded = double(float(0.1));
    // case 0 is safe at 0.1; case 1 holds the float32 value itself, which violates its set
    const NnProperty second =
        aux_property({0.1, 0.0}, {0.1, 0.2}, {-1.0, -1.0}, {-(0.1 + 1e-9), -(0.1 + 1e-9)});
    const auto [y1, x1] = aux_confirm(nn, second, rounded);
    check(y1 && x1 == Vec{rounded} && *y1 == Vec{rounded}, "the second case, its own point");
    // the sets the other way round: case 0's unsafe set holds 0.1, so its moved point is the first
    const NnProperty first = aux_property({0.1, 0.0}, {0.1, 0.2}, {-1.0, -1.0}, {-0.05, -0.05});
    const auto [y0, x0] = aux_confirm(nn, first, rounded);
    check(y0 && x0 == Vec{0.1} && *y0 == Vec{0.1}, "the first case, the point moved into it");
    // a case that the point is not beside takes no part
    const NnProperty away = aux_property({0.1, 0.5}, {0.1, 0.6}, {-1.0, -1.0}, {-0.4, -0.4});
    check(!aux_confirm(nn, away, rounded).first, "a case elsewhere gives no counterexample");
}

/// The confirm function of the caller gets the float32 point, and its answer stands.
void the_callers_check_decides() {
    const NeuralNetwork nn = aux_network(false);
    const NnProperty p = aux_property({0.1}, {0.1}, {-1.0}, {-(0.1 + 1e-9)});
    Vec seen;
    const ConfirmFn scoring = [&seen](const Vec &x) {
        seen = x;
        return std::optional<Vec>(x);
    };
    const NnVerifyResult r = nn.verify(p, 5.0, NnVerifyOptions(), scoring);
    const Vec rounded{double(float(0.1))};
    check(r.status == "sat" && r.x == rounded && seen == rounded, "the caller's rule");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    only_the_rounded_point_violates();
    the_moved_point_is_returned();
    several_cases();
    the_callers_check_decides();
    return test::finish("verify's confirm check");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
