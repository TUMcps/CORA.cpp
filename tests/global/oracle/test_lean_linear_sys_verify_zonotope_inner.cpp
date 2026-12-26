// test_lean_linear_sys_verify_zonotope_inner - verdicts that the inner sets of verify lead to
//
// The zonotope algorithm of verify seeks a witness of a violation where the inner approximation of
// a step leaves the safe set or meets the unsafe one. A wrong inner set, or a witness sought for
// another specification, spends the search at a step without a violation and leaves the run
// undecided. Here on halfspaces and corners that a damped rotation passes by a little: the verdict
// of LinearSys.verifyZonotopeRunFloat on the grids and the witnesses of the run is the known one,
// and that of verify.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/private/priv_verifyRA_zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Halfspaces cos(angle) x_1 + sin(angle) x_2 <= b, as a safe or an unsafe set, each written with
/// both sides times `scale`.
struct Spec {
    std::vector<double> angles, b;
    bool safe;
    double scale = 1.0;

    /// The rows as a matrix, and the offsets.
    Tensor rows() const {
        std::vector<double> a;
        // a normal along an axis has one entry
        const auto entry = [&](double x) { return std::abs(x) < 1e-12 ? 0.0 : scale * x; };
        for (const double angle : angles) {
            a.insert(a.end(), {entry(std::cos(angle)), entry(std::sin(angle))});
        }
        return Tensor::from_data(a, {int64_t(angles.size()), 2});
    }
    Tensor offsets() const { return Tensor::from_data(b, {int64_t(b.size())}) * scale; }
};

/// The largest value of cos(angle) x_1 + sin(angle) x_2 up to t_final over the runs of the rotation
/// from the box of radius 0.1 about (1, 0), at 401 times.
double aux_support(double angle, double t_final) {
    double largest = -10.0;
    for (int k = 0; k <= 400; ++k) {
        const double t = t_final * k / 400, decay = std::exp(-0.5 * t);
        const double w1 = decay * std::cos(angle + 2 * t), w2 = decay * std::sin(angle + 2 * t);
        largest = std::max(largest, w1 + 0.1 * (std::abs(w1) + std::abs(w2)));
    }
    return largest;
}

/// verify of the rotation against the specifications, and the oracle's verdict on the grids and
/// witnesses of its run: both violated.
void aux_violated(const std::string &name, const std::vector<Spec> &specs, double t_final) {
    const Tensor A({{-0.5, 2.0}, {-2.0, -0.5}}), B({{0.0}, {0.0}}), I = Tensor::eye(2);
    const Zonotope R0(Tensor({1.0, 0.0}), I * 0.1), U(Tensor({0.0}), Tensor::zeros({0, 1}));
    // 1. the run and its trace
    std::vector<Specification> mine;
    std::vector<lean::VerifyZonotopeSpec> theirs;
    for (const Spec &s : specs) {
        const Polytope P(s.rows(), s.offsets());
        mine.push_back(s.safe ? Specification::safe_set(P) : Specification::unsafe_set(P));
        theirs.push_back({s.safe, s.rows(), s.offsets().expand_dims(-1)});
    }
    VerifyZonotopeTrace trace;
    const VerifyResult r =
        priv_verify_ra_zonotope(LinearSys(A, B, I), R0, U, t_final, mine, &trace);
    // 2. its grids and witnesses in the oracle's form
    std::vector<std::vector<lean::VerifyZonotopeGridStep>> passes;
    for (const std::vector<VerifyGridStep> &grid : trace.passes) {
        passes.emplace_back();
        passes.back().reserve(grid.size());
        for (const VerifyGridStep &g : grid) {
            passes.back().push_back({g.dt, g.full, g.budget});
        }
    }
    std::vector<lean::VerifyZonotopeWitness> witnesses;
    witnesses.reserve(trace.witnesses.size());
    for (const VerifyZonoWitness &w : trace.witnesses) {
        witnesses.push_back({int64_t(w.spec), w.t, Tensor::from_data(w.b, {int64_t(w.b.size()), 1}),
                             Tensor::from_data(w.beta, {int64_t(w.beta.size()), 1})});
    }
    // 3. the verdicts
    const std::optional<bool> verdict = lean::LinearSys(A, B, I).verify_zonotope_run(
        R0.center().expand_dims(-1), R0.generators().matrix_transpose(), U.center().expand_dims(-1),
        Tensor::zeros({1, 0}), theirs, passes, witnesses, t_final, std::nullopt, trace.speed);
    test::check(verdict.has_value() && !*verdict, name + ": the oracle confirms a witness");
    test::check(r.falsification.has_value(), name + ": verify falsifies");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linearSys.verifyZonotopeRun", [](test::oracle::Random &) {
        const double pi = std::acos(-1.0), T = 0.25;
        // left by 0.01: safe halfspaces, and the same line as an unsafe halfspace
        for (int k = 0; k < 16; ++k) {
            const double angle = k * pi / 8 + 0.1, b = aux_support(angle, T) - 0.01;
            const std::string at = " at " + std::to_string(k);
            aux_violated("safe" + at, {{{angle}, {b}, true}}, T);
            aux_violated("unsafe" + at, {{{angle + pi}, {-b}, false}}, T);
        }
        // along the axes, also in rows that are not of length 1
        for (const double scale : {1.0, 100.0}) {
            const std::string at = " times " + std::to_string(int(scale));
            aux_violated("safe along x_1" + at,
                         {{{0.0}, {aux_support(0.0, T) - 0.01}, true, scale}}, T);
            aux_violated("unsafe along x_2" + at,
                         {{{-pi / 2}, {0.01 - aux_support(pi / 2, T)}, false, scale}}, T);
        }
        // unsafe corners that some runs enter
        for (const int k : {0, 1, 6, 7, 8, 14, 15}) {
            const double angle = k * pi / 8 + 0.1, open = 0.6;
            const double b = (aux_support(angle, T) - 0.3) * std::cos(open);
            aux_violated("corner at " + std::to_string(k),
                         {{{angle + pi + open, angle + pi - open}, {-b, -b}, false}}, T);
        }
        // the violated specification before and after others that hold, more than there are steps
        const Spec holds{{0.0}, {10.0}, true};
        for (const std::size_t place : {std::size_t(0), std::size_t(1), std::size_t(39)}) {
            std::vector<Spec> specs(40, holds);
            specs[place] = {{-pi / 4}, {aux_support(-pi / 4, T) - 0.05}, true};
            aux_violated("specification " + std::to_string(place), specs, T);
        }
    });
    return test::finish("lean linearSys verify zonotope inner");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
