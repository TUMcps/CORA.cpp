// test_lean_nonlinear_sys_poly_window - poly-adaptive's linear step against the CORALean oracle
//
// The oracle's nonlinearSys.polyWindow (LinearSys.polyWindowFloat and polyPointFloat at nearest)
// against priv_poly_window and priv_poly_point, bit for bit: the window over the step, the
// differences to its start and the set at the end with a static error (center, dependent and
// independent generators, exponents). The system is x' = A x + u, u in V, from a polynomial
// zonotope X0, for stable and oscillating matrices in two and three states, inputs with and
// without a center, and reduction factors that reduce or keep the generators. The series is
// computed in doubles on the host, so the steps run on the host backend.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/initReach_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_poly_adaptive.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The linear system, the step, the input, the start set and the static error of a case.
struct Case {
    std::string name;
    Tensor A;
    double dt;
    int taylor_terms;
    double zeta_z;
    Zonotope V;
    PolyZonotope X0, Vs;
};

/// A polynomial zonotope of the center c, the generator rows G with the exponent rows E (of the
/// identifiers 1, 2, ...) and the independent generator rows GI.
PolyZonotope aux_poly(const std::vector<double> &c, const std::vector<std::vector<double>> &G,
                      const Exponents &E, const std::vector<std::vector<double>> &GI) {
    const auto n = static_cast<int64_t>(c.size());
    const auto p = static_cast<int64_t>(E.empty() ? 0 : E[0].size());
    // the identifiers 1, ..., p and the rows of the generators
    std::vector<int64_t> ids;
    for (int64_t k = 1; k <= p; ++k) {
        ids.push_back(k);
    }
    const auto rows = [&](const std::vector<std::vector<double>> &M) {
        std::vector<double> data;
        for (const std::vector<double> &row : M) {
            data.insert(data.end(), row.begin(), row.end());
        }
        return Tensor::from_data(data, {static_cast<int64_t>(M.size()), n});
    };
    return {Tensor::from_data(c, {n}), rows(G), rows(GI), E, ids};
}

/// The systems of the test: stable, coarse (a large reduction factor), oscillating, three states.
std::vector<Case> aux_cases() {
    // the start sets and the static errors in two and three states
    const PolyZonotope X2 = aux_poly({1.0, 0.5}, {{0.1, 0.0}, {0.0, 0.05}, {0.02, 0.01}},
                                     {{1, 0}, {0, 1}, {1, 1}}, {{0.01, 0.02}});
    const PolyZonotope Vs2 = aux_poly({0.001, -0.002}, {{0.003, 0.001}, {0.0005, 0.002}},
                                      {{2, 0}, {1, 1}}, {{0.0004, 0.0}, {0.0, 0.0003}});
    const PolyZonotope X3 =
        aux_poly({0.2, -0.4, 1.0}, {{0.05, 0.0, 0.01}, {0.0, 0.04, 0.0}, {0.01, 0.01, 0.03}},
                 {{1, 0}, {0, 1}, {2, 1}}, {{0.0, 0.0, 0.005}});
    const PolyZonotope Vs3 =
        aux_poly({0.0, 0.001, -0.001}, {{0.002, 0.0, 0.001}}, {{1, 1}}, {{0.0001, 0.0002, 0.0}});
    // the cases
    return {{"stable", Tensor({{-1.0, 2.0}, {-0.5, -0.3}}), 0.01, 4, 0.0001,
             Zonotope(Tensor({0.1, -0.05}), Tensor({{0.02, 0.0}, {0.0, 0.01}})), X2, Vs2},
            {"stable, coarse", Tensor({{-1.0, 2.0}, {-0.5, -0.3}}), 0.05, 3, 0.05,
             Zonotope(Tensor({0.1, -0.05}), Tensor({{0.02, 0.0}, {0.0, 0.01}})), X2, Vs2},
            {"oscillator", Tensor({{0.0, 1.0}, {-4.0, 0.0}}), 0.02, 6, 0.0005,
             Zonotope(Tensor({0.0, 0.0}), Tensor({{0.0, 0.03}})), X2, Vs2},
            {"three states", Tensor({{-0.5, 1.0, 0.0}, {-1.0, -0.5, 0.2}, {0.0, 0.3, -2.0}}), 0.004,
             5, 0.0001,
             Zonotope(Tensor({0.0, 0.5, -0.2}), Tensor({{0.01, 0.0, 0.0}, {0.0, 0.0, 0.02}})), X3,
             Vs3}};
}

/// The window, the differences and the set at the end of a case against the oracle's.
void aux_compare(const Case &c) {
    const std::optional<PolySeries> series = PolySeries::make(c.A, c.dt, c.taylor_terms);
    test::check(series.has_value(), c.name + ": the series exists");
    if (!series) {
        return;
    }
    const PolyStart start = priv_poly_start(*series, c.X0, c.zeta_z);
    const PolyZonotope Rti = priv_poly_window(*series, c.V, start, c.zeta_z);
    const PolyZonotope Rdiff = priv_poly_differences(*series, c.V, start, c.zeta_z);
    const PolyZonotope Rtp = priv_poly_point(*series, c.V, start, c.Vs, c.zeta_z);
    const lean::PolyWindowResult theirs =
        lean::NonlinearSys::poly_window(c.A, c.dt, c.taylor_terms, c.zeta_z, c.V, c.X0, c.Vs);
    test::check(oracle::agree(c.name + " window", Rti, theirs.time_interval, true),
                c.name + ": the window");
    test::check(oracle::agree(c.name + " diff", Rdiff, theirs.diff, true),
                c.name + ": the differences");
    test::check(theirs.time_point.has_value() &&
                    oracle::agree(c.name + " end", Rtp, *theirs.time_point, true),
                c.name + ": the set at the end");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    const std::string host = backend().name();
    oracle::run("nonlinearSys.polyWindow", [&](oracle::Random &) {
        if (oracle::pass() != "lean" || host == "lean") {
            return;
        }
        // the series is in doubles: the steps on the host backend
        const BackendScope on_host(host);
        for (const Case &c : aux_cases()) {
            aux_compare(c);
        }
        // a step without positive width is none, as the op refuses it
        test::check(!PolySeries::make(aux_cases().front().A, 0.0, 4) &&
                        !PolySeries::make(aux_cases().front().A, -0.01, 4),
                    "no series for a step of no positive width");
    });
    return test::finish("priv_poly_window against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
