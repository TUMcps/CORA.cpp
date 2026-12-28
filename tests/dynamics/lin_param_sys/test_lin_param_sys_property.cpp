// test_lin_param_sys_property - random parametric linear systems against integrated runs
//
//   PROPERTY   at and simulate are the system of the drawn parameters; the error solution and the
//              first step with inputs that depend on the parameters hold the integrated runs; the
//              numbers of the JSON text are those of the system

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Matthias Althoff
// PROPERTY: contDynamics/@linParamSys/getfcn.m
// PROPERTY: contDynamics/@linParamSys/simulate.m
// PROPERTY: contDynamics/@linParamSys/errorSolution.m
// PROPERTY: contDynamics/@linParamSys/initReach_inputDependence.m
// PROPERTY: contDynamics/@linParamSys/private/priv_dependentHomSol.m
// PROPERTY: contDynamics/@linParamSys/private/priv_highOrderMappingMatrix.m
// PROPERTY: contDynamics/@linParamSys/display.m
// PROPERTY: contDynamics/@linParamSys/getPrintSystemInfo.m
// CORA: contDynamics/@linParamSys/getfcn.m
// CORA: contDynamics/@linParamSys/simulate.m
// CORA: contDynamics/@linParamSys/errorSolution.m
// CORA: contDynamics/@linParamSys/initReach_inputDependence.m
// CORA: contDynamics/@linParamSys/private/priv_dependentHomSol.m
// CORA: contDynamics/@linParamSys/private/priv_highOrderMappingMatrix.m
// CORA: contDynamics/@linParamSys/display.m
// CORA: contDynamics/@linParamSys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/display.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/flow_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vector = std::vector<double>;

constexpr int kParameters = 2;
constexpr double kStep = 0.1;
const alg::LinParamStandard kAlg{
    .time_step = kStep, .taylor_terms = 6, .zonotope_order = 100, .intermediate_terms = 3};

/// A(p) = C + p1 G1 + p2 G2 with the input matrix B and the offset c, as numbers.
struct Numbers {
    std::size_t n = 0;
    Vector C, G, B, c; ///< (n, n), (2, n, n), (n, 1), (n)

    /// x' = A(p) x + v.
    Vector rate(const Vector &p, const Vector &x, const Vector &v) const {
        Vector out = v;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                double a = C[i * n + j];
                for (std::size_t k = 0; k < kParameters; ++k) {
                    a += p[k] * G[(k * n + i) * n + j];
                }
                out[i] += a * x[j];
            }
        }
        return out;
    }

    /// The system of the numbers.
    LinParamSys system(ParamType type = ParamType::constant) const {
        const auto size = int64_t(n);
        return LinParamSys(Zonotope::matrix(Tensor::from_data(C, {size, size}),
                                            Tensor::from_data(G, {kParameters, size, size})),
                           Tensor::from_data(B, {size, 1}), vec(c), type);
    }
};

/// Random numbers of dimension n.
Numbers aux_random(Rng &rng, int n) {
    const auto size = std::size_t(n);
    return {size, rng.uniform(size * size, -1.0, 1.0),
            rng.uniform(kParameters * size * size, -0.3, 0.3), rng.uniform(size, -1.0, 1.0),
            rng.uniform(size, -1.0, 1.0)};
}

/// center + sum factor_k generator_k; G holds a generator per row.
Vector aux_member(const Vector &center, const Vector &G, const Vector &factors) {
    Vector x = center;
    for (std::size_t k = 0; k < factors.size(); ++k) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] += factors[k] * G[k * x.size() + i];
        }
    }
    return x;
}

/// The zonotope of the center and the generators, one per row.
Zonotope aux_zonotope(const Vector &center, const Vector &G) {
    const auto n = int64_t(center.size());
    return Zonotope(vec(center), Tensor::from_data(G, {int64_t(G.size()) / n, n}));
}

/// Factors at a corner or inside of [-1, 1]^count.
Vector aux_factors(Rng &rng, std::size_t count, bool corner) {
    Vector f = rng.uniform(count, -1.0, 1.0);
    for (double &v : f) {
        v = corner ? (v < 0 ? -1.0 : 1.0) : v;
    }
    return f;
}

/// at(p) has the matrices of p, and simulate follows them.
void aux_runs(const Numbers &N, Rng &rng, const std::string &name) {
    const std::size_t n = N.n;
    const Vector p = aux_factors(rng, kParameters, false), x0 = rng.uniform(n, -1.0, 1.0);
    const double u = rng.uniform(-1.0, 1.0);
    const LinearSys member = N.system().at(vec(p));
    // the columns of A(p) are the rates of the unit vectors
    Vector A(n * n);
    for (std::size_t j = 0; j < n; ++j) {
        Vector e(n, 0.0);
        e[j] = 1;
        const Vector column = N.rate(p, e, Vector(n, 0.0));
        for (std::size_t i = 0; i < n; ++i) {
            A[i * n + j] = column[i];
        }
    }
    check(close(member.A(), A, 1e-12) && close(*member.B(), N.B, 0) && close(*member.c(), N.c, 0),
          name + ": at");
    Vector v = N.c;
    for (std::size_t i = 0; i < n; ++i) {
        v[i] += N.B[i] * u;
    }
    const Vector end =
        test::flow([&](const Vector &x, double) { return N.rate(p, x, v); }, x0, 0.5);
    SimulationProblem problem{
        .initial_state = vec(x0).expand_dims(0), .input = vec({u}), .t_final = 0.5};
    problem.parameter = vec(p);
    const Trajectory T = N.system().simulate(problem);
    check(close(T.points_at(int64_t(T.t().size()) - 1), end, 1e-7), name + ": simulate");
}

/// The error solution holds the integrals for inputs and parameters that may change in the step.
void aux_error_solution(const Numbers &N, Rng &rng, ParamType type, const std::string &name) {
    const std::size_t n = N.n;
    const Vector center = rng.uniform(n, -1.0, 1.0), G = rng.uniform(n * n, -0.5, 0.5);
    const Zonotope R = N.system(type).error_solution(aux_zonotope(center, G), kAlg);
    for (int k = 0; k < 30; ++k) {
        Vector x(n, 0.0), p = aux_factors(rng, kParameters, k % 2 == 0);
        Vector v = aux_member(center, G, aux_factors(rng, n, k % 2 == 0));
        for (int part = 0; part < 2; ++part) {
            if (type == ParamType::varying && part == 1) {
                p = aux_factors(rng, kParameters, k % 2 == 0);
                v = aux_member(center, G, aux_factors(rng, n, k % 2 == 0));
            }
            x = test::flow([&](const Vector &y, double) { return N.rate(p, y, v); }, x, kStep / 2,
                           20);
        }
        check(R.contains(vec(x), "exact", 1e-10).all(), name + ": error solution");
    }
}

/// The first step with the input c0 + sum p_i c_i, which shares the parameters of the matrix.
void aux_input_dependence(const Numbers &N, Rng &rng, ParamType type, const std::string &name) {
    const std::size_t n = N.n;
    const Vector x0 = rng.uniform(n, -1.0, 1.0), G0 = rng.uniform(n * n, -0.2, 0.2);
    const Vector U = rng.uniform(1, -0.1, 0.1), zero(1, 0.0);
    const Vector c0 = rng.uniform(n, -1.0, 1.0), ci = rng.uniform(kParameters * n, -1.0, 1.0);
    const auto [over, at_end] = N.system(type).init_reach_input_dependence(
        aux_zonotope(x0, G0), aux_zonotope(zero, U), aux_zonotope(c0, ci), kAlg);
    for (int k = 0; k < 40; ++k) {
        const bool corner = k % 2 == 0;
        const Vector p = aux_factors(rng, kParameters, corner);
        const Vector start = aux_member(x0, G0, aux_factors(rng, n, corner));
        // u(p) + B v + c with v in U
        const double u = aux_member(zero, U, aux_factors(rng, 1, corner)).front();
        Vector v = aux_member(c0, ci, p);
        for (std::size_t i = 0; i < n; ++i) {
            v[i] += N.B[i] * u + N.c[i];
        }
        const auto rate = [&](const Vector &y, double) { return N.rate(p, y, v); };
        const double t = k % 4 < 2 ? kStep : kStep * rng.uniform(0.0, 1.0);
        check(over.contains(vec(test::flow(rate, start, t, 20)), "exact", 1e-10).all() &&
                  at_end.contains(vec(test::flow(rate, start, kStep, 20)), "exact", 1e-10).all(),
              name + ": inputs that depend on the parameters");
    }
}

/// The numbers of the JSON text are those of the center, the generators, B and c.
void aux_text(const Numbers &N, const std::string &name) {
    const std::string json = to_json(N.system());
    Vector read;
    for (std::size_t at = json.find("\"center\""); at < json.size();) {
        const char c = json[at];
        if (c == '"') {
            at = json.find('"', at + 1) + 1;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            char *end = nullptr;
            read.push_back(std::strtod(json.c_str() + at, &end));
            at = std::size_t(end - json.c_str());
        } else {
            ++at;
        }
    }
    Vector data = N.C;
    data.insert(data.end(), N.G.begin(), N.G.end());
    data.insert(data.end(), N.B.begin(), N.B.end());
    data.insert(data.end(), N.c.begin(), N.c.end());
    check(read == data, name + ": the numbers of the text");
    check(N.system().display().find(std::to_string(N.n) + " state") != std::string::npos,
          name + ": the sizes of the text");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    for (int seed = 1; seed <= 6; ++seed) {
        const Numbers N = aux_random(rng, 1 + seed % 3);
        const std::string name = "seed " + std::to_string(seed);
        test::run_case(name, [&] {
            aux_runs(N, rng, name);
            aux_text(N, name);
            for (const ParamType type : {ParamType::constant, ParamType::varying}) {
                aux_error_solution(N, rng, type, name);
                aux_input_dependence(N, rng, type, name);
            }
        });
    }
    return test::finish("lin_param_sys property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
