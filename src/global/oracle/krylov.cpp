// krylov - lean::Krylov, the float Krylov subspaces computed by CORALean
//
// See also: lean/request.h

// Authors:       Claude Sonnet 5.5
// Written:       12-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/krylov.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The tensor of the reply's member `key` as doubles.
cora::Tensor aux_gather(const Reply &r, const char *key) { return r.get<Tensor>(key).gather(); }

/// The members every op returns: nu, V and H.
void aux_arnoldi(const Reply &r, KrylovArnoldi &out) {
    out.nu = r.get<double>("nu");
    out.V = aux_gather(r, "V");
    out.H = aux_gather(r, "H");
}

void aux_subspace(const Reply &r, KrylovSubspace &out) {
    aux_arnoldi(r, out);
    out.order = r.get<int64_t>("order");
    out.ok = r.get<bool>("ok");
    out.bound = r.get<double>("bound");
}

KrylovCertificate aux_certificate(const Reply &r) {
    KrylovCertificate out;
    out.ok = r.get<bool>("ok");
    out.lower = r.get<double>("lower");
    out.upper = r.get<double>("upper");
    out.rate = r.get<double>("rate");
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The Arnoldi data and the bound ------------------------------------------------------------------

KrylovArnoldi Krylov::arnoldi(const cora::Tensor &A, const cora::Tensor &c, int passes,
                              double eps) {
    // the matrix, the start vector, the passes and the breakdown threshold
    const Reply r =
        ask("krylov.arnoldi",
            {{"A", Tensor::from(A)}, {"c", Tensor::from(c)}, {"passes", passes}, {"eps", eps}});
    KrylovArnoldi out;
    aux_arnoldi(r, out);
    return out;
}

KrylovBound Krylov::error_bound(const cora::Tensor &A, const cora::Tensor &c, int order, double tf,
                                double tol, double eps) {
    // as arnoldi, with the order, the time and the tolerance of the test
    const Reply r = ask("krylov.errorBound", {{"A", Tensor::from(A)},
                                              {"c", Tensor::from(c)},
                                              {"order", order},
                                              {"tf", tf},
                                              {"tol", tol},
                                              {"eps", eps}});
    // the Arnoldi data, then the factors of the bound and the test
    KrylovBound out;
    aux_arnoldi(r, out);
    out.residuals = r.get<std::vector<double>>("residuals");
    out.mu_A = r.get<double>("muA");
    out.mu_T = r.get<double>("muT");
    out.bound = r.get<double>("bound");
    out.ok = r.get<bool>("ok");
    return out;
}


// The order search and the windows --------------------------------------------------------------

KrylovSubspace Krylov::subspace(const cora::Tensor &A, const cora::Tensor &c, int k0, int step,
                                double tf, double tol, double eps, int fuel) {
    // the order search from k0 in steps of `step`
    std::vector<Operand> request{{"A", Tensor::from(A)},
                                 {"c", Tensor::from(c)},
                                 {"k0", k0},
                                 {"step", step},
                                 {"tf", tf},
                                 {"tol", tol},
                                 {"eps", eps}};
    if (fuel >= 0) {
        request.push_back({"fuel", fuel});
    }
    KrylovSubspace out;
    aux_subspace(ask("krylov.subspace", request), out);
    return out;
}

KrylovWindows Krylov::windows(const cora::Tensor &A, const cora::Tensor &c, int k0, int step,
                              double tf, double tol, double eps, double time_step, int taylor_terms,
                              int zonotope_order, int fuel) {
    // the order search and the reach options of the small system
    std::vector<Operand> request{{"A", Tensor::from(A)},
                                 {"c", Tensor::from(c)},
                                 {"k0", k0},
                                 {"step", step},
                                 {"tFinal", tf},
                                 {"tol", tol},
                                 {"eps", eps},
                                 {"timeStep", time_step},
                                 {"taylorTerms", taylor_terms},
                                 {"zonotopeOrder", zonotope_order}};
    if (fuel >= 0) {
        request.push_back({"fuel", fuel});
    }
    const Reply r = ask("krylov.windows", request);
    KrylovWindows out;
    aux_subspace(r, out);
    if (out.ok) {
        out.time_interval = r.get<std::vector<Zonotope>>("timeInterval");
        out.time_point = r.get<std::vector<Zonotope>>("timePoint");
    }
    return out;
}


// The Lyapunov weight -----------------------------------------------------------------------------

KrylovCertificate Krylov::lyapunov_certificate(const cora::Tensor &A, const cora::Tensor &P,
                                               const cora::Tensor &L, double a, double growth) {
    // the matrix, the weight, its factor, the shift and the growth
    const Reply r = ask("krylov.lyapunovCertificate", {{"A", Tensor::from(A)},
                                                       {"P", Tensor::from(P)},
                                                       {"L", Tensor::from(L)},
                                                       {"a", a},
                                                       {"growth", growth}});
    return aux_certificate(r);
}

KrylovRestarted Krylov::restarted_bound(const cora::Tensor &A, const cora::Tensor &P,
                                        const cora::Tensor &L, double a, const cora::Tensor &dt,
                                        const cora::Tensor &eps, double growth) {
    // as the certificate, with the lengths and local errors of the windows
    const Reply r = ask("krylov.restartedBound", {{"A", Tensor::from(A)},
                                                  {"P", Tensor::from(P)},
                                                  {"L", Tensor::from(L)},
                                                  {"a", a},
                                                  {"dt", Tensor::from(dt)},
                                                  {"eps", Tensor::from(eps)},
                                                  {"growth", growth}});
    KrylovRestarted out;
    static_cast<KrylovCertificate &>(out) = aux_certificate(r);
    out.windows_ok = r.get<bool>("windowsOk");
    out.bound = r.get<double>("bound");
    return out;
}

KrylovWindowBound Krylov::window_bound(const cora::Tensor &A, const cora::Tensor &P,
                                       const cora::Tensor &L, double a, const cora::Tensor &dt,
                                       const cora::Tensor &eps, double g, double length,
                                       double growth) {
    // as the restarted bound, with the next window's error and the Gershgorin carry
    const Reply r = ask("krylov.windowBound", {{"A", Tensor::from(A)},
                                               {"P", Tensor::from(P)},
                                               {"L", Tensor::from(L)},
                                               {"a", a},
                                               {"dt", Tensor::from(dt)},
                                               {"eps", Tensor::from(eps)},
                                               {"g", g},
                                               {"length", length},
                                               {"growth", growth}});
    KrylovWindowBound out;
    static_cast<KrylovCertificate &>(out) = aux_certificate(r);
    out.windows_ok = r.get<bool>("windowsOk");
    out.bound = r.get<double>("bound");
    out.carry = r.get<double>("carry");
    return out;
}


// Scaling -----------------------------------------------------------------------------------------

std::vector<int64_t> balance_scale(const cora::Tensor &A, const cora::Tensor &vectors,
                                   const cora::Tensor &C, double horizon) {
    const Reply r = ask(
        "linearSys.balanceScale",
        {{"A", Tensor(A)}, {"vectors", Tensor(vectors)}, {"C", Tensor(C)}, {"horizon", horizon}});
    return r.get<std::vector<int64_t>>("exponents");
}

std::optional<ScaledSystem> scaled_system(const cora::Tensor &A, const cora::Tensor &vectors,
                                          const cora::Tensor &C,
                                          const std::vector<int64_t> &exponents) {
    const Reply r = ask("linearSys.scaledSystem", {{"A", Tensor(A)},
                                                   {"vectors", Tensor(vectors)},
                                                   {"C", Tensor(C)},
                                                   {"exponents", exponents}});
    if (!r.get<bool>("exact")) {
        return std::nullopt;
    }
    return ScaledSystem{aux_gather(r, "A"), aux_gather(r, "vectors"), aux_gather(r, "C")};
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
