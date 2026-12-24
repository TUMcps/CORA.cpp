// interval_cert - the interval of a constrained zonotope from dual certificates, in floating point
//
// The bound along e_i and -e_i of c + G x over the rows C x <= d, the equalities A x = b and the
// unit box is a weak-duality bound at multipliers: y for the rows, zu and zl for the two halves of
// A x = b. The weights are clamped at 0, the residual of each factor's column is paid by the unit
// box, and the weighted right-hand sides are summed, all in a fixed order and rounded upward.
// The bound is outer for every multiplier, so a poor or wrong multiplier loosens the interval and
// never makes it unsound; all zero is the interval enclosure of the zonotope. The form without w
// takes the multipliers from the dual solutions of the linear programs of every coordinate (the
// programs only propose; zero where a program has none), and the interval is empty if the set is
// proved empty (a Farkas certificate, linprog). Not a batch.
// Without the check (linprog_checked: the default off the lean backend) the solver's verdict of
// infeasibility empties it; the bound at the multipliers is outer either way.
//
// Syntax:
//           Interval I = cut.interval_cert();
//           Interval I = cut.interval_cert(w);
//           Interval I = cut.interval_cert_tight(passes);
//           Interval J = cz.interval_cert();
//           Interval J = cz.interval_cert(w);
//
// Inputs:
//           cut - the set as a ConZonotope::Cut (single set)
//           cz - constrained zonotope (single set)
//           w - the multipliers of both ends of every coordinate (ConZonotope::Certificate)
//           passes - number of Fourier-Motzkin passes of the interval that is intersected with it
//
// Outputs:
//           I - an interval that holds the set; empty if the set is proved empty
//           J - the same interval, for the set without rows from the cut
//
// Guarantee: outer
//
// See also: interval, interval_tight, cut

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       10-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: the dual solutions of the linear programs of interval are checked by weak duality
// CORA.cpp: coracpp/conZonotope/interval_cert
// CORALean: ContSet/ConZonotope/Float/Operations/BoundDotWeights.lean
// CORALean: ContSet/Conversion/Float/Operations/ConZonotope_to_IntervalCert.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "global/blocks.h"
#include "sets/con_zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;


// The cut on the host -----------------------------------------------------------------------------

/// The cut on the host: c (n), G (n, h), the rows C (m, h) and d, the equalities A (p, h) and b.
struct Host {
    int64_t n = 0, h = 0, m = 0, p = 0;
    Vec c, G, C, d, A, b;
};

Host aux_host_cut(const ConZonotope::Cut &K) {
    // the sizes, then the values row-major
    Host H;
    H.n = K.c.shape()[0];
    H.h = K.G.shape()[0];
    H.m = K.C.shape()[0];
    H.p = K.A.shape()[0];
    H.c = K.c.data();
    H.G = priv_host_rows(K.G.matrix_transpose()); // columns (n, h), row-major
    H.C = priv_host_rows(K.C);
    H.d = priv_host_rows(K.d);
    H.A = priv_host_rows(K.A);
    H.b = priv_host_rows(K.b);
    return H;
}


// The bound ---------------------------------------------------------------------------------------

/// The dot product of two strided vectors, summed from the last term on (the upward
/// and the downward sum agree at nearest): a_0 b_0 + (a_1 b_1 + (... + 0)).
double aux_dot(const double *a, std::ptrdiff_t sa, const double *b, std::ptrdiff_t sb, int64_t k) {
    double acc = 0.0;
    for (int64_t l = k; l-- > 0;) {
        acc = a[l * sa] * b[l * sb] + acc;
    }
    return acc;
}

/// A weight made admissible: `maximum 0 w`.
double aux_clamp(double w) { return priv_float_max(0.0, w); }

/// The clamped weights of one end.
ConZonotope::CertWeights aux_clamped(const ConZonotope::CertWeights &w) {
    ConZonotope::CertWeights out;
    for (const double x : w.y) {
        out.y.push_back(aux_clamp(x));
    }
    for (const double x : w.zu) {
        out.zu.push_back(aux_clamp(x));
    }
    for (const double x : w.zl) {
        out.zl.push_back(aux_clamp(x));
    }
    return out;
}

/// The bound along the direction a at the multipliers w, `boundDotWeights`: the weighted
/// right-hand sides and the residuals R_j of the columns, the error interval (zero) added upward.
double aux_bound(const Host &H, const Vec &a, const ConZonotope::CertWeights &weights) {
    const ConZonotope::CertWeights w = aux_clamped(weights);
    const std::ptrdiff_t h = H.h;
    // a row of offset +Inf bounds nothing: taken out with its multiplier (0 * Inf is NaN)
    Vec y, C, bs;
    for (int64_t k = 0; k < H.m; ++k) {
        const double d = H.d[std::size_t(k)];
        if (std::isinf(d) && d > 0) {
            continue;
        }
        y.push_back(w.y[std::size_t(k)]);
        C.insert(C.end(), H.C.begin() + k * h, H.C.begin() + (k + 1) * h);
        bs.push_back(d + 0.0);
    }
    const int64_t m = int64_t(bs.size());
    // the residual of each factor (its up and down ends agree at nearest): R_j = max(r, -r)
    Vec R(std::size_t(H.h));
    for (int64_t j = 0; j < H.h; ++j) {
        const double ga = aux_dot(a.data(), 1, H.G.data() + j, h, H.n);
        const double cy = aux_dot(y.data(), 1, C.data() + j, h, m);
        const double azu = aux_dot(w.zu.data(), 1, H.A.data() + j, h, H.p);
        const double azl = aux_dot(w.zl.data(), 1, H.A.data() + j, h, H.p);
        const double r = ga + (-cy + (-azu + azl));
        R[std::size_t(j)] = priv_float_max(r, -r);
    }
    // the right-hand sides, each with its slack (zero) rounded up
    Vec beu(std::size_t(H.p)), bel(std::size_t(H.p));
    for (int64_t k = 0; k < H.p; ++k) {
        beu[std::size_t(k)] = H.b[std::size_t(k)] + 0.0;
        bel[std::size_t(k)] = -H.b[std::size_t(k)] + 0.0;
    }
    // the residuals summed from the last on
    double sum = 0.0;
    for (std::size_t j = R.size(); j-- > 0;) {
        sum = R[j] + sum;
    }
    const double val = aux_dot(a.data(), 1, H.c.data(), 1, H.n) +
                       (aux_dot(y.data(), 1, bs.data(), 1, m) +
                        (aux_dot(w.zu.data(), 1, beu.data(), 1, H.p) +
                         (aux_dot(w.zl.data(), 1, bel.data(), 1, H.p) + sum)));
    // the error interval's reach, a zero sum
    return val + 0.0;
}

/// The direction s e_i.
Vec aux_axis(int64_t n, int64_t i, double s) {
    Vec a(std::size_t(n), 0.0);
    a[std::size_t(i)] = s;
    return a;
}

/// The interval at the multipliers: the upper end i bounds e_i'x, the lower end i is the negated
/// bound of -e_i'x.
Interval aux_box(const Host &H, const ConZonotope::Certificate &w, const Tensor &like) {
    Vec inf(std::size_t(H.n)), sup(std::size_t(H.n));
    for (int64_t i = 0; i < H.n; ++i) {
        const std::size_t ii = std::size_t(i);
        sup[ii] = aux_bound(H, aux_axis(H.n, i, 1.0), w.up[ii]);
        inf[ii] = -aux_bound(H, aux_axis(H.n, i, -1.0), w.lo[ii]);
    }
    return {Tensor::like(like, inf, {H.n}), Tensor::like(like, sup, {H.n})};
}

/// The set as a cut without rows.
ConZonotope::Cut aux_cut(const ConZonotope &cz) {
    return {cz.c(),
            cz.generators(),
            cz.A(),
            cz.b(),
            zeros_block(cz.c().expand_dims(-1), 0, cz.nr_generators()),
            cz.c().zeros_like({0})};
}


// The programs ------------------------------------------------------------------------------------

/// The program min f'x over the rows, the equalities and the unit box; its cost is set per call.
/// The factor programs of the cut set: its rows C y <= d and A y = b in the box [-1, 1]^h, asked of
/// Polytope's programs; by hand if d holds +Inf, which the Polytope drops with its multiplier.
LinProg aux_program(const ConZonotope::Cut &K, const Host &H) {
    const bool all_finite =
        std::none_of(H.d.begin(), H.d.end(), [](double x) { return std::isinf(x) && x > 0; });
    if (all_finite) {
        const std::vector<double> lb(std::size_t(H.h), -1.0), ub(std::size_t(H.h), 1.0);
        return Polytope::LinearPrograms(Polytope(K.C, K.d, K.A, K.b), lb, ub).program();
    }
    LinProg lp;
    lp.n = int(H.h);
    lp.Aineq = H.C;
    lp.bineq = H.d;
    lp.Aeq = H.A;
    lp.beq = H.b;
    lp.lb.assign(std::size_t(H.h), -1.0);
    lp.ub.assign(std::size_t(H.h), 1.0);
    return lp;
}

/// The cost -s G_i'x of the program for max s e_i'(c + G x).
Vec aux_cost(const Host &H, int64_t i, double s) {
    Vec f;
    for (int64_t j = 0; j < H.h; ++j) {
        f.push_back(-s * H.G[std::size_t(i * H.h + j)]);
    }
    return f;
}

/// The multipliers of max s e_i'(c + G x) over the rows and the unit box, from the dual solution
/// of min -s G_i'x; none if the program has no solution.
std::optional<ConZonotope::CertWeights> aux_dual(const Host &H, const LinProgResult &r) {
    ConZonotope::CertWeights w;
    w.y.assign(std::size_t(H.m), 0.0);
    w.zu.assign(std::size_t(H.p), 0.0);
    w.zl.assign(std::size_t(H.p), 0.0);
    // without factors there is no program: the weights stay zero
    if (H.h == 0) {
        return w;
    }
    if (r.status != LinProgResult::Status::optimal) {
        return std::nullopt;
    }
    // the equality multiplier is free, split in its two halves; a non-number stays 0 (looser)
    for (std::size_t k = 0; k < r.dual_ineq.size(); ++k) {
        if (std::isfinite(r.dual_ineq[k])) {
            w.y[k] = r.dual_ineq[k];
        }
    }
    for (std::size_t k = 0; k < r.dual_eq.size(); ++k) {
        if (!std::isfinite(r.dual_eq[k])) {
            continue;
        }
        w.zu[k] = std::max(r.dual_eq[k], 0.0);
        w.zl[k] = std::max(-r.dual_eq[k], 0.0);
    }
    return w;
}


// Steps -------------------------------------------------------------------------------------------

/// The solutions of the programs for both ends of every coordinate (the costs differ only); none
/// without factors.
std::vector<LinProgResult> aux_solve_ends(const ConZonotope::Cut &K, const Host &H) {
    if (H.h == 0) {
        return {};
    }
    std::vector<Vec> costs;
    for (int64_t i = 0; i < H.n; ++i) {
        costs.push_back(aux_cost(H, i, 1.0));
        costs.push_back(aux_cost(H, i, -1.0));
    }
    return linprog(aux_program(K, H), costs, false);
}

/// Whether the set is proved empty: a Farkas certificate of its factor program.
bool aux_proved_empty(const ConZonotope::Cut &K, const Host &H) {
    return H.h > 0 && linprog(aux_program(K, H), {{}}).front().empty;
}

/// The multipliers of each end, in the order of the costs, zero where a program has no solution;
/// none if the set is proved empty.
std::optional<ConZonotope::Certificate> aux_multipliers(const ConZonotope::Cut &K, const Host &H,
                                                        const std::vector<LinProgResult> &solved) {
    ConZonotope::Certificate w;
    const ConZonotope::CertWeights zero{std::vector<double>(std::size_t(H.m), 0.0),
                                        std::vector<double>(std::size_t(H.p), 0.0),
                                        std::vector<double>(std::size_t(H.p), 0.0)};
    for (int64_t i = 0; i < H.n; ++i) {
        const std::size_t k = std::size_t(2 * i);
        auto up = aux_dual(H, H.h > 0 ? solved[k] : LinProgResult{});
        auto lo = aux_dual(H, H.h > 0 ? solved[k + 1] : LinProgResult{});
        // no solution: empty only if proved, else the zero multipliers (the zonotope's bound)
        if ((!up || !lo) && aux_proved_empty(K, H)) {
            return std::nullopt;
        }
        w.up.push_back(up.value_or(zero));
        w.lo.push_back(lo.value_or(zero));
    }
    return w;
}

/// The intersection of two nonempty intervals: the larger lower end and the smaller upper end, the
/// cert interval first; empty if they miss each other.
Interval aux_intersection(const Interval &cert, const Interval &tight, const Tensor &c) {
    Vec inf = cert.inf().data(), sup = cert.sup().data();
    const Vec tinf = tight.inf().data(), tsup = tight.sup().data();
    for (std::size_t i = 0; i < inf.size(); ++i) {
        inf[i] = priv_float_max(inf[i], tinf[i]);
        sup[i] = priv_float_min(sup[i], tsup[i]);
        if (inf[i] > sup[i]) {
            return Interval::empty(c.shape()[0]);
        }
    }
    return {Tensor::like(c, inf, {c.shape()[0]}), Tensor::like(c, sup, {c.shape()[0]})};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Cut::certificate are wrong.
void aux_check_inputs(const Tensor &c) {
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported, std::string("a single set, not a batch"));
    }
}

/// Raises if the inputs of Cut::interval_cert are wrong.
void aux_check_inputs(const ConZonotope::Cut &K, const ConZonotope::Certificate &w) {
    if (!(K.c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported, std::string("a single set, not a batch"));
    }
    // a multiplier per end of each coordinate, of the sizes of the rows
    const int64_t n = K.c.shape()[0], m = K.C.shape()[0], p = K.A.shape()[0];
    if (!(int64_t(w.up.size()) == n && int64_t(w.lo.size()) == n)) {
        CORA_FAIL(Error::dimension_mismatch, std::to_string(n) + " coordinates need " +
                                                 std::to_string(n) + " multipliers per end, got " +
                                                 std::to_string(w.up.size()) + " and " +
                                                 std::to_string(w.lo.size()));
    }
    for (const auto *ends : {&w.up, &w.lo}) {
        for (const ConZonotope::CertWeights &e : *ends) {
            if (!(int64_t(e.y.size()) == m && int64_t(e.zu.size()) == p &&
                  int64_t(e.zl.size()) == p)) {
                CORA_FAIL(Error::dimension_mismatch, "the multipliers need " + std::to_string(m) +
                                                         " values for the rows and " +
                                                         std::to_string(p) +
                                                         " for each half of the equalities");
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The multipliers and the intervals ---------------------------------------------------------------

std::optional<ConZonotope::Certificate> ConZonotope::Cut::certificate() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c);
    }

    // 1. the cut on the host
    const Host H = aux_host_cut(*this);
    // 2. a program per end of each coordinate
    const std::vector<LinProgResult> solved = aux_solve_ends(*this, H);
    // 3. the multipliers of each end
    return aux_multipliers(*this, H, solved);
}

Interval ConZonotope::Cut::interval_cert(const Certificate &w) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, w);
    }

    // 1. the cut on the host
    const Host H = aux_host_cut(*this);
    // 2. the bounds at the multipliers
    return aux_box(H, w, c);
}

Interval ConZonotope::Cut::interval_cert() const {
    // check inputs
    InputChecks checks;

    // 1. the multipliers
    const std::optional<Certificate> w = certificate();
    // 2. the interval at them, empty without
    return w ? interval_cert(*w) : Interval::empty(c.shape()[0]);
}

Interval ConZonotope::Cut::interval_cert_tight(int passes) const {
    // check inputs
    InputChecks checks;

    // 1. the two intervals
    const Interval cert = interval_cert(), tight = interval_tight(passes);
    // 2. empty if either is
    if (cert.is_empty() || tight.is_empty()) {
        return Interval::empty(c.shape()[0]);
    }
    // 3. their intersection
    return aux_intersection(cert, tight, c);
}

Interval ConZonotope::interval_cert(const Certificate &w) const {
    // 1. the messages of the cut name this call
    const cora::detail::NamedCall call("ConZonotope.interval_cert");
    // 2. via the cut
    return aux_cut(*this).interval_cert(w);
}

Interval ConZonotope::interval_cert() const {
    // 1. the messages of the cut name this call
    const cora::detail::NamedCall call("ConZonotope.interval_cert");
    // 2. via the cut
    return aux_cut(*this).interval_cert();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
