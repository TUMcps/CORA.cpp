// priv_contract_poly - the factor domain of a constrained polynomial zonotope, contracted
//
// The domain of the factors, [-1, 1]^p unless given, is cut to the points that can solve the rows
// -b + A x^EC = 0, in one pass. The methods are "forwardBackward" (the forward-backward contractor
// of LevelSet::tighten_domain), "linearize" (the rows in mean-value form as parallel planes, one
// linear program per bound, a bound kept only where linprog proves it), "interval" (the
// same form solved for one factor at a time), "polynomial" (box consistency with the extremal
// functions of each factor [2]) and "all" (these four in turn). A term with the coefficient 0 is
// left out of the expressions of the forward-backward contractor. Raises Error::wrong_value for an
// unknown method.
// Without the check of the programs (linprog_checked: the default off the lean backend)
// "linearize" cuts by the solver's optima, within its tolerance.
//
// Syntax:
//           std::optional<Interval> cut = priv_contract_poly(A, b, EC, p, method);
//           std::optional<Interval> cut = priv_contract_poly(A, b, EC, p, method, dom);
//
// Inputs:
//           A - the coefficients of the monomials, one row per constraint (m, q)
//           b - the right-hand sides (m)
//           EC - the exponents of the q monomials, p per column
//           p - the number of factors
//           method - the contractor:
//             "forwardBackward"   the forward-backward contractor
//             "linearize"         the mean-value form as parallel planes, a program per bound
//             "interval"          the same planes, solved for one factor at a time
//             "polynomial"        box consistency with the extremal functions of each factor
//             "all"               the four in turn
//           dom - the domain to cut (p), optional: [-1, 1]^p
//
// Outputs:
//           cut - the contracted domain (p); none if no point of it solves the rows
//
// See also: priv.h, zonotope.cpp
//
// References:
//    [1] L. Jaulin et al. "Applied Interval Analysis", 2006.
//    [2] G. Trombettoni et al. "A Box-Consistency Contractor Based on Extremal Functions", 2010.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       09-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: global/functions/helper/sets/contSet/interval/contractors/contractPoly.m
// CORA: global/functions/helper/sets/contSet/interval/contractors/contractForwardBackward.m
// CORA: global/functions/helper/sets/contSet/interval/contractors/contractInterval.m
// CORA: global/functions/helper/sets/contSet/interval/contractors/contractParallelLinearization.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "global/scalar_interval.h"
#include "sets/con_poly_zono/private/priv.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The rows and their interval evaluation ----------------------------------------------------------

using Iv = cora::detail::ScalarInterval;
/// An interval vector.
using Box = std::vector<Iv>;
/// The result of a contractor: none if the box is empty.
using MaybeBox = std::optional<Box>;


/// The rows c_j + sum_i G_ji x^E_i.
struct Rows {
    int64_t m = 0;                ///< the number of rows
    int64_t p = 0;                ///< the number of variables
    std::vector<double> c;        ///< the offsets (m)
    std::vector<double> G;        ///< the coefficients (m, q), row-major
    const Exponents *E = nullptr; ///< the exponents, one column of p entries per monomial

    /// The number of monomials.
    std::size_t q() const { return E->size(); }
    /// The coefficient of monomial i in row j.
    double g(int64_t j, std::size_t i) const { return G[std::size_t(j) * q() + i]; }
};

/// x^e of an interval for an integer e >= 0; an even power of an interval around 0 starts at 0.
Iv aux_pow(const Iv &x, int e) {
    const double a = std::pow(x.lo, e), b = std::pow(x.hi, e);
    Iv r = {std::min(a, b), std::max(a, b)};
    if (e % 2 == 0 && e != 0 && x.lo < 0 && x.hi > 0) {
        r.lo = 0;
    }
    return r;
}

/// The product of the powers x_k^e_k, the exponent of variable skip lowered by one.
Iv aux_monomial(const Box &x, const std::vector<int> &e, int64_t skip) {
    Iv r = {1, 1};
    for (std::size_t k = 0; k < e.size(); ++k) {
        const Iv f = aux_pow(x[k], e[k] - (int64_t(k) == skip ? 1 : 0));
        r = k == 0 ? f : cora::detail::times(r, f);
    }
    return r;
}

/// The interval of g times the interval x.
Iv aux_scale(double g, const Iv &x) { return cora::detail::times({g, g}, x); }

/// Row j over the box x, the monomials in the list only.
Iv aux_row(const Rows &R, int64_t j, double c, const Box &x, const std::vector<std::size_t> &ind,
           const std::vector<std::vector<int>> &E) {
    Iv f = {c, c};
    for (const std::size_t i : ind) {
        f = f + aux_scale(R.g(j, i), aux_monomial(x, E[i], -1));
    }
    return f;
}

/// All rows over the box x.
Box aux_rows(const Rows &R, const Box &x) {
    std::vector<std::size_t> all(R.q());
    for (std::size_t i = 0; i < all.size(); ++i) {
        all[i] = i;
    }
    Box f;
    for (int64_t j = 0; j < R.m; ++j) {
        f.push_back(aux_row(R, j, R.c[std::size_t(j)], x, all, *R.E));
    }
    return f;
}

/// The Jacobian of the rows over the box x (m * p, row-major).
Box aux_jacobian(const Rows &R, const Box &x) {
    Box J(std::size_t(R.m * R.p), Iv{0, 0});
    // the derivative of each monomial in each factor it contains, summed into that column
    for (int64_t i = 0; i < R.p; ++i) {
        for (std::size_t q = 0; q < R.q(); ++q) {
            const int e = (*R.E)[q][std::size_t(i)];
            if (e <= 0) {
                continue;
            }
            const Iv mono = aux_monomial(x, (*R.E)[q], i);
            for (int64_t j = 0; j < R.m; ++j) {
                Iv &Jji = J[std::size_t(j * R.p + i)];
                Jji = Jji + aux_scale(R.g(j, q) * e, mono);
            }
        }
    }
    return J;
}

/// The intersection of a and b; none if they are apart by more than the machine epsilon.
std::optional<Iv> aux_and(const Iv &a, const Iv &b) {
    const double lb = std::max(a.lo, b.lo), ub = std::min(a.hi, b.hi);
    if (!(lb - ub <= machine_eps())) {
        return std::nullopt;
    }
    return Iv{std::min(lb, ub), std::max(lb, ub)};
}

/// The point at the centers of the box.
std::vector<double> aux_center(const Box &x) {
    std::vector<double> mi;
    for (const Iv &v : x) {
        mi.push_back(0.5 * (v.lo + v.hi));
    }
    return mi;
}


// The mean value form -----------------------------------------------------------------------------

/// The mean-value form b = f(mi) - A mi + (J - A)(dom - mi) of every row, and A (m * p).
struct MeanValue {
    std::vector<double> A; ///< the Jacobian at the center (m * p)
    Box b;                 ///< the enclosure of the rows around the linearization (m)
};

/// The mean-value form of the rows over the box.
MeanValue aux_mean_value(const Rows &R, const Box &dom) {
    // the center, the Jacobian there and over the domain, and the rows at the center
    const std::vector<double> mi = aux_center(dom);
    Box pt;
    for (const double v : mi) {
        pt.push_back({v, v});
    }
    MeanValue out;
    const Box Ji = aux_jacobian(R, pt), J = aux_jacobian(R, dom), f = aux_rows(R, pt);
    for (const Iv &v : Ji) {
        out.A.push_back(v.lo);
    }
    // f(mi) - A mi, and the interval part (J - A)(dom - mi) of each row
    for (int64_t j = 0; j < R.m; ++j) {
        double Ami = 0;
        for (int64_t i = 0; i < R.p; ++i) {
            Ami += out.A[std::size_t(j * R.p + i)] * mi[std::size_t(i)];
        }
        const double base = f[std::size_t(j)].lo - Ami;
        Iv rest = {0, 0};
        for (int64_t i = 0; i < R.p; ++i) {
            const double a = out.A[std::size_t(j * R.p + i)];
            const Iv Jij = J[std::size_t(j * R.p + i)];
            const Iv d = {dom[std::size_t(i)].lo - mi[std::size_t(i)],
                          dom[std::size_t(i)].hi - mi[std::size_t(i)]};
            const Iv term = cora::detail::times({Jij.lo - a, Jij.hi - a}, d);
            rest = i == 0 ? term : rest + term;
        }
        out.b.push_back({base + rest.lo, base + rest.hi});
    }
    return out;
}


// The contractors on the rows ---------------------------------------------------------------------

/// The interval of the dtype of like with the bounds x.
Interval aux_interval(const Tensor &like, const Box &x) {
    std::vector<double> lo, hi;
    for (const Iv &v : x) {
        lo.push_back(v.lo);
        hi.push_back(v.hi);
    }
    const Shape shape = {int64_t(x.size())};
    return Interval(Tensor::like(like, lo, shape), Tensor::like(like, hi, shape));
}

/// The bounds of a nonempty interval.
Box aux_box(const Interval &I) {
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    Box x;
    for (std::size_t i = 0; i < lo.size(); ++i) {
        x.push_back({lo[i], hi[i]});
    }
    return x;
}

/// The expression c + sum_i G_i x^E_i of the monomials with G_i != 0.
tensor::Expr aux_expr(double c, const std::vector<double> &G,
                      const std::vector<std::vector<int>> &E) {
    tensor::Expr f(c);
    for (std::size_t i = 0; i < E.size(); ++i) {
        if (G[i] == 0) {
            continue;
        }
        std::optional<tensor::Expr> mono;
        for (std::size_t k = 0; k < E[i].size(); ++k) {
            if (E[i][k] > 0) {
                const tensor::Expr f_k = tensor::pow(tensor::Expr::var(int(k)), E[i][k]);
                mono = mono ? *mono * f_k : f_k;
            }
        }
        f = f + tensor::Expr(G[i]) * (mono ? *mono : tensor::Expr(1.0));
    }
    return f;
}

/// The forward-backward contractor: each row cuts the box the rows before it left.
MaybeBox aux_forward_backward(const Rows &R, const Tensor &like, const Box &dom) {
    std::vector<tensor::Expr> eq;
    for (int64_t j = 0; j < R.m; ++j) {
        std::vector<double> Gj(R.G.begin() + j * int64_t(R.q()),
                               R.G.begin() + (j + 1) * int64_t(R.q()));
        eq.push_back(aux_expr(R.c[std::size_t(j)], Gj, *R.E));
    }
    const LevelSet L(eq, R.p, std::vector<CompOp>(eq.size(), CompOp::eq));
    const std::optional<Interval> J = L.tighten_domain(aux_interval(like, dom));
    if (!J || J->is_empty()) {
        return std::nullopt;
    }
    return aux_box(*J);
}

/// The bounds of the box cut to the planes A x + b = 0, one linear program per bound.
MaybeBox aux_linearize(const Rows &R, const Box &box) {
    // the planes A x + b = 0 as the inequalities -A x <= sup b and A x <= -inf b
    const MeanValue mv = aux_mean_value(R, box);
    const int64_t n = R.p;
    LinProg lp;
    lp.n = int(n);
    for (int64_t s = 0; s < 2; ++s) {
        for (int64_t j = 0; j < R.m; ++j) {
            for (int64_t i = 0; i < n; ++i) {
                lp.Aineq.push_back((s == 0 ? -1.0 : 1.0) * mv.A[std::size_t(j * n + i)]);
            }
            lp.bineq.push_back(s == 0 ? mv.b[std::size_t(j)].hi : -mv.b[std::size_t(j)].lo);
        }
    }
    // the least and the greatest value of each factor, each program on the bounds found so far
    Box dom = box;
    for (int64_t i = 0; i < n; ++i) {
        for (int pass = 0; pass < 2; ++pass) {
            lp.f.assign(std::size_t(n), 0.0);
            lp.f[std::size_t(i)] = pass == 0 ? 1.0 : -1.0;
            lp.lb.clear();
            lp.ub.clear();
            for (const Iv &v : dom) {
                lp.lb.push_back(v.lo);
                lp.ub.push_back(v.hi);
            }
            // only a proved bound cuts the box, only a Farkas certificate empties it
            const LinProgResult q = linprog(lp);
            if (q.empty) {
                return std::nullopt;
            }
            Iv &v = dom[std::size_t(i)];
            if (pass == 0) {
                v.lo = std::max(v.lo, q.lower);
            } else {
                v.hi = std::min(v.hi, -q.lower);
            }
        }
    }
    return dom;
}

/// The box cut variable by variable by the planes A x + b = 0.
MaybeBox aux_interval_contractor(const Rows &R, const Box &box) {
    // each plane solved for one factor, the others at their bounds
    const MeanValue mv = aux_mean_value(R, box);
    Box dom = box;
    for (int64_t i = 0; i < R.p; ++i) {
        for (int64_t j = 0; j < R.m; ++j) {
            const double Aji = mv.A[std::size_t(j * R.p + i)];
            if (!(std::abs(Aji) > numerics::kContractSlope)) {
                continue;
            }
            Iv sum = mv.b[std::size_t(j)];
            for (int64_t k = 0; k < R.p; ++k) {
                if (k != i) {
                    sum = sum + aux_scale(mv.A[std::size_t(j * R.p + k)], dom[std::size_t(k)]);
                }
            }
            const double a = -sum.lo / Aji, c = -sum.hi / Aji;
            const std::optional<Iv> cut =
                aux_and(dom[std::size_t(i)], {std::min(a, c), std::max(a, c)});
            if (!cut) {
                return std::nullopt;
            }
            dom[std::size_t(i)] = *cut;
        }
    }
    return dom;
}


// The extremal functions --------------------------------------------------------------------------

/// The roots of the polynomial with the coefficients c (highest power first), as MATLAB's roots;
/// real is false if one of them is complex.
std::vector<double> aux_roots(const std::vector<double> &c, bool &real) {
    real = true;
    std::size_t first = 0, last = c.size();
    while (first < last && c[first] == 0) {
        ++first;
    }
    while (last > first && c[last - 1] == 0) {
        --last;
    }
    std::vector<double> out(c.size() - last, 0.0);
    const std::size_t d = last > first ? last - first - 1 : 0;
    if (d == 0) {
        return out;
    }
    // the eigenvalues of the companion matrix
    Eigen::MatrixXd C = Eigen::MatrixXd::Zero(Eigen::Index(d), Eigen::Index(d));
    for (std::size_t k = 1; k < d; ++k) {
        C(Eigen::Index(k), Eigen::Index(k - 1)) = 1.0;
    }
    for (std::size_t k = 0; k < d; ++k) {
        C(0, Eigen::Index(k)) = -c[first + 1 + k] / c[first];
    }
    const Eigen::EigenSolver<Eigen::MatrixXd> es(C, false);
    std::vector<double> roots;
    for (Eigen::Index k = 0; k < Eigen::Index(d); ++k) {
        real = real && es.eigenvalues()(k).imag() == 0;
        roots.push_back(es.eigenvalues()(k).real());
    }
    roots.insert(roots.end(), out.begin(), out.end());
    return roots;
}

/// The value of the polynomial with the coefficients c (highest power first) at x.
double aux_polyval(const std::vector<double> &c, double x) {
    double y = c.empty() ? 0.0 : c[0];
    for (std::size_t k = 1; k < c.size(); ++k) {
        y = x * y + c[k];
    }
    return y;
}

/// The part of the interval x where the polynomial c (highest power first) can vanish, by the
/// forward-backward contractor; none if there is none.
MaybeBox aux_poly_forward_backward(const std::vector<double> &c, const Tensor &like, const Iv &x) {
    // the monomials of the polynomial with their powers, the constant apart
    const std::size_t d = c.size() - 1;
    std::vector<double> G;
    std::vector<std::vector<int>> E;
    double c0 = 0;
    for (std::size_t k = 0; k < c.size(); ++k) {
        const int e = int(d - k);
        if (e == 0) {
            c0 = c[k];
        } else if (c[k] != 0) {
            G.push_back(c[k]);
            E.push_back({e});
        }
    }
    if (G.empty()) {
        if (c0 != 0) {
            return std::nullopt;
        }
        return Box{x};
    }
    // the forward-backward contractor on the one variable
    const LevelSet L(aux_expr(c0, G, E), 1, CompOp::eq);
    const std::optional<Interval> J = L.tighten_domain(aux_interval(like, {x}));
    if (!J || J->is_empty()) {
        return std::nullopt;
    }
    return aux_box(*J);
}

/// The new bounds [l; r] of variable index of dom for the row j, by the extremal functions.
std::optional<std::vector<double>> aux_contract_box(const Rows &R, const Tensor &like, int64_t j,
                                                    const Box &dom, int64_t index) {
    const Iv X = dom[std::size_t(index)];
    int d = 0;
    for (const std::vector<int> &col : *R.E) {
        d = std::max(d, col[std::size_t(index)]);
    }
    std::vector<double> infs(std::size_t(d) + 1, 0.0), sups(std::size_t(d) + 1, 0.0);
    infs[0] = sups[0] = R.c[std::size_t(j)];
    const bool neg = X.hi <= 0;
    // the range of the coefficient of x^k, the monomials with that power of the factor
    for (int k = 0; k <= d; ++k) {
        std::vector<std::size_t> ind;
        std::vector<std::vector<int>> E;
        for (std::size_t i = 0; i < R.q(); ++i) {
            if ((*R.E)[i][std::size_t(index)] == k) {
                ind.push_back(i);
            }
        }
        if (ind.empty()) {
            continue;
        }
        E = *R.E;
        for (const std::size_t i : ind) {
            E[i][std::size_t(index)] = 0;
        }
        const Iv g = aux_row(R, j, 0.0, dom, ind, E);
        if (k % 2 == 1 && neg) {
            infs[std::size_t(k)] += g.hi;
            sups[std::size_t(k)] += g.lo;
        } else {
            infs[std::size_t(k)] += g.lo;
            sups[std::size_t(k)] += g.hi;
        }
    }
    std::reverse(infs.begin(), infs.end());
    std::reverse(sups.begin(), sups.end());

    // the left bound: the roots of a bounding polynomial that is off at the lower end
    std::vector<double> l = {X.lo};
    const auto above_all = [](double v, const std::vector<double> &w) {
        return !w.empty() && std::all_of(w.begin(), w.end(), [&](double x) { return v > x; });
    };
    for (int which = 0; which < 2; ++which) {
        const std::vector<double> &coef = which == 0 ? infs : sups;
        const double y = aux_polyval(coef, X.lo);
        if (which == 0 ? !(y > 0) : !(y < 0)) {
            continue;
        }
        if (d < 4) {
            bool real = true;
            const std::vector<double> r = aux_roots(coef, real);
            if (!r.empty() && real && above_all(*std::min_element(r.begin(), r.end()), l)) {
                l = r;
            }
        } else if (const MaybeBox c = aux_poly_forward_backward(coef, like, X)) {
            l = {(*c)[0].lo};
        }
    }
    // the right bound: the same at the upper end, the greatest root
    double r = X.hi;
    {
        const double yi = aux_polyval(infs, X.hi), ys = aux_polyval(sups, X.hi);
        if (yi <= 0 && ys >= 0) {
            r = X.hi;
        } else if (yi > 0 || ys < 0) {
            const std::vector<double> &coef = yi > 0 ? infs : sups;
            if (d < 4) {
                bool real = true;
                const std::vector<double> rr = aux_roots(coef, real);
                if (!rr.empty() && real && *std::max_element(rr.begin(), rr.end()) < r) {
                    r = *std::max_element(rr.begin(), rr.end());
                }
            } else if (const MaybeBox c = aux_poly_forward_backward(coef, like, X)) {
                r = (*c)[0].hi;
            }
        }
    }
    l.push_back(r);
    return l;
}

/// The box cut variable by variable and row by row by the extremal functions.
MaybeBox aux_polynomial(const Rows &R, const Tensor &like, const Box &box) {
    // the new bounds of each factor from each row; a factor around 0 is split there
    Box dom = box;
    for (int64_t i = 0; i < R.p; ++i) {
        for (int64_t j = 0; j < R.m; ++j) {
            const Iv X = dom[std::size_t(i)];
            Iv res;
            if (X.lo < 0 && X.hi > 0) {
                Box lower = dom, upper = dom;
                lower[std::size_t(i)] = {X.lo, 0};
                upper[std::size_t(i)] = {0, X.hi};
                const auto r1 = aux_contract_box(R, like, j, lower, i);
                const auto r2 = aux_contract_box(R, like, j, upper, i);
                res = {*std::min_element(r1->begin(), r1->end()),
                       *std::max_element(r2->begin(), r2->end())};
            } else {
                const auto r1 = aux_contract_box(R, like, j, dom, i);
                res = {*std::min_element(r1->begin(), r1->end()),
                       *std::max_element(r1->begin(), r1->end())};
            }
            // the part of the factor inside the new bounds
            const std::optional<Iv> cut = aux_and(X, res);
            if (!cut) {
                return std::nullopt;
            }
            dom[std::size_t(i)] = *cut;
        }
    }
    return dom;
}


// The contraction ---------------------------------------------------------------------------------

/// The rows -b + A x^EC of the constraints on p factors; EC must outlive them.
Rows aux_make_rows(const Tensor &A, const Tensor &b, const Exponents &EC, int64_t p) {
    Rows R;
    R.m = A.shape()[0];
    R.p = p;
    R.E = &EC;
    R.G = A.data();
    for (const double v : b.data()) {
        R.c.push_back(-v);
    }
    return R;
}

/// The box dom after the contractors of the method, in turn, until one finds it empty.
MaybeBox aux_contract(const Rows &R, const Tensor &like, const std::string &method,
                      const Box &dom) {
    const std::vector<std::string> known = {"forwardBackward", "linearize", "interval",
                                            "polynomial", "all"};
    if (std::find(known.begin(), known.end(), method) == known.end()) {
        CORA_FAIL(Error::wrong_value, "unknown method '" + method + "'");
    }
    const bool all = method == "all";
    MaybeBox cur = dom;
    if (all || method == "forwardBackward") {
        cur = aux_forward_backward(R, like, *cur);
    }
    if (cur && (all || method == "interval")) {
        cur = aux_interval_contractor(R, *cur);
    }
    if (cur && (all || method == "linearize")) {
        cur = aux_linearize(R, *cur);
    }
    if (cur && (all || method == "polynomial")) {
        cur = aux_polynomial(R, like, *cur);
    }
    return cur;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<Interval> priv_contract_poly(const Tensor &A, const Tensor &b, const Exponents &EC,
                                           int64_t p, const std::string &method,
                                           const std::optional<Interval> &dom) {
    // 1. the rows -b + A x^EC
    const Rows R = aux_make_rows(A, b, EC, p);
    // 2. the domain of the factors after the contractors
    const MaybeBox cur =
        aux_contract(R, A, method, dom ? aux_box(*dom) : Box(std::size_t(p), Iv{-1, 1}));
    // 3. nothing is left of it
    if (!cur) {
        return std::nullopt;
    }
    // 4. the domain as an interval
    return aux_interval(A, *cur);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
