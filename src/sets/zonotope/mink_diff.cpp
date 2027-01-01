// mink_diff - the Minkowski difference of a zonotope and a zonotope, an interval or a point
//
// "inner" (the default) and "exact" solve linear programs for factors of the minuend's
// generators such that Zres + S lies in Z (exact for two dimensions or when the generators of
// both are aligned); "outer" contains the difference. "inner:conZonotope" computes the difference
// exactly as a constrained zonotope, the intersection of Z - c2 shifted by g and by -g for every
// generator g of S in turn [2], and encloses a box of factors from inside; the number of factors
// doubles with every generator of S. In two dimensions every method takes the exact one. There is
// no least squares method on the facets: its result is not inner (docs/cora-differences.md). An
// interval is enclosed by a zonotope. A difference that is empty raises Error::empty_set, and so
// does a minuend that is not full-dimensional. The linear programs have no gradient:
// Error::not_supported where one is asked for. Not a batch.
//
// Syntax:
//           Zres = Z.mink_diff(S);
//           Zres = Z.mink_diff(S, method);
//           Zres = Z.mink_diff(I, method);
//           Zres = Z.mink_diff(p, method);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           S - the subtrahend: a zonotope of dimension n
//           I - the subtrahend: an interval of dimension n, with a warning
//           p - the subtrahend: a point (n)
//           method - how the difference is computed (optional):
//             "inner" (default)          a linear program: Zres + S lies in Z
//             "exact"                    the same linear program
//             "outer"                    a zonotope that contains the difference
//             "outer:coarse"             a coarser outer enclosure
//             "inner:conZonotope"        inside the exact difference as a constrained zonotope [2]
//             "inner:RaghuramanKoeln"    Error::not_supported
//             "outer:scaling"            Error::not_supported
//
// Outputs:
//           Zres - the zonotope with center c - c2 and the generators of Z scaled; of
//             "inner:conZonotope" one with another center and other generators
//
// See also: plus, contains
//
// References:
//    [1] M. Althoff. "On computing the Minkowski difference of zonotopes", arXiv:1512.02794, 2015.
//    [2] V. Raghuraman, J. P. Koeln. "Set operations and order reductions for constrained
//        zonotopes", Automatica 139, 2022, 110204.

// Authors:       Claude Opus 5.5, Claude Opus 5.6, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@zonotope/minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/methods.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/blocks.h"
#include "global/format.h"
#include "sets/con_zonotope/private/priv_held.h"
#include "sets/zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

[[noreturn]] void aux_empty(const std::string &why) {
    CORA_FAIL(Error::empty_set, why + " and CORA.cpp has no empty set yet");
}

/// Whether the generators of both are the same up to a common scaling: the same shape, and equal
/// columns after dividing by the longest.
bool aux_are_aligned(const Tensor &Gmin, const Tensor &Gsub) {
    if (Gmin.shape() != Gsub.shape()) {
        return false;
    }
    const double norm_min = Gmin.vector_norm(Tensor::Norm::two, -2).max().item(),
                 norm_sub = Gsub.vector_norm(Tensor::Norm::two, -2).max().item();
    if (within_tol(norm_min, 0) && within_tol(norm_sub, 0)) {
        return true;
    }
    if (within_tol(norm_min, 0) || within_tol(norm_sub, 0)) {
        return false;
    }
    return (Gmin / norm_min - Gsub / norm_sub).abs().max().item() <= machine_eps(Gmin.dtype());
}


// The programs ------------------------------------------------------------------------------------

/// A matrix on the host, row-major.
struct HostMatrix {
    int64_t rows = 0, cols = 0;
    std::vector<double> data;
};

HostMatrix aux_host(const Tensor &T) { return {T.shape()[0], T.shape()[1], T.data()}; }

/// The program min f'x with A x <= b (rows of A given as `rows`) and free x; the minimizer, or
/// nothing if there is none.
std::optional<std::vector<double>> aux_solve(const std::vector<double> &f, const HostMatrix &A,
                                             const std::vector<double> &b, double *fval = nullptr) {
    LinProg lp;
    lp.n = int(A.cols);
    lp.f = f;
    lp.Aineq = A.data;
    lp.bineq = b;
    const LinProgResult r = linprog(linprog_scale_rows(lp), false);
    if (r.status != LinProgResult::Status::optimal) {
        return std::nullopt;
    }
    if (fval) {
        *fval = r.fval;
    }
    return r.x;
}

/// The factors alpha, a row (1, m), of the minuend's generators that the method picks. The facets
/// are C (k, n) and their offsets K_new (2k, 1) with the subtrahend taken off; the slack of the
/// first half d of a set of offsets is d - C c + C c2.
Tensor aux_scalings(const std::string &method, const Zonotope &minuend, const Zonotope &subtrahend,
                    const Tensor &C, const Tensor &K_new) {
    // constants in its place would leave the factors out of the gradient without a message
    if (C.requires_grad() || K_new.requires_grad()) {
        CORA_FAIL(Error::not_supported,
                  "the linear program of this method has no gradient; detach the sets, or take "
                  "sets with aligned generators and the method 'exact'");
    }
    const Tensor &Gm = minuend.generators().matrix_transpose();
    const int64_t k = C.shape()[0], m = Gm.shape().back(), n = C.shape()[1];
    const Tensor A_abs = C.matmul(Gm).abs();
    const HostMatrix A = aux_host(A_abs);
    const auto slack = [&](const Tensor &d) {
        return d.slice(0, 0, k) - C.matmul(minuend.center().expand_dims(-1)) +
               C.matmul(subtrahend.center().expand_dims(-1));
    };
    const auto row = [&](const std::vector<double> &alpha) {
        return Tensor::like(Gm, alpha, {1, m});
    };

    std::vector<double> f = Gm.vector_norm(Tensor::Norm::two, -2).data();
    // the rows of [sign A_abs; -I] and the vector [sign delta; 0]
    const auto stacked = [&](double sign, const std::vector<double> &delta) {
        HostMatrix S{k + m, m, std::vector<double>((k + m) * m, 0.0)};
        std::vector<double> b(k + m, 0.0);
        for (int64_t i = 0; i < k; ++i) {
            for (int64_t j = 0; j < m; ++j) {
                S.data[i * m + j] = sign * A.data[i * m + j];
            }
            b[i] = sign * delta[i];
        }
        for (int64_t j = 0; j < m; ++j) {
            S.data[(k + j) * m + j] = -1.0;
        }
        return std::make_pair(S, b);
    };
    if (method == "inner" || method == "exact") {
        for (double &x : f) {
            x = -x;
        }
        const auto [S, b] = stacked(1.0, slack(K_new).data());
        if (const auto alpha = aux_solve(f, S, b)) {
            return row(*alpha);
        }
        aux_empty("the inner approximation does not exist");
    }
    // "outer": each offset tightened to its row's maximum over the polytope; "outer:coarse" not
    Tensor offsets = K_new;
    if (method == "outer") {
        const HostMatrix H = aux_host(Tensor::concat({C, C.negative()}, 0));
        const std::vector<double> K = K_new.data();
        std::vector<double> tight(2 * k);
        for (int64_t i = 0; i < 2 * k; ++i) {
            std::vector<double> objective(n);
            for (int64_t j = 0; j < n; ++j) {
                objective[j] = -H.data[i * n + j];
            }
            double fval = 0;
            if (!aux_solve(objective, H, K, &fval)) {
                aux_empty("the difference is empty");
            }
            tight[i] = -fval;
        }
        offsets = Tensor::like(K_new, tight, {2 * k, 1});
    }
    const auto [S, b] = stacked(-1.0, slack(offsets).data());
    if (const auto alpha = aux_solve(f, S, b)) {
        return row(*alpha);
    }
    aux_empty("the outer approximation has no solution");
}


// The algorithms ----------------------------------------------------------------------------------

/// The generators of the minuend scaled so that the difference fits
/// the facets.
Zonotope aux_mink_diff_zono(const Zonotope &minuend, const Zonotope &subtrahend,
                            const std::string &method) {
    const Zonotope compacted = minuend.compact();
    const Tensor C = priv_zonotope_facet_normals(compacted);
    const Tensor &Gm = minuend.generators().matrix_transpose(),
                 &cm = minuend.center().expand_dims(-1);
    const Tensor &Gs = subtrahend.generators().matrix_transpose(),
                 &cs = subtrahend.center().expand_dims(-1);
    // the offsets of the facets of the minuend, and what the subtrahend takes off them
    const Tensor Cc = C.matmul(cm),
                 width = C.matmul(compacted.generators().matrix_transpose()).abs_sum();
    const Tensor K = Tensor::concat({Cc + width, Cc.negative() + width}, 0);
    const Tensor H = Tensor::concat({C, C.negative()}, 0);
    Tensor delta_K = H.matmul(cs);
    for (int64_t i = 0; i < Gs.shape().back(); ++i) {
        delta_K = delta_K + H.matmul(Gs.slice(-1, i, i + 1)).abs();
    }

    const Tensor alpha = aux_scalings(method, minuend, subtrahend, C, K - delta_K);
    const Tensor scaled = Gm.multiply(alpha);
    // the generators that came out exactly zero are dropped
    const Tensor values = scaled.detach();
    const Tensor kept = values.not_equal(values.zeros_like()).any(-2);
    return Zonotope((cm - cs).squeeze(-1),
                    (priv_select_generators(scaled, kept.nonzero(), -1)).matrix_transpose());
}

/// A zonotope inside a constrained zonotope: of the factors p + T y that satisfy A x = b, the box
/// of y inside [-1, 1]^m whose half-widths, weighted by the squared lengths of the generators G' T,
/// have the largest sum.
Zonotope aux_inner_zonotope(const ConZonotope &cz) {
    const Tensor G = cz.generators().matrix_transpose(), b = cz.b().expand_dims(-1);
    const Tensor p = cz.A().pinv().matmul(b), T = null_space(cz.A()), GT = G.matmul(T);
    const int64_t k = T.shape()[1];
    // the rows N y + |N| r <= 1 - [p; -p] and -r <= 0 of the program in (y, r)
    const Tensor N = Tensor::concat({T, T.negative()}, 0), zero = T.zeros_like({k, k});
    const Tensor rows = Tensor::concat(
        {Tensor::concat({N, N.abs()}, -1), Tensor::concat({zero, T.eye_like(k).negative()}, -1)},
        0);
    const Tensor bound = Tensor::concat({1.0 - p, 1.0 + p, T.zeros_like({k, 1})}, 0);
    const Tensor weight = GT.multiply(GT).sum(0);
    std::vector<double> f = weight.negative().data();
    f.insert(f.begin(), std::size_t(k), 0.0);
    const std::optional<std::vector<double>> x = aux_solve(f, aux_host(rows), bound.data());
    if (!x) {
        aux_empty("the difference is empty");
    }
    // the center and the half-widths of the box, and its image
    const Tensor solution = Tensor::like(G, *x, {2 * k, 1});
    const Tensor y = solution.slice(0, 0, k), r = solution.slice(0, k, 2 * k);
    const Tensor center = cz.c() + G.matmul(p + T.matmul(y)).squeeze(-1);
    return Zonotope(center, GT.matrix_transpose().multiply(r.maximum(r.zeros_like())));
}

/// The difference as a constrained zonotope, enclosed from inside: (Z + g) n (Z - g) for every
/// generator g of the subtrahend in turn.
Zonotope aux_mink_diff_con_zonotope(const Zonotope &minuend, const Zonotope &subtrahend) {
    if (minuend.center().requires_grad() || minuend.generators().requires_grad() ||
        subtrahend.center().requires_grad() || subtrahend.generators().requires_grad()) {
        CORA_FAIL(Error::not_supported,
                  "the linear program of this method has no gradient; detach the sets");
    }
    ConZonotope cz = ConZonotope(minuend).plus(-subtrahend.center());
    for (int64_t j = 0; j < subtrahend.nr_generators(); ++j) {
        const Tensor g = subtrahend.generators().slice(0, j, j + 1).squeeze(0);
        cz = cz.plus(g).intersect(cz.plus(-g));
    }
    return aux_inner_zonotope(cz);
}


// The options -------------------------------------------------------------------------------------

/// Raises if the method is refused: a method that is not in the list.
void aux_check_inputs(const std::string &method) {
    // the methods of the table, and the ones that are refused with their own error
    if (methods::zonotope_mink_diff().has(method) || method == "outer:scaling" ||
        method == "inner:RaghuramanKoeln") {
        return;
    }
    CORA_FAIL(Error::wrong_value,
              ("the method must be one of exact, inner, outer, outer:coarse, "
               "outer:scaling, inner:conZonotope, inner:RaghuramanKoeln, got '" +
               method + "'"));
}

/// The difference of two zonotopes, after the checks.
Zonotope aux_mink_diff(const Zonotope &minuend, const Zonotope &subtrahend,
                       const std::string &method) {
    if (subtrahend.nr_generators() == 0) {
        return minuend - subtrahend.center();
    }
    if (!priv_zonotope_full_dim_tolerance(minuend.generators(),
                                          resolve_tol(std::nullopt, minuend.center().dtype()))) {
        if (priv_zonotope_full_dim_tolerance(
                subtrahend.generators(), resolve_tol(std::nullopt, subtrahend.center().dtype()))) {
            aux_empty("the difference of a flat set and a full-dimensional one is empty");
        }
        CORA_FAIL(Error::not_supported, "a minuend that is not full-dimensional is not supported");
    }
    // two dimensions always take the exact algorithm
    const std::string used = minuend.dim() == 2 ? "exact" : method;
    if (used == "inner:conZonotope") {
        return aux_mink_diff_con_zonotope(minuend, subtrahend);
    }
    if (used == "inner:RaghuramanKoeln" || used == "outer:scaling") {
        CORA_FAIL(Error::not_supported, "the method '" + used + "' is not supported");
    }
    if (used != "exact") {
        return aux_mink_diff_zono(minuend, subtrahend, used);
    }
    if (aux_are_aligned(minuend.generators().matrix_transpose(),
                        subtrahend.generators().matrix_transpose())) {
        // the subtraction needs a factor of at most 1 (CORALean minkDiffAligned_not_inner)
        const double norm_min =
                         minuend.generators().vector_norm(Tensor::Norm::two, -1).max().item(),
                     norm_sub =
                         subtrahend.generators().vector_norm(Tensor::Norm::two, -1).max().item();
        if (norm_sub > norm_min && !within_tol(norm_sub, norm_min)) {
            aux_empty("the difference is empty");
        }
        return Zonotope(
            minuend.center() - subtrahend.center(),
            (minuend.generators().matrix_transpose() - subtrahend.generators().matrix_transpose())
                .matrix_transpose());
    }
    if (minuend.dim() != 2) {
        CORA_FAIL(Error::wrong_value, "no exact algorithm found: the sets have to be "
                                      "2-dimensional or aligned");
    }
    return aux_mink_diff_zono(minuend, subtrahend, "exact");
}

/// The difference; while the programs are checked, one that is not outer is proved to have its sum
/// with the subtrahend in the minuend.
Zonotope aux_checked(const Zonotope &minuend, const Zonotope &subtrahend,
                     const std::string &method) {
    const Zonotope D = aux_mink_diff(minuend, subtrahend, method);
    const bool outer = method.rfind("outer", 0) == 0 && minuend.dim() != 2;
    return outer ? D : priv_proved_difference(D, subtrahend, minuend);
}

/// The difference by the method of that name, of the library or an own one.
Zonotope aux_by_name(const Zonotope &minuend, const Zonotope &subtrahend,
                     const std::string &method) {
    const methods::Difference &table = methods::zonotope_mink_diff();
    // a name that is refused raises in the method of the library
    return table.has(method) ? table.call(method, minuend, subtrahend)
                             : aux_checked(minuend, subtrahend, method);
}

/// The subtrahend as a zonotope, warning when an interval has to be enclosed.
Zonotope aux_subtrahend_of_box(const Interval &I) {
    warn(Warning::approximation, "the subtrahend is not a zonotope; enclosing it with one");
    return I.zonotope();
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::mink_diff are wrong.
void aux_check_inputs(const Zonotope &self, const Zonotope &subtrahend, const std::string &method,
                      const Tensor &c) {
    // the dimension, the method, then the batch
    if (!(subtrahend.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the zonotopes differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(subtrahend.dim()));
    }
    aux_check_inputs(method);
    if (!(c.ndim() == 1 && subtrahend.center().ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("facets of one zonotope at a time; it supports single "
                              "zonotopes, not a batch"));
    }
}

/// Raises if the inputs of Zonotope::mink_diff are wrong.
void aux_check_inputs(const Zonotope &self, const Interval &subtrahend, const std::string &method,
                      const Tensor &c) {
    // an interval is enclosed by a zonotope
    if (!(subtrahend.dim() == self.dim() && subtrahend.elem_rank() == 1 &&
          subtrahend.inf().ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the interval must be a single interval of the dimension " +
                      std::to_string(self.dim()) + " of the zonotope");
    }
    aux_check_inputs(method);
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("facets of one zonotope at a time; it supports a single "
                              "zonotope, not a batch"));
    }
    if (!(!subtrahend.is_empty())) {
        CORA_FAIL(Error::empty_set, std::string("the subtrahend is the empty set"));
    }
}

/// Raises if the inputs of Zonotope::mink_diff are wrong.
void aux_check_inputs(const Zonotope &self, const Tensor &p, const std::string &method) {
    // a point shifts the center whatever the method
    if (!(p.ndim() == 1 && p.shape()[0] == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the point must be a vector (" +
                                                 std::to_string(self.dim()) + "), got the shape " +
                                                 shape_text(p.shape()));
    }
    aux_check_inputs(method);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope priv_difference_by(const Zonotope &minuend, const Zonotope &subtrahend,
                            const std::string &method) {
    // check inputs
    InputChecks checks;

    // 1. the difference of the library; checked: an inner one is proved
    return aux_checked(minuend, subtrahend, method);
}


Zonotope Zonotope::mink_diff(const Zonotope &subtrahend, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, subtrahend, method, c_);
    }

    // 1. difference by the method; checked: an inner one is proved
    return priv_untied(aux_by_name(*this, subtrahend, method), has_ids() || subtrahend.has_ids());
}

Zonotope Zonotope::mink_diff(const Interval &subtrahend, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, subtrahend, method, c_);
    }

    // 1. difference by the method, the interval as a zonotope
    return priv_untied(aux_by_name(*this, aux_subtrahend_of_box(subtrahend), method), has_ids());
}

Zonotope Zonotope::mink_diff(const Tensor &point, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, broadcast_operand(point), method);
    }

    // 1. a point with the axes of the elements
    const Tensor p = broadcast_operand(point);

    // 2. a point is subtracted by shifting
    return *this - p;
}

Set Zonotope::mink_diff_impl(const ContSet &S2, const std::optional<std::string> &type) const {
    // 1. method: given, or inner
    const std::string method = type.value_or("inner");
    // 2. zonotope
    if (S2.class_id() == ClassId::zonotope) {
        return mink_diff(static_cast<const Zonotope &>(S2), method);
    }
    // 3. interval
    if (S2.class_id() == ClassId::interval) {
        return mink_diff(static_cast<const Interval &>(S2), method);
    }
    // 4. other classes are not handled
    CORA_FAIL(Error::noops, "mink_diff is not implemented for Zonotope and " + S2.class_name());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
