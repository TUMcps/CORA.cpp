// unite - a zonotope that contains the union of zonotopes
//
// "linprog" encloses the sets pairwise, then rescales the generators and moves the center, by a
// linear program, to the least that still covers every set along its facet normals. "tedrake"
// scales them by the containment conditions of Sadraddini and Tedrake instead. "iterative" is the
// pairwise enclosure alone. "parallelotope" is the box around all of them in the frame of the
// principal axes of their generators. With an order the pairwise enclosure is reduced to it, by
// Method C for order 1 and by "pca" above; "parallelotope" has order 1 anyway. Not a batch.
//
// Syntax:
//           Zu = Z.unite({Z2, Z3});
//           Zu = Z.unite({Z2, Z3}, method);
//           Zu = Z.unite({Z2, Z3}, method, order);
//           Zu = Z.unite(Z2, method, order);
//           Zu = Z.unite(I, method, order);
//           Zu = Z.unite(p, method, order);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           Z2 - a zonotope of dimension n
//           Z3 - a zonotope of dimension n
//           I - an interval of dimension n
//           p - a point (n)
//           method - how the union is enclosed (optional):
//             "linprog" (default)   the pairwise enclosure, tightened by a linear program
//             "iterative"           the pairwise enclosure
//             "parallelotope"       the box in the frame of the principal axes
//             "tedrake"             the pairwise enclosure, tightened by containment conditions
//             "althoff"             Error::not_supported
//           order - the order to reduce to, a positive integer; optional, default none
//
// Outputs:
//           Zu - a zonotope that contains the union
//
// Guarantee: outer
//
// See also: enclose, convex_hull, reduce
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      01-December-2026 (Tobias Ladner)
//                08-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contSet/@zonotope/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/methods.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/con_zonotope/private/priv_held.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The three methods -------------------------------------------------------------------------------

/// The sets enclosed pairwise, level by level, until one is left, which is reduced to the order.
Zonotope aux_iterative(std::vector<Zonotope> Zs, std::optional<int> order) {
    while (Zs.size() > 1) {
        std::vector<Zonotope> next;
        for (std::size_t i = 0; i + 1 < Zs.size(); i += 2) {
            next.push_back(Zs[i].enclose(Zs[i + 1]));
        }
        if (Zs.size() % 2 == 1) {
            next.push_back(Zs.back());
        }
        Zs = std::move(next);
    }
    if (!order) {
        return Zs.front();
    }
    return *order == 1 ? Zs.front().reduce_meth_c(1) : Zs.front().reduce_pca(*order);
}

/// The iterative enclosure with the least generator scalings and the center that cover every set
/// along its facet normals.
Zonotope aux_linprog(const std::vector<Zonotope> &Zs, std::optional<int> order) {
    // the support value of every set along every row of A, and the largest of them
    const auto support = [&](const Tensor &A) {
        const auto of = [&](const Zonotope &Z) {
            return A.matmul(Z.center().expand_dims(-1)) +
                   A.matmul(Z.generators().matrix_transpose()).abs_sum();
        };
        Tensor d = of(Zs.front());
        for (std::size_t j = 1; j < Zs.size(); ++j) {
            d = d.maximum(of(Zs[j]));
        }
        return d;
    };
    return priv_union_linprog(aux_iterative(Zs, order), support);
}

/// The box around all sets in the frame of the principal axes of their generators.
Zonotope aux_parallelotope(const std::vector<Zonotope> &Zs) {
    std::vector<Tensor> columns;
    for (const Zonotope &Z : Zs) {
        columns.push_back(Z.generators().matrix_transpose());
        columns.push_back(Z.generators().matrix_transpose().negative());
    }
    const Tensor V = Tensor::concat(columns, -1);
    const Tensor covariance = V.matmul(V.matrix_transpose()) * (1.0 / double(V.shape().back() - 1));
    const Tensor U = covariance.eigh().second.flip(-1); // the principal axes, the largest first
    const Tensor Ut = U.matrix_transpose();
    Interval hull = with_tensor_shape(Zs.front(), {}).linear_map(Ut).interval();
    for (std::size_t i = 1; i < Zs.size(); ++i) {
        hull = hull.unite(with_tensor_shape(Zs[i], {}).linear_map(Ut).interval());
    }
    return hull.zonotope().linear_map(U);
}

/// Raises if the method or its options are wrong, or an operand is a batch, unbounded, or of
/// another dimension.
void aux_check_inputs(const Zonotope &Z, const std::vector<Zonotope> &Zs, const Interval *box,
                      const std::string &method, std::optional<int> order) {
    // the method and its options first, then the operands
    if (!(methods::zonotope_unite().has(method) || method == "althoff")) {
        CORA_FAIL(Error::wrong_value, "the method must be linprog, tedrake, iterative, althoff or "
                                      "parallelotope, got '" +
                                          method + "'");
    }
    if (!(method != "althoff")) {
        CORA_FAIL(Error::not_supported, "the method '" + method + "' is not supported");
    }
    if (order && *order < 1) {
        CORA_FAIL(Error::wrong_value,
                  "the order must be a positive integer, got " + std::to_string(*order));
    }
    if (!(Z.center().ndim() == 1)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single zonotope, not a batch"));
    }

    // the operands, the interval as one more set
    std::vector<Zonotope> sets = Zs;
    if (box) {
        if (!(box->is_bounded().all() && box->elem_rank() == 1)) {
            CORA_FAIL(Error::wrong_value, std::string("the interval must be bounded and a vector"));
        }
        sets.push_back(box->zonotope());
    }
    for (const Zonotope &Z2 : sets) {
        if (!(Z2.dim() == Z.dim() && Z2.center().ndim() == 1)) {
            CORA_FAIL(Error::dimension_mismatch, "the sets must be single and of dimension " +
                                                     std::to_string(Z.dim()) + ", got " +
                                                     std::to_string(Z2.dim()));
        }
    }
}

/// The union of Z, the sets Zs and the interval (if given) by the method; every overload ends here,
/// so the checks run once and under the one entry.
Zonotope aux_unite(const Zonotope &Z, std::vector<Zonotope> Zs, const Interval *box,
                   const std::string &method, std::optional<int> order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Z, Zs, box, method, order);
    }

    // this set first, then the others in order
    if (box) {
        Zs.push_back(box->zonotope());
    }
    std::vector<Zonotope> all{Z};
    all.insert(all.end(), Zs.begin(), Zs.end());

    if (all.size() == 1) {
        return Z;
    }
    // the method of that name, of the library or an own one; its generators are new factors
    const bool tied =
        std::any_of(all.begin(), all.end(), [](const Zonotope &S) { return S.has_ids(); });
    return priv_untied(methods::zonotope_unite().call(method, all, order), tied);
}

/// The sets that the union is proved to hold; none while the programs are not checked.
std::vector<HeldSet> aux_held(const std::vector<Zonotope> &all) {
    std::vector<HeldSet> held;
    for (const Zonotope &S : linprog_checked() ? all : std::vector<Zonotope>{}) {
        held.push_back({priv_host_con_zonotope(ConZonotope(S))});
    }
    return held;
}

/// The entry points below forward here, so the checks run once; the point and the interval are
/// converted by aux_unite after the options are checked.
Zonotope aux_sets(const Zonotope &Z, const std::vector<Zonotope> &Zs, const std::string &method,
                  std::optional<int> order) {
    return aux_unite(Z, Zs, nullptr, method, order);
}

Zonotope aux_box(const Zonotope &Z, const Interval &I, const std::string &method,
                 std::optional<int> order) {
    return aux_unite(Z, {}, &I, method, order);
}

Zonotope aux_point(const Zonotope &Z, const Tensor &p, const std::string &method,
                   std::optional<int> order) {
    return aux_unite(Z, {priv_zonotope_of_point(p)}, nullptr, method, order);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope priv_unite_by(const std::vector<Zonotope> &all, const std::string &method,
                       std::optional<int> order) {
    // check inputs
    InputChecks checks;

    // 1. the enclosure by the method
    const Zonotope R = method == "iterative"       ? aux_iterative(all, order)
                       : method == "parallelotope" ? aux_parallelotope(all)
                       : method == "tedrake" ? priv_union_tedrake(aux_iterative(all, order), all)
                                             : aux_linprog(all, order);
    // 2. checked: it is proved to hold every set
    return priv_proved_to_hold(R, aux_held(all));
}


// The union with sets -----------------------------------------------------------------------------

Zonotope Zonotope::unite(const std::vector<Zonotope> &Zs, const std::string &method,
                         std::optional<int> order) const {
    // 1. union with the sets
    return aux_sets(*this, Zs, method, order);
}


// The union with one set --------------------------------------------------------------------------

Zonotope Zonotope::unite(const Zonotope &Z2, const std::string &method,
                         std::optional<int> order) const {
    // 1. union with the set
    return aux_sets(*this, {Z2}, method, order);
}

Zonotope Zonotope::unite(const Interval &I, const std::string &method,
                         std::optional<int> order) const {
    // 1. union with the interval
    return aux_box(*this, I, method, order);
}

Zonotope Zonotope::unite(const Tensor &p, const std::string &method,
                         std::optional<int> order) const {
    // 1. union with the point
    return aux_point(*this, p, method, order);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
