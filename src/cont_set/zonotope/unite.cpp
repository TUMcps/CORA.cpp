// unite - a zonotope that encloses the union of zonotopes, as CORA's zonotope.or
//
// "linprog": the enclosure of pairwise enclose, its generators rescaled and its center moved, by
// a linear program, to the least that still covers every set along its facet normals;
// "iterative": the pairwise enclose alone; "parallelotope": the box around all of them in the
// frame of the principal axes of their generators. "tedrake" and "althoff", and an order
// reduction (order), are Error::not_supported.
//
// Syntax:
//           Zu = Z.unite({Z2, Z3});
//           Zu = Z.unite({Z2, Z3}, "iterative");
//           Zu = Z.unite({Z2, Z3}, "iterative", order);
//           Zu = Z.unite(Z2);
//           Zu = Z.unite(Z2, method);
//           Zu = Z.unite(Z2, method, order);
//           Zu = Z.unite(I);
//           Zu = Z.unite(I, method);
//           Zu = Z.unite(I, method, order);
//           Zu = Z.unite(p);
//           Zu = Z.unite(p, method);
//           Zu = Z.unite(p, method, order);
//
// Inputs:
//           Zs - the other sets: zonotopes, a box (as its zonotope) or a point
//           method - "linprog" (default), "iterative" or "parallelotope"
//           order - an integer; optional
//           Z2 - a zonotope
//           I - a box (an interval)
//           p - a tensor
//
// Outputs:
//           Zu - a zonotope that contains the union. Not a batch
//
// See also: enclose, convex_hull, reduce
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      01-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contSet/@zonotope/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The three methods -------------------------------------------------------------------------------

/// The sets enclosed pairwise, level by level, until one is left (CORA's aux_unionIterative).
Zonotope aux_iterative(std::vector<Zonotope> Zs) {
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
    return Zs.front();
}

/// The iterative enclosure with the least generator scalings and the center that cover every set
/// along its facet normals (CORA's aux_unionLinprog).
Zonotope aux_linprog(const std::vector<Zonotope> &Zs) {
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
    return priv_union_linprog(aux_iterative(Zs), support);
}

/// The box around all sets in the frame of the principal axes of their generators (CORA's
/// aux_unionParallelotope).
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
    Interval hull = Zs.front().linear_map(Ut).interval();
    for (std::size_t i = 1; i < Zs.size(); ++i) {
        hull = hull.unite(Zs[i].linear_map(Ut).interval());
    }
    return hull.zonotope().linear_map(U);
}

/// Raises if the method or its options are wrong, or an operand is a batch, unbounded, or of
/// another dimension.
void aux_check_inputs(const Zonotope &Z, const std::vector<Zonotope> &Zs, const Interval *box,
                      const std::string &method, std::optional<int> order) {
    // the method and its options first, then the operands
    if (!(method == "linprog" || method == "tedrake" || method == "iterative" ||
          method == "althoff" || method == "parallelotope")) {
        CORA_FAIL(Error::wrong_value,
                  "unite: the method must be linprog, tedrake, iterative, althoff or "
                  "parallelotope, got '" +
                      method + "'");
    }
    if (!(method != "tedrake" && method != "althoff")) {
        CORA_FAIL(Error::not_supported, "unite: the method '" + method + "' is not supported");
    }
    if (order) {
        CORA_FAIL(Error::not_supported,
                  std::string("unite: reducing the order needs the reduction methods 'methC' and "
                              "'pca', which are not supported"));
    }
    if (!(Z.center().ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("unite: it supports a single zonotope, not a batch"));
    }

    // the operands, the box as one more set
    std::vector<Zonotope> sets = Zs;
    if (box) {
        if (!(box->is_bounded().all() && box->elem_rank() == 1)) {
            CORA_FAIL(Error::wrong_value,
                      std::string("unite: the box must be bounded and a vector"));
        }
        sets.push_back(box->zonotope());
    }
    for (const Zonotope &Z2 : sets) {
        if (!(Z2.dim() == Z.dim() && Z2.center().ndim() == 1)) {
            CORA_FAIL(Error::dimension_mismatch,
                      "unite: the sets must be single and of dimension " + std::to_string(Z.dim()) +
                          ", got " + std::to_string(Z2.dim()));
        }
    }
}

/// The union of Z, the sets Zs and the box (if given) by the method; every overload ends here, so
/// the checks run once and under the one entry.
Zonotope aux_unite(const Zonotope &Z, std::vector<Zonotope> Zs, const Interval *box,
                   const std::string &method, std::optional<int> order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Z, Zs, box, method, order);
    }

    // this set first, as CORA's cell array
    if (box) {
        Zs.push_back(box->zonotope());
    }
    std::vector<Zonotope> all{Z};
    all.insert(all.end(), Zs.begin(), Zs.end());

    if (all.size() == 1) {
        return Z;
    }
    if (method == "iterative") {
        return aux_iterative(all);
    }
    if (method == "parallelotope") {
        return aux_parallelotope(all);
    }
    return aux_linprog(all);
}

/// The entry points below forward here, so the checks run once; the point and the box are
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
    // 1. union with the box
    return aux_box(*this, I, method, order);
}

Zonotope Zonotope::unite(const Tensor &p, const std::string &method,
                         std::optional<int> order) const {
    // 1. union with the point
    return aux_point(*this, p, method, order);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
