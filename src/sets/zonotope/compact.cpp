// compact - fewer generators for the same set
//
// A batch drops what every member drops.
// A generator with a NaN entry stays: it is never dropped into a finite result.
//
// Syntax:
//           Zres = Z.compact();
//           Zres = Z.compact(method);
//           Zres = Z.compact(method, tol);
//
// Inputs:
//           Z - a zonotope of dimension n
//           method - which generators go (optional):
//             "zeros" (default)   the generators of norm <= tol
//             "all"               also the parallel and antiparallel ones, merged (not for a batch)
//             "aligned"           none, Z stays as it is
//           tol - how small a generator is to be zero and how close two are to be parallel;
//             optional, default: the repository tolerance (docs/architecture.md)
//
// Outputs:
//           Zres - the zonotope without the generators that method drops (batch..., h', n)
//
// See also: reduce, box

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contSet/@zonotope/compact_.m
// CORA: contSet/@contSet/compact.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Zero generators ---------------------------------------------------------------------------------

/// The generators that are not all zero and, for tol > 0, of a norm not <= tol (a NaN norm
/// stays); of a batch, those that some member keeps.
Tensor aux_nonzero_filter(const Tensor &G, double tol) {
    const Tensor values = G.detach(); // the choice carries no gradient
    Tensor keep = values.not_equal(values.zeros_like()).any(-1);
    if (tol > 0) {
        const Tensor norm = values.vector_norm(Tensor::Norm::two, -1);
        const Tensor small = norm.less_equal(norm.full_like(norm.shape(), tol));
        keep = keep.multiply(small.ones_like() - small);
    }
    while (keep.ndim() > 1) {
        keep = keep.any(0);
    }
    return priv_select_generators(G, keep.nonzero());
}

/// The zonotope without its zero generators; a matrix zonotope as the vectors of its entries.
Zonotope aux_compact_zeros(const Zonotope &Z, double tol) {
    if (Z.elem_rank() == 1) {
        return {Z.center(), aux_nonzero_filter(Z.generators(), tol)};
    }
    Shape flat = Z.batch_shape(), shape = Z.generators().shape();
    flat.push_back(Z.nr_generators());
    flat.push_back(Z.dim());
    const Tensor kept = aux_nonzero_filter(Z.generators().reshape(flat), tol);
    shape[flat.size() - 2] = kept.size(-2);
    return Zonotope::matrix(Z.center(), kept.reshape(shape));
}


// Parallel generators -----------------------------------------------------------------------------

/// Merges the generators that are parallel to a longer one: the columns by ascending length, each
/// kept one absorbs those parallel to it (those antiparallel with a minus), by tensor operations; G
/// is (n, m).
Tensor aux_delete_aligned(const Tensor &G_rows, double tol, std::vector<char> *copied = nullptr) {
    const Tensor G0 = aux_nonzero_filter(G_rows, tol).matrix_transpose();
    if (G0.shape()[0] == 1) {
        if (copied != nullptr) {
            *copied = {char(G0.shape().back() == 1)};
        }
        return G0.abs_sum();
    }
    const int64_t m = G0.shape().back();
    if (m == 0) {
        return G0;
    }
    // the choice is made on detached values, the merged columns carry the gradient
    const Tensor values = G0.detach();
    const Tensor length = values.vector_norm(Tensor::Norm::two, -2).reshape({m});
    const Tensor order = length.argsort();
    Tensor G = G0.take(order, -1);
    const Tensor unit = values.take(order, -1).divide(length.take(order, 0).reshape({1, m}));

    // which sorted columns are parallel (dot product 1) or antiparallel (-1) to which
    const Tensor dots = unit.matrix_transpose().matmul(unit);
    const Tensor parallel = within_tol(dots, dots.ones_like(), tol);
    const Tensor anti = within_tol(dots, dots.full_like(dots.shape(), -1.0), tol);

    Tensor keep = G.ones_like({1, m});
    std::vector<char> alone(copied != nullptr ? std::size_t(m) : 0, 1);
    for (int64_t i = 0; i < m; ++i) {
        const Tensor p = parallel.slice(0, i, i + 1), a = anti.slice(0, i, i + 1);
        const Tensor own = keep.slice(1, i, i + 1);
        const Tensor several = p.sum(1, true).greater(own.ones_like());
        const Tensor opposed = a.sum(1, true).greater(own.zeros_like());
        const Tensor merge = own.multiply(several.maximum(opposed));

        // the merged column replaces column i, the absorbed ones (not i itself) leave
        const Tensor merged = G.multiply(p).sum(-1, true) - G.multiply(a).sum(-1, true);
        const Tensor at_i = G.arange_like(m).equal(G.full_like({1}, double(i))).reshape({1, m});
        G = Tensor::where(merge.multiply(at_i), merged, G);
        const Tensor absorbed = p.multiply(at_i.negative() + 1.0).maximum(a);
        keep = Tensor::where(merge, keep.multiply(absorbed.negative() + 1.0), keep);
        if (copied != nullptr && merge.sum().item() != 0) {
            alone[std::size_t(i)] = 0;
        }
    }
    const std::vector<int64_t> left = keep.nonzero();
    if (copied != nullptr) {
        for (const int64_t j : left) {
            copied->push_back(alone[std::size_t(j)]);
        }
    }
    return priv_select_generators(G, left, -1);
}


// Identifiers -------------------------------------------------------------------------------------

/// The zonotope with merged parallel generators; those that absorbed none keep their identifier.
Zonotope aux_compact_all(const Zonotope &Z, double tol) {
    std::vector<char> copied;
    std::vector<char> *const alone = Z.has_ids() ? &copied : nullptr;
    const Tensor G = aux_delete_aligned(Z.generators(), tol, alone).matrix_transpose();
    return priv_copied_ids({Z.center(), G}, Z, copied);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::compact are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &c, const Tensor &G,
                      const std::optional<std::string> &method_arg) {
    const std::string method = method_arg.value_or("zeros");
    check_tol(tol_arg, c.dtype());
    if (!(method == "zeros" || method == "all" || method == "aligned")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'zeros', 'all' or 'aligned', got '" + method + "'");
    }
    if (method == "all" && G.ndim() != 2) {
        CORA_FAIL(Error::not_supported, "method 'all' merges generators member by "
                                        "member; it supports a single zonotope, not a batch");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::compact(const std::optional<std::string> &method_arg, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, c_, G_, method_arg);
    }

    // 1. method
    const std::string method = method_arg.value_or("zeros");
    // 2. tolerance
    const double tol = tol_of_data(resolve_tol(tol_arg, c_.dtype()), tol_arg, {G_});
    // 3. aligned generators are kept as they are
    if (method == "aligned") {
        return *this;
    }
    // 4. zeros: drop the zero generators
    if (method == "zeros") {
        return with_shape_of(priv_copied_ids(aux_compact_zeros(*this, tol), *this), *this);
    }
    // 5. all: merge parallel generators, on columns; the merged ones are new factors
    return with_shape_of(aux_compact_all(*this, tol), *this);
}

std::optional<std::vector<std::string>> Zonotope::compact_methods_impl() const {
    // 1. the methods of compact
    return std::vector<std::string>{"zeros", "all", "aligned"};
}

/// The generic entry has checked the method and tol; the default method is "zeros".
Set Zonotope::compact_impl(const std::optional<std::string> &method, Tol tol) const {
    // 1. compact
    return compact(method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
