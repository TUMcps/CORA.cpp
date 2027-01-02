// matmul - the matrix and the entrywise product of two polynomial zonotopes
//
// The elements of a set have the shape of the set, those of a set of vectors the shape (n). matmul
// is NumPy's matmul of the elements: an element of one axis is a row on the left and a column on
// the right, the front axes broadcast. times multiplies entry by entry, all axes broadcast.
//
// matmul and times take the two sets as independent, as plus does: the factors of the second set
// get new identifiers, also for P @ P. exact_matmul and exact_times keep the identifiers, as
// exact_plus does: an identifier is the same factor in both sets, and its exponents add up.
// Independent generators are new independent factors in every product of two of them (matrix_map).
// The result has equal exponents merged and the generators without factors in the center.
//
// Syntax:
//           S = pZ.matmul(S2);
//           S = pZ.times(S2);
//           S = pZ.exact_matmul(S2);
//           S = pZ.exact_times(S2);
//
// Inputs:
//           pZ - a polynomial zonotope with elements of the shape (a...)
//           S2 - a polynomial zonotope, a zonotope or an interval with elements of the shape (b...)
//
// Outputs:
//           S - the product, with elements of the shape of NumPy's a @ b, or of a * b;
//             Error::dimension_mismatch if the shapes do not fit, Error::noops for another class
//
// Guarantee: outer
//
// See also: plus, exact_plus, matrix_map

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polyZonotope/matMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Shapes ------------------------------------------------------------------------------------------

/// The axes of the elements: (n) for a set of vectors.
std::vector<int64_t> aux_axes(const PolyZonotope &S) {
    if (!S.tensor_elements()) {
        return {S.dim()};
    }
    std::vector<int64_t> axes;
    for (const int64_t size : S.tensor_shape()) {
        axes.push_back(size);
    }
    return axes;
}

/// The axes a and b broadcast as NumPy does; raises if they do not.
std::vector<int64_t> aux_broadcast(std::vector<int64_t> a, std::vector<int64_t> b,
                                   const std::string &shapes) {
    const std::size_t rank = std::max(a.size(), b.size());
    a.insert(a.begin(), rank - a.size(), 1);
    b.insert(b.begin(), rank - b.size(), 1);
    std::vector<int64_t> out(rank);
    for (std::size_t i = 0; i < rank; ++i) {
        if (a[i] != b[i] && a[i] != 1 && b[i] != 1) {
            CORA_FAIL(Error::dimension_mismatch, shapes);
        }
        out[i] = a[i] == 1 ? b[i] : a[i];
    }
    return out;
}

/// The shape of rows of elements: (rows, 1 ... 1, axes), `rank` axes after the rows.
Shape aux_rows_shape(const Shape &front, std::vector<int64_t> axes, std::size_t rank) {
    axes.insert(axes.begin(), rank - axes.size(), 1);
    Shape out = front;
    for (const int64_t size : axes) {
        out.push_back(size);
    }
    return out;
}

/// The number of entries of elements of the axes.
int64_t aux_entries(const std::vector<int64_t> &axes) {
    int64_t n = 1;
    for (const int64_t size : axes) {
        n *= size;
    }
    return n;
}

/// The operands' axes and those of the product.
struct Layout {
    std::vector<int64_t> a, b, out;
};

/// The layout of a @ b: NumPy's rules for elements of one axis and broadcast front axes.
Layout aux_matmul_layout(const PolyZonotope &A, const PolyZonotope &B) {
    Layout L{aux_axes(A), aux_axes(B), {}};
    const std::string shapes = "the elements of the shapes " + shape_text(Shape(L.a)) + " and " +
                               shape_text(Shape(L.b)) + " have no matrix product";
    const bool row = L.a.size() == 1, column = L.b.size() == 1;
    if (row) {
        L.a.insert(L.a.begin(), 1);
    }
    if (column) {
        L.b.push_back(1);
    }
    if (L.a.back() != L.b[L.b.size() - 2]) {
        CORA_FAIL(Error::dimension_mismatch, shapes);
    }
    L.out = aux_broadcast({L.a.begin(), L.a.end() - 2}, {L.b.begin(), L.b.end() - 2}, shapes);
    if (!row) {
        L.out.push_back(L.a[L.a.size() - 2]);
    }
    if (!column) {
        L.out.push_back(L.b.back());
    }
    return L;
}

/// The layout of a * b: all axes broadcast.
Layout aux_times_layout(const PolyZonotope &A, const PolyZonotope &B) {
    Layout L{aux_axes(A), aux_axes(B), {}};
    L.out = aux_broadcast(L.a, L.b,
                          "the elements of the shapes " + shape_text(Shape(L.a)) + " and " +
                              shape_text(Shape(L.b)) + " do not broadcast");
    return L;
}


// Steps -------------------------------------------------------------------------------------------

/// The products of every row of A with every row of B as elements of the layout.
Tensor aux_products(const Tensor &A, const Tensor &B, const Layout &L, bool matmul) {
    const int64_t p = A.shape()[0], q = B.shape()[0], n = aux_entries(L.out);
    if (p == 0 || q == 0 || n == 0) {
        return A.zeros_like({p * q, n});
    }
    const std::size_t rank = std::max(L.a.size(), L.b.size());
    const Tensor x = A.reshape(aux_rows_shape({p, 1}, L.a, rank));
    const Tensor y = B.reshape(aux_rows_shape({1, q}, L.b, rank));
    return (matmul ? x.matmul(y) : x.multiply(y)).reshape({p * q, n});
}

/// The set with equal exponents merged and the constants in the center.
PolyZonotope aux_merged(const PolyZonotope &P) {
    MergedColumns merged = priv_merge_columns(P.generators(), P.exponents());
    return priv_fold_constants(PolyZonotope(P.center(), std::move(merged.G),
                                            P.independent_generators(), std::move(merged.E),
                                            P.ids(), detail::Normalized{}));
}

/// The operand as a polynomial zonotope.
PolyZonotope aux_operand(const ContSet &S, const char *name) {
    if (const auto *P = dynamic_cast<const PolyZonotope *>(&S)) {
        return *P;
    }
    if (const auto *Z = dynamic_cast<const Zonotope *>(&S)) {
        return PolyZonotope(*Z);
    }
    if (const auto *I = dynamic_cast<const Interval *>(&S)) {
        return PolyZonotope(*I);
    }
    CORA_FAIL(Error::noops, std::string(name) + " of a PolyZonotope takes a PolyZonotope, a " +
                                "Zonotope or an Interval, got a " + S.class_name());
}

/// The product of both sets over their identifiers, the second with new ones unless exact.
PolyZonotope aux_product(const PolyZonotope &A, const ContSet &S, bool matmul, bool exact) {
    // check inputs
    InputChecks checks;

    PolyZonotope B = aux_operand(S, matmul ? "matmul" : "times");
    const Layout L = matmul ? aux_matmul_layout(A, B) : aux_times_layout(A, B);
    if (!exact) {
        B = with_shape_of(PolyZonotope(B.center(), B.generators(), B.independent_generators(),
                                       B.exponents(), PolyZonotope::fresh_ids(B.num_factors()),
                                       detail::Verbatim{}),
                          B);
    }
    const PolyZonotope pairs =
        priv_pair_product(A, B, aux_entries(L.out), [&](const Tensor &X, const Tensor &Y) {
            return aux_products(X, Y, L, matmul);
        });
    Shape out;
    for (const int64_t size : L.out) {
        out.push_back(size);
    }
    return with_tensor_shape(aux_merged(pairs), out);
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::matmul(const ContSet &S) const {
    // check inputs
    InputChecks checks;

    // 1. the sets as independent ones
    return aux_product(*this, S, true, false);
}

PolyZonotope PolyZonotope::times(const ContSet &S) const {
    // check inputs
    InputChecks checks;

    // 1. the sets as independent ones
    return aux_product(*this, S, false, false);
}

PolyZonotope PolyZonotope::exact_matmul(const ContSet &S) const {
    // check inputs
    InputChecks checks;

    // 1. equal identifiers are the same factor
    return aux_product(*this, S, true, true);
}

PolyZonotope PolyZonotope::exact_times(const ContSet &S) const {
    // check inputs
    InputChecks checks;

    // 1. equal identifiers are the same factor
    return aux_product(*this, S, false, true);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
