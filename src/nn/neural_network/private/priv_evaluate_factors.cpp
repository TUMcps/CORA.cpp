// priv_evaluate_factors - a network on a polynomial zonotope whose layers add or track factors
//
// The errors of the activations as new factors (not as independent generators), and the rows of a
// layer of order k: its exponents and identifiers, the independent generators made dependent and
// the pairs (x, N(x)) of rows with their factors. No proof covers these paths: CORALean compares
// the errors as independent generators only, and its layer of order k assumes its fits.
//
// Syntax:
//           priv_new_factors(rows, D);
//           priv_append_factors(E, ids, count);
//           PrivRows rows = priv_tracked_rows(X);
//           PolyZonotope Xs = priv_restructured(X);
//           PolyZonotope XY = priv_joint(X, rows);
//
// Inputs:
//           rows - the rows of a set after the map of a layer
//           D - the generators of the errors of the layer, one column each
//           E - exponents, to which count columns are added
//           ids - identifiers, to which count are added
//           count - the number of new factors
//           X - a polynomial zonotope
//
// Outputs:
//           rows - with the new factors
//           E - with the new columns
//           ids - with the new identifiers
//           Xs - X without independent generators
//           XY - the set of the pairs (x, N(x))
//
// See also: priv_layers.h, priv_poly_layer.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/neuralNetwork/evaluate_factors

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "nn/neural_network/private/priv_layers.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora::sets;

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Rows = PrivRows;


// The factors -------------------------------------------------------------------------------------

/// The tracked exponents and identifiers after count new factors, whose generators were appended.
void aux_track_factors(Rows &r, int64_t count) {
    const std::size_t p = r.ids.size(), c = std::size_t(count);
    for (std::vector<int> &column : r.E) {
        column.resize(p + c, 0);
    }
    if (!r.ids.empty()) {
        r.last_id = std::max(r.last_id, *std::max_element(r.ids.begin(), r.ids.end()));
    }
    for (std::size_t j = 0; j < c; ++j) {
        std::vector<int> column(p + c, 0);
        column[p + j] = 1;
        r.E.push_back(column);
        r.ids.push_back(++r.last_id);
    }
}


// The errors as new factors -----------------------------------------------------------------------

/// The error generators D as new dependent factors.
void aux_new_factors_of(PrivRows &r, const Tensor &D) {
    // one factor per column of D
    const int64_t count = D.shape().back();
    r.G = Tensor::concat({r.G, D}, -1);
    r.even = Tensor::concat({r.even, D.slice(-2, 0, 1).zeros_like()}, -1);
    r.new_factors += count;
    if (r.track) {
        aux_track_factors(r, count);
    }
}

/// count identifiers beyond ids, each with its column of E.
void aux_append_factors_of(Exponents &E, std::vector<int64_t> &ids, int64_t count) {
    // the new factors follow the old ones, with identifiers beyond all of them
    const std::size_t p = ids.size();
    const int64_t first = ids.empty() ? 1 : *std::max_element(ids.begin(), ids.end()) + 1;
    for (int64_t j = 0; j < count; ++j) {
        ids.push_back(first + j);
    }
    for (std::vector<int> &column : E) {
        column.resize(ids.size(), 0);
    }
    for (int64_t j = 0; j < count; ++j) {
        std::vector<int> column(ids.size(), 0);
        column[p + std::size_t(j)] = 1;
        E.push_back(column);
    }
}


// Tracked rows ------------------------------------------------------------------------------------

/// The rows of a polynomial zonotope that track their exponents and factors, for the layers of
/// order k.
Rows aux_tracked_rows_of(const PolyZonotope &X) {
    const PrivColumns x(X);
    Rows r = priv_rows(x.c, x.G, x.GI, X.exponents());
    r.track = true;
    r.E = X.exponents();
    r.ids = X.ids();
    r.last_id = X.ids().empty() ? 0 : *std::max_element(X.ids().begin(), X.ids().end());
    for (int64_t j = 0; j < x.GI.shape()[1]; ++j) {
        r.gi_src.push_back(j);
    }
    return r;
}

/// The set with its independent generators made dependent, each with a factor of its own.
PolyZonotope aux_restructured_of(const PolyZonotope &X) {
    const int64_t q = X.independent_generators().shape()[0];
    if (q == 0) {
        return X;
    }
    // the factors of the independent generators follow the old ones
    std::vector<int64_t> ids = X.ids();
    const int64_t first = ids.empty() ? 1 : *std::max_element(ids.begin(), ids.end()) + 1;
    for (int64_t j = 0; j < q; ++j) {
        ids.push_back(first + j);
    }
    Exponents E = X.exponents();
    for (std::vector<int> &column : E) {
        column.resize(ids.size(), 0);
    }
    for (int64_t j = 0; j < q; ++j) {
        std::vector<int> column(ids.size(), 0);
        column[X.ids().size() + std::size_t(j)] = 1;
        E.push_back(column);
    }
    return {X.center(), Tensor::concat({X.generators(), X.independent_generators()}, -2),
            X.independent_generators().slice(-2, 0, 0), E, ids};
}


// The pairs ---------------------------------------------------------------------------------------

/// The rows of the pairs: the input rows of X beside the output rows of the layers, which depend
/// on the same factors; the generators with the same exponents are one column.
PolyZonotope aux_joint_of(const PolyZonotope &X, const Rows &r) {
    // the factors of X, then those that only the layers added
    std::vector<int64_t> ids = X.ids();
    for (const int64_t id : r.ids) {
        if (std::find(ids.begin(), ids.end(), id) == ids.end()) {
            ids.push_back(id);
        }
    }
    const auto widen = [&](const Exponents &E, const std::vector<int64_t> &own) {
        Exponents out;
        for (const std::vector<int> &column : E) {
            std::vector<int> wide(ids.size(), 0);
            for (std::size_t i = 0; i < own.size(); ++i) {
                wide[std::size_t(std::find(ids.begin(), ids.end(), own[i]) - ids.begin())] =
                    column[i];
            }
            out.push_back(wide);
        }
        return out;
    };
    Exponents E = widen(X.exponents(), X.ids());
    const Exponents Er = widen(r.E, r.ids);
    E.insert(E.end(), Er.begin(), Er.end());
    // the dependent generators side by side, each block zero in the rows of the other
    const PrivColumns x(X);
    const int64_t n = X.dim(), m = r.c.shape()[0], hx = X.num_dependent(), hr = r.G.shape()[1];
    const Tensor zero_x = x.c.zeros_like({n, hr}), zero_r = r.c.zeros_like({m, hx});
    const Tensor G =
        Tensor::concat({Tensor::concat({x.G, zero_x}, 1), Tensor::concat({zero_r, r.G}, 1)}, 0);
    // the independent generators: those of X with the image of each, then the ones of the layers
    const int64_t q = x.GI.shape()[1], qr = r.GI.shape()[1];
    std::vector<int64_t> extra;
    std::vector<Tensor> images(std::size_t(q), r.c.zeros_like({m, 1}));
    for (int64_t j = 0; j < qr; ++j) {
        if (r.gi_src[std::size_t(j)] >= 0) {
            images[std::size_t(r.gi_src[std::size_t(j)])] = r.GI.slice(-1, j, j + 1);
        } else {
            extra.push_back(j);
        }
    }
    Tensor GI = Tensor::concat({x.GI, r.c.zeros_like({n, int64_t(extra.size())})}, 1);
    Tensor below = q > 0 ? Tensor::concat(images, 1) : r.c.zeros_like({m, 0});
    if (!extra.empty()) {
        below = Tensor::concat({below, r.GI.take(extra, -1)}, 1);
    }
    GI = Tensor::concat({GI, below}, 0);
    return priv_of_columns(Tensor::concat({x.c, r.c}, 0), G, GI, E, ids);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The errors as new factors -----------------------------------------------------------------------

void priv_new_factors(PrivRows &r, const Tensor &D) {
    // 1. one factor per column of D
    aux_new_factors_of(r, D);
}

void priv_append_factors(Exponents &E, std::vector<int64_t> &ids, int64_t count) {
    // 1. the new identifiers and exponents
    aux_append_factors_of(E, ids, count);
}


// Tracked rows ------------------------------------------------------------------------------------

PrivRows priv_tracked_rows(const PolyZonotope &X) {
    // 1. the rows with their factors
    return aux_tracked_rows_of(X);
}

PolyZonotope priv_restructured(const PolyZonotope &X) {
    // 1. the independent generators as dependent ones
    return aux_restructured_of(X);
}


// The pairs ---------------------------------------------------------------------------------------

PolyZonotope priv_joint(const PolyZonotope &X, const PrivRows &r) {
    // 1. the input rows of X beside the output rows
    return aux_joint_of(X, r);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
