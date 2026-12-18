// priv_compact_all - the compaction of a constrained polynomial zonotope: nothing redundant left
//
// The independent generators of one-norm below tol go; the dependent generators and the
// constraint monomials of equal exponents are merged (zero ones go); constant generators move to
// the center and to the offsets b; the factors that no exponent reads are removed with their
// identifiers.
//
// Syntax:
//           ConPolyZono C = priv_compact_all(S, tol);
//
// See also: priv.h

// Authors:       Claude Sonnet 5.5
// Written:       18-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/compact_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/poly_level_set/poly_level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/con_poly_zono/private/priv.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Merging -----------------------------------------------------------------------------------------

/// Merged columns without the constant ones (all exponents zero) and their sum (n entries).
struct Compacted {
    std::vector<double> G, constant;
    Exponents E;
    std::size_t n = 0;
};

/// Merges equal exponents of the generator rows G (h, n) and moves the constants out.
Compacted aux_merge(const Tensor &G, const Exponents &E, std::size_t n) {
    Compacted out;
    out.n = n;
    out.constant.assign(n, 0.0);
    if (E.empty()) {
        return out;
    }
    const MergedColumns merged = priv_merge_columns(G, E);
    const std::vector<double> g = merged.G.data();
    for (std::size_t j = 0; j < merged.E.size(); ++j) {
        const bool constant =
            std::all_of(merged.E[j].begin(), merged.E[j].end(), [](int e) { return e == 0; });
        for (std::size_t r = 0; r < n; ++r) {
            const double v = g[j * n + r];
            if (constant) {
                out.constant[r] += v;
            } else {
                out.G.push_back(v);
            }
        }
        if (!constant) {
            out.E.push_back(merged.E[j]);
        }
    }
    return out;
}

/// The factors some exponent reads: their positions.
std::vector<std::size_t> aux_read_factors(const Exponents &E, const Exponents &EC, std::size_t p) {
    std::vector<std::size_t> kept;
    for (std::size_t k = 0; k < p; ++k) {
        const auto reads = [k](const std::vector<int> &e) { return e[k] != 0; };
        if (std::any_of(E.begin(), E.end(), reads) || std::any_of(EC.begin(), EC.end(), reads)) {
            kept.push_back(k);
        }
    }
    return kept;
}

/// The exponents on the kept factors.
Exponents aux_on(const Exponents &E, const std::vector<std::size_t> &kept) {
    Exponents out;
    for (const std::vector<int> &e : E) {
        std::vector<int> col(kept.size());
        std::transform(kept.begin(), kept.end(), col.begin(), [&](std::size_t k) { return e[k]; });
        out.push_back(col);
    }
    return out;
}

/// The independent generators (rows) whose one-norm is at least tol.
Tensor aux_independent(const Tensor &GI, double tol) {
    const std::vector<double> g = GI.data();
    const auto n = std::size_t(GI.size(-1));
    std::vector<double> kept;
    for (std::size_t j = 0; j + n <= g.size() && n > 0; j += n) {
        double s = 0.0;
        for (std::size_t r = 0; r < n; ++r) {
            s += std::abs(g[j + r]);
        }
        if (!(s < tol)) {
            kept.insert(kept.end(), g.begin() + std::ptrdiff_t(j),
                        g.begin() + std::ptrdiff_t(j + n));
        }
    }
    return Tensor::like(GI, kept, {int64_t(n > 0 ? kept.size() / n : 0), int64_t(n)});
}


// Steps -------------------------------------------------------------------------------------------

/// The constraint matrix (m, q) as monomial rows (q, m).
Tensor aux_monomial_rows(const ConPolyZono &S) {
    const auto m = std::size_t(S.A().size(0)), q = S.constraints().exponents().size();
    std::vector<double> t(q * m);
    const std::vector<double> A = S.A().data();
    for (std::size_t r = 0; r < m; ++r) {
        for (std::size_t j = 0; j < q; ++j) {
            t[j * m + r] = A[r * q + j];
        }
    }
    return Tensor::like(S.c(), t, {int64_t(q), int64_t(m)});
}

/// The constraint matrix (m, qq) of the merged monomial rows.
std::vector<double> aux_matrix_of(const Compacted &cons, std::size_t m) {
    const std::size_t qq = cons.E.size();
    std::vector<double> A(m * qq);
    for (std::size_t r = 0; r < m; ++r) {
        for (std::size_t j = 0; j < qq; ++j) {
            A[r * qq + j] = cons.G[j * m + r];
        }
    }
    return A;
}

/// The vector x + y.
std::vector<double> aux_plus(std::vector<double> x, const std::vector<double> &y, double sign) {
    for (std::size_t r = 0; r < x.size(); ++r) {
        x[r] += sign * y[r];
    }
    return x;
}

/// The identifiers of the kept factors.
std::vector<int64_t> aux_kept_ids(const std::vector<int64_t> &ids,
                                  const std::vector<std::size_t> &kept) {
    std::vector<int64_t> out(kept.size());
    std::transform(kept.begin(), kept.end(), out.begin(), [&](std::size_t k) { return ids[k]; });
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono priv_compact_all(const ConPolyZono &S, double tol) {
    // 1. the independent generators and the states: merged, the constants in the center
    const auto n = std::size_t(S.dim()), m = std::size_t(S.A().size(0));
    const Compacted st = aux_merge(S.generators(), S.exponents(), n);
    // 2. the constraints: merged (the monomials are the columns of A), the constants in b
    const Compacted cons = aux_merge(aux_monomial_rows(S), S.constraints().exponents(), m);
    // 3. the factors that are read
    const std::vector<std::size_t> kept = aux_read_factors(st.E, cons.E, S.ids().size());
    // 4. the set
    return {Tensor::like(S.c(), aux_plus(S.c().data(), st.constant, 1.0), {int64_t(n)}),
            Tensor::like(S.c(), st.G, {int64_t(st.E.size()), int64_t(n)}),
            aux_on(st.E, kept),
            Tensor::like(S.c(), aux_matrix_of(cons, m), {int64_t(m), int64_t(cons.E.size())}),
            Tensor::like(S.c(), aux_plus(S.b().data(), cons.constant, -1.0), {int64_t(m)}),
            aux_on(cons.E, kept),
            aux_independent(S.independent_generators(), tol),
            aux_kept_ids(S.ids(), kept)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
