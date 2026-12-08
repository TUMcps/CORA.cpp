// priv_union_linprog - the union of zonotopes as a zonotope, by a linear program on an enclosure
//
// A linear program scales and moves them to the least that still covers every set along the facet
// normals of the enclosure.
//
// Syntax:
//           Zonotope Zu = priv_union_linprog(enclosure, support);
//
// Inputs:
//           enclosure - a zonotope that contains every set of the union (the iterative union)
//           support - the largest support value over the sets along each row of A (k, n): (k, 1)
//
// Outputs:
//           Zu - the generators of the enclosure, unit length, scaled, with the center moved
//
// See also: Zonotope::unite, ConZonotope::unite
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contSet/@zonotope/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The generators of the zonotope as columns (n x m), each of unit length.
Tensor aux_unit_generators(const Zonotope &enclosure) {
    const Tensor &G0 = enclosure.generators().matrix_transpose();
    const Tensor length = G0.square().sum(-2, true).sqrt();
    return G0.multiply(length.ones_like().divide(length));
}

/// The program min sum(scal) s.t. A c + |A G| scal >= d, scal >= 0 in the variables (c, scal).
LinProg aux_program(const Tensor &A, const Tensor &G, const Tensor &d, int64_t n) {
    const int64_t ng = G.shape().back();
    const Tensor AG = A.matmul(G).abs();
    const int64_t k = A.shape()[0];
    LinProg lp;
    lp.n = int(n + ng);
    lp.f.assign(lp.n, 0.0);
    std::fill(lp.f.begin() + n, lp.f.end(), 1.0);
    const std::vector<double> a = A.data(), ag = AG.data(), dv = d.data();
    for (int64_t i = 0; i < k; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            lp.Aineq.push_back(-a[i * n + j]);
        }
        for (int64_t j = 0; j < ng; ++j) {
            lp.Aineq.push_back(-ag[i * ng + j]);
        }
        lp.bineq.push_back(-dv[i]);
    }
    // scal >= 0
    for (int64_t j = 0; j < ng; ++j) {
        for (int64_t l = 0; l < n + ng; ++l) {
            lp.Aineq.push_back(l == n + j ? -1.0 : 0.0);
        }
        lp.bineq.push_back(0.0);
    }
    return lp;
}

/// The zonotope of the solution: the center c, the first n variables, and the unit generators
/// scaled by the rest.
Zonotope aux_solution_zonotope(const Tensor &G, const LinProgResult &r, int64_t n) {
    const int64_t ng = G.shape().back();
    const Tensor c = Tensor::like(G, std::vector<double>(r.x.begin(), r.x.begin() + n), {n, 1});
    // the scaling of the generators is the second part of the solution
    const Tensor scal = Tensor::like(G, std::vector<double>(r.x.begin() + n, r.x.end()), {1, ng});
    return Zonotope(c.squeeze(-1), G.multiply(scal).matrix_transpose());
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope priv_union_linprog(const Zonotope &iterative,
                            const std::function<Tensor(const Tensor &)> &support) {
    // 1. the enclosure without zero generators
    const Zonotope enclosure = iterative.compact("zeros", machine_eps(iterative.center().dtype()));
    // 2. its generators of unit length
    const Tensor G = aux_unit_generators(enclosure);
    // 3. the dimension
    const int64_t n = enclosure.dim();
    // 4. the facet normals A of the enclosure
    const auto [A, unused] =
        priv_zonotope_halfspaces(Zonotope(enclosure.center().zeros_like(), enclosure.generators()));
    // 5. the largest support values over the sets along the normals
    const Tensor d = support(A);
    // 6. the program: the center c and the scaling scal that cover d along every normal, least scal
    const LinProg lp = aux_program(A, G, d, n);
    // 7. its solution
    const LinProgResult r = linprog(lp);
    // 8. a union without a solution is an error
    if (r.status != LinProgResult::Status::optimal) {
        CORA_FAIL(Error::solver_issue, "unite: the linear program of 'linprog' has no solution");
    }
    // 9. the zonotope of the scaled unit generators around the center
    return aux_solution_zonotope(G, r, n);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
