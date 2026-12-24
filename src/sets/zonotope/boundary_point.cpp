// boundary_point - where a ray from a point of a zonotope leaves it
//
// The ray starts at `start` and runs in direction dir. In dimension 1 the zonotope is the segment c
// +- sum |G|. From the center the step is 1 over the zonotope norm of dir, from another start it is
// the optimum of a linear program. Not for a batch.
//
// Syntax:
//           x = Z.boundary_point(dir);
//           x = Z.boundary_point(dir, start);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           dir - the direction, nonzero (n)
//           start - the point of Z the ray starts at (n); default: the center
//
// Outputs:
//           x - start + t dir for the largest t that stays in Z (n)
//
// See also: contains, support_function

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonotope/boundaryPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/zonotope/private/priv.h"
#include <optional>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The largest t with start + t dir in the zonotope: max t s.t. c + G beta = start + t dir,
/// |beta|_inf <= 1, t >= 0 (a linear program in (t, beta)).
double aux_exit_step(const HostZonotope &Z, const std::vector<double> &dir,
                     const std::vector<double> &start) {
    LinProg lp;
    lp.n = int(1 + Z.m);
    lp.f.assign(lp.n, 0.0);
    lp.f[0] = -1.0;
    lp.Aeq.assign(std::size_t(Z.n * lp.n), 0.0);
    for (int64_t i = 0; i < Z.n; ++i) {
        lp.Aeq[i * lp.n] = dir[i];
        for (int64_t j = 0; j < Z.m; ++j) {
            lp.Aeq[i * lp.n + 1 + j] = -Z.G[i * Z.m + j];
        }
        lp.beq.push_back(Z.c[i] - start[i]);
    }
    lp.lb.assign(lp.n, -1.0);
    lp.ub.assign(lp.n, 1.0);
    lp.lb[0] = 0.0;
    lp.ub[0] = std::numeric_limits<double>::infinity();
    const LinProgResult r = linprog(linprog_scale_rows(lp), false);
    if (r.status != LinProgResult::Status::optimal) {
        CORA_FAIL(Error::solver_issue, "the linear program has no solution");
    }
    // the program minimizes -t, so the largest step t along the direction is -fval
    return -r.fval;
}

/// The boundary point along dir from the center, which the entry with a start checks.
Tensor aux_from_center(const Zonotope &Z, const Tensor &dir) {
    return Z.boundary_point(dir, Z.center());
}

/// Whether the start s is the center of the zonotope.
bool aux_is_center(const HostZonotope &Z, const std::vector<double> &s) {
    bool at_center = true;
    for (int64_t i = 0; i < Z.n; ++i) {
        at_center = at_center && within_tol(Z.c[i], s[i]);
    }
    return at_center;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::boundary_point are wrong.
void aux_check_inputs(const Zonotope &self, const Tensor &c, const Tensor &dir,
                      const Tensor &start) {
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("a linear program per zonotope; it supports a single "
                              "zonotope, not a batch"));
    }
    if (!(is_vector(dir, self.dim()) && dir.ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "dir must be a vector of the dimension " + std::to_string(self.dim()) +
                      " of the zonotope, got the shape " + shape_text(dir.shape()));
    }
    if (!(is_vector(start, self.dim()) && start.ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "start must be a vector of the dimension " + std::to_string(self.dim()) +
                      " of the zonotope, got the shape " + shape_text(start.shape()));
    }
    // a zero direction has no boundary point, a start outside no ray
    bool zero = true;
    for (const double x : dir.data()) {
        zero = zero && within_tol(x, 0.0);
    }
    if (!(!zero)) {
        CORA_FAIL(Error::wrong_value, std::string("dir has to be a nonzero vector"));
    }
    // within the tolerance: a start on the boundary is computed with rounding
    if (!(self.contains(start, "exact", resolve_tol(std::nullopt, start.dtype())))) {
        CORA_FAIL(Error::wrong_value, std::string("start has to be a point of the zonotope"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::boundary_point(const Tensor &dir) const { return aux_from_center(*this, dir); }

Tensor Zonotope::boundary_point(const Tensor &dir, const Tensor &start) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, c_, dir, start);
    }

    // 1. direction and start as numbers
    const std::vector<double> d = dir.data(), s = start.data();
    // 2. in one dimension the zonotope is the segment c +- sum |G|
    if (dim() == 1) {
        const Tensor r = G_.abs().sum(-2);
        return d[0] < 0 ? c_ - r : c_ + r;
    }
    // 3. the zonotope as numbers
    const HostZonotope Z = priv_host_zonotope(*this);
    // 4. from the center the zonotope norm of dir is the factor 1 / t
    if (aux_is_center(Z, s)) {
        const HostZonotope centered{Z.n, Z.m, std::vector<double>(Z.n, 0.0), Z.G};
        return c_ + dir / priv_zonotope_norm(centered, d);
    }
    // 5. from another start the program gives the step
    return start + dir * aux_exit_step(Z, d, s);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
