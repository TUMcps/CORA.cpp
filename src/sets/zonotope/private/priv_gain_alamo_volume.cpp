// priv_gain_alamo_volume - the gain "alamo-volume" of intersect_strip
//
// Syntax:
//           Tensor L = priv_gain_alamo_volume(Z, C, phi);
//
// Inputs:
//           Z - a single zonotope with generators G (the columns)
//           C - the strip normal (1, n)
//           phi - the strip half-width as a column (1, 1)
//
// Outputs:
//           L - the gain (n, 1) of least bound on the volume, the solution of a linear program
//
// Raises Error::not_converged if the program has no solution. Any gain gives an enclosure of the
// intersection, so the program's answer needs no check.
//
// See also: Zonotope::intersect_strip
//
// References:
//    [1] T. Alamo, J. M. Bravo, E. F. Camacho. "Guaranteed state estimation by zonotopes",
//        Automatica 41(6), 2005.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/intersectStrip.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor priv_gain_alamo_volume(const Zonotope &Z, const Tensor &C, const Tensor &phi) {
    const HostZonotope H = priv_host_zonotope(Z);
    const int64_t n = H.n;
    const std::vector<double> c1 = C.slice(-2, 0, 1).data();
    const double phi1 = phi.slice(-2, 0, 1).item(), scale = std::pow(2.0, double(n));
    // the generators of a subset as an n x k row-major matrix
    const auto columns = [&](const std::vector<int64_t> &S, std::size_t at, int64_t k) {
        std::vector<double> Q(std::size_t(n * k));
        for (int64_t r = 0; r < n; ++r) {
            for (int64_t j = 0; j < k; ++j) {
                Q[std::size_t(r * k + j)] = H.G[std::size_t(r * H.m + S[at + std::size_t(j)])];
            }
        }
        return Q;
    };
    double a = 0.0;
    const std::vector<int64_t> full = priv_zonotope_subsets(H.m, n);
    for (std::size_t at = 0; at < full.size(); at += std::size_t(n)) {
        a += scale * std::abs(priv_zonotope_determinant(columns(full, at, n), n));
    }
    // the (n-1)-subsets: one for n = 1, whose cross product is 1
    std::vector<double> b, normals;
    const std::vector<int64_t> faces = priv_zonotope_subsets(H.m, n - 1);
    const std::size_t count = n == 1 ? 1 : faces.size() / std::size_t(n - 1);
    for (std::size_t s = 0; s < count; ++s) {
        const std::vector<double> v =
            priv_zonotope_cross(columns(faces, s * std::size_t(n - 1), n - 1), n);
        double length = 0.0;
        for (const double x : v) {
            length += x * x;
        }
        length = std::sqrt(length);
        if (length == 0.0) {
            continue; // dependent generators bound no volume
        }
        b.push_back(scale * phi1 * length);
        for (const double x : v) {
            normals.push_back(x / length);
        }
    }
    // the program min a r + b'z s.t. |1 - c1 lambda| <= r, |v_i' lambda| <= z_i, row by row
    const int64_t nz = int64_t(b.size()), vars = n + 1 + nz;
    LinProg lp;
    lp.n = int(vars);
    lp.f.assign(std::size_t(vars), 0.0);
    lp.f[std::size_t(n)] = a;
    std::copy(b.begin(), b.end(), lp.f.begin() + n + 1);
    const auto row = [&](double sign, const double *v, int64_t slack, double rhs) {
        std::vector<double> r(std::size_t(vars), 0.0);
        for (int64_t j = 0; j < n; ++j) {
            r[std::size_t(j)] = sign * v[j];
        }
        r[std::size_t(slack)] = -1.0;
        lp.Aineq.insert(lp.Aineq.end(), r.begin(), r.end());
        lp.bineq.push_back(rhs);
    };
    // the rows of r, then those of each z_i
    row(-1.0, c1.data(), n, -1.0);
    row(1.0, c1.data(), n, 1.0);
    for (int64_t i = 0; i < nz; ++i) {
        row(1.0, normals.data() + i * n, n + 1 + i, 0.0);
        row(-1.0, normals.data() + i * n, n + 1 + i, 0.0);
    }
    const LinProgResult res = linprog(lp, false);
    if (res.status != LinProgResult::Status::optimal) {
        CORA_FAIL(Error::not_converged, std::string("'alamo-volume': the linear program of the "
                                                    "gain has no solution"));
    }
    return Tensor::like(C, std::vector<double>(res.x.begin(), res.x.begin() + n), {n, 1});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
