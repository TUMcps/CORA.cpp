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
//           L - the gain (n, 1) of least bound on the volume, the solution of a linear program;
//               Error::not_converged if it has none. Any gain gives an enclosure, so the answer
//               needs no check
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


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The k generators of a subset (its indices from S[at] on) as an n x k row-major matrix.
std::vector<double> aux_columns(const HostZonotope &H, const std::vector<int64_t> &S,
                                std::size_t at, int64_t k) {
    std::vector<double> Q(std::size_t(H.n * k));
    for (int64_t r = 0; r < H.n; ++r) {
        for (int64_t j = 0; j < k; ++j) {
            Q[std::size_t(r * k + j)] = H.G[std::size_t(r * H.m + S[at + std::size_t(j)])];
        }
    }
    return Q;
}

/// The volume of the zonotope, 2^n times the sum of |det| over the n-subsets of its generators.
double aux_volume(const HostZonotope &H, double scale) {
    double a = 0.0;
    const std::vector<int64_t> full = priv_zonotope_subsets(H.m, H.n);
    for (std::size_t at = 0; at < full.size(); at += std::size_t(H.n)) {
        a += scale * std::abs(priv_zonotope_determinant(aux_columns(H, full, at, H.n), H.n));
    }
    return a;
}

/// The unit normals v_i of the (n-1)-subsets of the generators (rows of `normals`) and their
/// bounds b_i.
struct Faces {
    std::vector<double> b, normals;
};

/// The faces of the zonotope with the strip's half-width phi.
Faces aux_faces(const HostZonotope &H, double scale, double phi) {
    Faces out;
    const int64_t n = H.n;
    // the (n-1)-subsets: one for n = 1, whose cross product is 1
    const std::vector<int64_t> faces = priv_zonotope_subsets(H.m, n - 1);
    const std::size_t count = n == 1 ? 1 : faces.size() / std::size_t(n - 1);
    for (std::size_t s = 0; s < count; ++s) {
        const std::vector<double> v =
            priv_zonotope_cross(aux_columns(H, faces, s * std::size_t(n - 1), n - 1), n);
        double length = 0.0;
        for (const double x : v) {
            length += x * x;
        }
        length = std::sqrt(length);
        if (length == 0.0) {
            continue; // dependent generators bound no volume
        }
        out.b.push_back(scale * phi * length);
        for (const double x : v) {
            out.normals.push_back(x / length);
        }
    }
    return out;
}

/// The program min a r + b'z s.t. |1 - c1 lambda| <= r, |v_i' lambda| <= z_i in (lambda, r, z).
LinProg aux_program(const std::vector<double> &c1, double a, const Faces &f) {
    const int64_t n = int64_t(c1.size()), nz = int64_t(f.b.size()), vars = n + 1 + nz;
    LinProg lp;
    lp.n = int(vars);
    lp.f.assign(std::size_t(vars), 0.0);
    lp.f[std::size_t(n)] = a;
    std::copy(f.b.begin(), f.b.end(), lp.f.begin() + n + 1);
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
        row(1.0, f.normals.data() + i * n, n + 1 + i, 0.0);
        row(-1.0, f.normals.data() + i * n, n + 1 + i, 0.0);
    }
    return lp;
}

/// The first n entries (lambda) of the program's solution as a column like C.
Tensor aux_solve(const Tensor &C, const LinProg &lp, int64_t n) {
    const LinProgResult res = linprog(lp, false);
    if (res.status != LinProgResult::Status::optimal) {
        CORA_FAIL(Error::not_converged, std::string("'alamo-volume': the linear program of the "
                                                    "gain has no solution"));
    }
    return Tensor::like(C, std::vector<double>(res.x.begin(), res.x.begin() + n), {n, 1});
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_gain_alamo_volume(const Zonotope &Z, const Tensor &C, const Tensor &phi) {
    // 1. the zonotope and the strip on the host
    const HostZonotope H = priv_host_zonotope(Z);
    const std::vector<double> c1 = C.slice(-2, 0, 1).data();
    const double scale = std::pow(2.0, double(H.n));
    // 2. the volume, and the normals and bounds of the faces
    const double a = aux_volume(H, scale);
    const Faces faces = aux_faces(H, scale, phi.slice(-2, 0, 1).item());
    // 3. the program of the least bound, its lambda
    return aux_solve(C, aux_program(c1, a, faces), H.n);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
