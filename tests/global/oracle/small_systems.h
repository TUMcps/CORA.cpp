// small_systems - two-state systems that a search found, on which a choice of the adaptive runs
//
// shows
//
// Equation i is s_i times a sum of terms of z_j = x_j / s_j, with u added to the last one of a
// system with an input. The start set is the box with center c_i s_i and radius r_i s_i.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace test::small_systems {

/// The monomial of a term in z_a, z_b and the input.
enum class Term { a, ab, aab, sin_a, aa, au };

/// c times a monomial.
struct Summand {
    double c;
    Term kind;
    int a = 0, b = 0;
};

/// The monomial of the kind in a, b and the input u.
inline cora::tensor::Expr monomial(Term kind, const cora::tensor::Expr &a,
                                   const cora::tensor::Expr &b,
                                   const std::vector<cora::tensor::Expr> &u) {
    if (kind == Term::ab) {
        return a * b;
    }
    if (kind == Term::aab) {
        return a * a * b;
    }
    if (kind == Term::sin_a) {
        return sin(a);
    }
    if (kind == Term::aa) {
        return a * a;
    }
    return kind == Term::au ? a * u[0] : a;
}

/// A two-state system, its start box, the radius of its input set and the horizon.
struct Small {
    std::vector<double> scale, center, radius;
    std::vector<std::vector<Summand>> equations;
    int64_t inputs = 0;
    double input_radius = 0, horizon = 0;

    cora::dynamics::NonlinearSys sys() const {
        using cora::tensor::Expr;
        const auto f = [s = *this](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            std::vector<Expr> z, out;
            for (std::size_t i = 0; i < s.scale.size(); ++i) {
                z.push_back(x[i] * (1.0 / s.scale[i]));
            }
            for (std::size_t i = 0; i < s.scale.size(); ++i) {
                // the sum in the order of the search, which the rounding follows
                Expr e = 0.0 * z[0];
                for (const Summand &t : s.equations[i]) {
                    const Expr &a = z[std::size_t(t.a)], &b = z[std::size_t(t.b)];
                    e = e + t.c * monomial(t.kind, a, b, u);
                }
                if (s.inputs > 0 && i + 1 == s.scale.size()) {
                    e = e + u[0];
                }
                out.push_back(s.scale[i] * e);
            }
            return out;
        };
        return cora::dynamics::NonlinearSys(f, int64_t(scale.size()), inputs);
    }

    cora::sets::Zonotope start() const {
        return {cora::Tensor({center[0] * scale[0], center[1] * scale[1]}),
                cora::Tensor({{radius[0] * scale[0], 0.0}, {0.0, radius[1] * scale[1]}})};
    }

    std::optional<cora::sets::Zonotope> input() const {
        if (inputs == 0) {
            return std::nullopt;
        }
        return cora::sets::Zonotope(cora::Tensor({0.0}), input_radius > 0
                                                             ? cora::Tensor({{input_radius}})
                                                             : cora::Tensor::zeros({0, 1}));
    }
};

} // namespace test::small_systems

// ---------------------------------------  END OF CODE  ---------------------------------------- //
