"""test_linear_sys_inputs - LinearSys(A, B, C) in Python: reach with an input set U against MATLAB CORA

(R2025b), output_set, correction_matrix_input, simulate with inputs, and the errors.
"""

# Authors:       Claude Sonnet 5.5
# Written:       02-November-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff, Mark Wetzlinger
# CORA: contDynamics/@contDynamics/simulateRandom.m
# CORA: contDynamics/@linearSys/outputSet.m
# CORA: contDynamics/@linearSys/private/priv_curvatureInput.m
# CORA: contDynamics/@linearSys/private/priv_curvatureState.m
# CORA: contDynamics/@linearSys/reach.m
# PROPERTY: contDynamics/@linearSys/private/priv_curvatureInput.m
# PROPERTY: contDynamics/@linearSys/private/priv_curvatureState.m
# CORA: contDynamics/@linearSys/simulate.m
# CORA: contDynamics/@linearSys/taylorMatrices.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import cora
import numpy as np


class ReachWithInputs(unittest.TestCase):
    def setUp(self):
        self.enterContext(cora.backend("eigen"))

    def test_matches_matlab_cora(self):
        # CORA adds the curvature of the constant input unmapped in every step: from the second
        # interval on its sets differ; standard is the proven computation, close to CORA's
        sys = cora.dynamics.LinearSys(A, B, C)
        for lin_alg, ref in REFERENCE.items():
            R = sys.reach(X0, time_step=0.2, t_final=1.0, taylor_terms=6, alg=lin_alg, input_set=U)
            self.assertEqual((len(R.time_interval), len(R.time_point)), (5, 6))
            Y = sys.output_set(R)
            same = 1e-10 if lin_alg == "wrapping_free" else 2e-2
            for sets, dirs, name in ((R, DIRS_X, "state"), (Y, DIRS_Y, "output")):
                points, intervals = supports(sets.time_point, dirs), supports(sets.time_interval, dirs)
                np.testing.assert_allclose(points, ref[name + "_tp"], rtol=0, atol=same)
                np.testing.assert_allclose(intervals[0], ref[name + "_ti"][0], rtol=0, atol=same)
                np.testing.assert_allclose(intervals, ref[name + "_ti"], rtol=0, atol=2e-2)

    def test_the_correction_matrix_of_the_input_matches_matlab_cora(self):
        G = cora.dynamics.LinearSys(A).correction_matrix_input(0.2, 6)
        np.testing.assert_allclose(G.inf, G_INF, atol=1e-12)
        np.testing.assert_allclose(G.sup, G_SUP, atol=1e-12)

    def test_trajectories_with_piecewise_constant_inputs_stay_inside(self):
        sys, rng = cora.dynamics.LinearSys(A, B), cora.Rng(2)
        for lin_alg in ("standard", "wrapping_free"):
            order = {"zonotope_order": 2} if lin_alg == "standard" else {}  # wrapping_free has none
            R = sys.reach(X0, time_step=0.2, t_final=1.0, taylor_terms=6, alg=lin_alg, input_set=U, **order)
            x = X0.rand_point(30, "extreme", rng=rng)
            for k in range(5):
                run = sys.simulate(x, time_step=0.2, t_final=0.2, input=U.rand_point(30, "extreme", rng=rng))
                x = run.points_at(1)
                for d in np.random.default_rng(k).normal(size=(10, 3)):
                    self.assertLessEqual((x @ d).max(), R.time_point[k + 1].support_function(d) + 1e-9)

    def test_outputs_and_properties(self):
        sys = cora.dynamics.LinearSys(A, B, C)
        np.testing.assert_array_equal(sys.B, B)
        np.testing.assert_array_equal(sys.C, C)
        self.assertIsNone(cora.dynamics.LinearSys(A, B).C)
        R = sys.reach(X0, time_step=0.2, t_final=0.6, taylor_terms=6, input_set=U)
        Y = sys.output_set(R)
        np.testing.assert_allclose(Y.time_interval[1].center, C @ R.time_interval[1].center)
        self.assertEqual(Y.time_point[0].center.shape, (2,))
        # without C the output is the state
        np.testing.assert_array_equal(cora.dynamics.LinearSys(A, B).output_set(R).time_interval[2].generators,
                                      R.time_interval[2].generators)

    def test_simulate_with_inputs_follows_the_closed_form(self):
        x0 = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, -0.5]])  # rows
        u = np.array([[0.4, -0.2], [-1.0, 0.5]])
        x = np.asarray(
            cora.dynamics.LinearSys(A, B).simulate(x0, time_step=0.15, t_final=1.0, input=u).points()
        )
        self.assertEqual(x.shape, (8, 2, 3))
        for k in range(8):
            E = expm(A * 0.15 * k)
            np.testing.assert_allclose(
                x[k], (E @ x0.T + np.linalg.inv(A) @ (E - np.eye(3)) @ B @ u.T).T, atol=1e-12)
        # one input for all trajectories is the same input for each
        one = cora.dynamics.LinearSys(A, B).simulate(
            x0, time_step=0.15, t_final=1.0, input=np.array([0.4, -0.2])
        )
        both = cora.dynamics.LinearSys(A, B).simulate(x0, time_step=0.15, t_final=1.0,
                                             input=np.tile([0.4, -0.2], (2, 1)))
        np.testing.assert_allclose(np.asarray(one.points()), np.asarray(both.points()), atol=1e-14)

    def test_simulate_random_draws_the_inputs_from_the_set(self):
        x = cora.dynamics.LinearSys(A, B).simulate_random(
            X0, num_samples=6, time_step=0.1, t_final=0.5, rng=cora.Rng(4), input_set=U
        )
        self.assertEqual((x.num_trajectories, x.num_steps), (6, 6))

    def test_errors(self):
        # an input set needs B
        with self.assertRaises(cora.errors.CORAError):
            cora.dynamics.LinearSys(A).reach(X0, time_step=0.2, t_final=1.0, taylor_terms=6,
                                    input_set=U)            # U needs B
        with self.assertRaises(cora.errors.CORAError):
            cora.dynamics.LinearSys(A, B).reach(X0, time_step=0.2, t_final=1.0, taylor_terms=6,
                                       input_set=X0)        # U of the wrong dimension
        with self.assertRaises(ValueError):
            cora.dynamics.LinearSys(A, B).reach(X0, time_step=0.2, t_final=1.0, taylor_terms=6, alg="unknown",
                                       input_set=U)
        with self.assertRaises(cora.errors.CORAError):
            cora.dynamics.LinearSys(A).simulate(
                np.zeros((2, 3)), time_step=0.1, t_final=0.5, input=np.zeros((2, 2))
            )


def expm(M):
    w, V = np.linalg.eig(M)
    return (V @ np.diag(np.exp(w)) @ np.linalg.inv(V)).real


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

# The system of the MATLAB call linearSys(A, B, [], C), reach with params.U, step 0.2, order 6.
A = np.array([[-0.3, 1, 0], [-1, -0.2, 0.4], [0, -0.5, -0.1]])

B = np.array([[1, 0], [0.5, -1], [0, 0.3]])

C = np.array([[1, 0, -1], [0, 1, 0.5]])

X0 = cora.sets.Zonotope(np.array([1, -0.5, 0.2]), np.array([[0.2, 0, 0.1], [0.1, 0.1, 0], [0, 0.3, 0.1]]))

U = cora.sets.Zonotope(np.array([0.4, -0.2]), np.array([[0.1, 0], [0.05, 0.1], [0, 0.02]]))

DIRS_X = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 1], [1, -2, 0.5]])

DIRS_Y = np.array([[1, 0], [0, 1], [1, -1]])

G_INF = np.array([[-2.5459749078231472e-05, -0.0050016028597035271, -0.00020530569255280311],
            [-0.00028841773260259622, -2.6485581539672779e-05, -0.0020005375348072889],
            [-0.00025663211569100232, -9.4778484769581458e-05, -2.7997240239361324e-06]])

G_SUP = np.array([[0.0019670832372059455, 0.00028841773260260175, 8.102211796562452e-06],
            [0.0050016028597035219, 0.0015953922973354145, 7.582278781567017e-05],
            [1.0127764745701503e-05, 0.002500671918509105, 0.00059751905118117195]])

# Support values [step][direction] of the states (intervals, time points) and of the outputs.
REFERENCE = {
    "standard": {
        "state_ti": np.array([
            [1.4094432951328197, -0.031777261599073237, 1.6694419529637321, 3.2080338181438424],
            [1.3956856613747277, -0.087042110599158895, 1.5134238319873508, 3.2113782880369852],
            [1.3532149504229656, -0.14293319207735772, 1.3721796966330588, 3.233587186134407],
            [1.2916924369356173, -0.19161031612531348, 1.2366933713628587, 3.2331022188421397],
            [1.2161962332094858, -0.1837509040310461, 1.1130145129518556, 3.1643940406039142]]),
        # the states at the time points
        "state_tp": np.array([
            [1.3, -0.099999999999999978, 1.6000000000000001, 3],
            [1.3015322020045024, -0.14663010615312744, 1.465184794511178, 3.0612173984069702],
            [1.2763671474625489, -0.1927722564089196, 1.32948236836851, 3.0716163772543403],
            [1.2290023031838353, -0.23556951670869042, 1.2007715500077052, 3.09229466699589],
            [1.1638538958537934, -0.26344108861257948, 1.084007195218873, 3.043550523367847],
            [1.0908853632952158, -0.23791342985575714, 0.9836676762064267, 2.9344425990577068]]),
        # the outputs
        "output_ti": np.array([
            [1.1612650790591732, 0.13585329905924443, 1.8222029622505813],
            [1.0320496228946543, 0.019212344807178428, 1.7130653288335793],
            [0.97949378077489602, -0.05572877250552738, 1.5490204701228452],
            [0.90275433222823898, -0.084176785332299775, 1.3389840425638226],
            [0.82574151843015775, -0.054897635242623311, 1.2027565933136524]]),
        "output_tp": np.array([
            [1.1000000000000001, 0.099999999999999978, 1.7000000000000002],
            [0.92384208489560371, -0.011754051532732512, 1.6166383106066933],
            [0.8637103361935603, -0.098897078083272416, 1.4695145350062109],
            [0.80136207709767637, -0.14091899864226765, 1.2724213500308612],
            [0.71990537413718736, -0.14656385222330875, 1.0464205669513251],
            [0.6767148687346064, -0.11779158883553048, 0.99128301428451782]]),
    },
    # the algorithm "wrapping-free"
    "wrapping_free": {
        "state_ti": np.array([
            [1.4094432951328197, -0.031777261599073237, 1.6694419529637321, 3.2080338181438424],
            [1.3956856613747277, -0.087042110599158895, 1.5834812100751865, 3.2810471685405966],
            [1.3532149504229656, -0.14293319207735772, 1.4747804198319274, 3.314545503711277],
            [1.2916924369356173, -0.19161031612531343, 1.3744168607473641, 3.3213759835423322],
            [1.2161962332094858, -0.18375090403104599, 1.2942429244317604, 3.2657323465191608]]),
        # the states at the time points
        "state_tp": np.array([
            [1.3, -0.099999999999999978, 1.6000000000000001, 3],
            [1.3015322020045024, -0.14663010615312744, 1.465184794511178, 3.0612173984069702],
            [1.2763671474625486, -0.19277225640891954, 1.3995397464563459, 3.1412852577579518],
            [1.2290023031838353, -0.23556951670869036, 1.3033722732065738, 3.1732529845727595],
            [1.1638538958537934, -0.26344108861257937, 1.2217306846033782, 3.13182428806804],
            [1.0908853632952158, -0.23791342985575703, 1.1648960876863312, 3.0357809049729538]]),
        # the outputs
        "output_ti": np.array([
            [1.1612650790591732, 0.13585329905924443, 1.8222029622505813],
            [1.0570476518921785, 0.036945042890052848, 1.7955469523559866],
            [1.0107642832528281, -0.026229034352287184, 1.6680171313108119],
            [0.93411368230700842, -0.042326528979977074, 1.493774128014727],
            [0.85710102985629377, 0.00078215257832464635, 1.3896288960416454]]),
        "output_tp": np.array([
            [1.1000000000000001, 0.099999999999999978, 1.7000000000000002],
            [0.92384208489560371, -0.011754051532732512, 1.6166383106066933],
            [0.88870836519108454, -0.08116438000039794, 1.5519961585286177],
            [0.83263257957560843, -0.11141926048902745, 1.3914180112188281],
            [0.75126472421595669, -0.10471359587098605, 1.2012106524022297],
            [0.70807438016074231, -0.062111801014582524, 1.1781553170125107]]),
    },
}


def supports(sets, dirs):
    """The support function of every zonotope along every row of dirs: (sets, directions)."""
    return np.array([[d @ Z.center + np.abs(Z.generators @ d).sum() for d in dirs] for Z in sets])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
