"""test_nonlinear_verify - the verifier hands a nonlinear property to its branch and bound

An instance with a real NonlinearProperty object, but without a reference parser and without onnx: the
session and the branch and bound are replaced, so that the test needs torch alone. It checks that the
counterexample writer gets the property's query and that the verdict comes back. """

# Authors:       Claude Opus 5.6
# Written:       28-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import types
import unittest
from unittest import mock


try:
    import numpy  # noqa: F401
    import torch  # noqa: F401  cora.nn.verify imports it
except ImportError:
    raise unittest.SkipTest("needs numpy and torch") from None

from cora.nn import counterexample, nonlinear_property, verify


class NonlinearVerify(unittest.TestCase):
    def test_verdict_of_the_branch_and_bound(self):
        prop = nonlinear_property.NonlinearProperty.__new__(nonlinear_property.NonlinearProperty)
        prop.query, prop.num_inputs, prop.num_outputs = object(), 2, 1
        instance = verify.Instance("f.onnx", object(), "", None, "", nonlinear=(prop, []))
        session = types.SimpleNamespace(
            get_inputs=lambda: [types.SimpleNamespace(name="X", shape=[1, 2])])
        with mock.patch.object(counterexample, "_session_v2", return_value=session), \
                mock.patch.object(nonlinear_property, "branch_and_bound",
                                  return_value=("unsat", None, {"boxes": 1})), \
                mock.patch.object(verify, "Property", wraps=verify.Property) as writer:
            result = verify.verify(instance, 1.0)
        self.assertEqual(result.status, "unsat")
        self.assertEqual(result.stats["nonlinear_boxes"], 1)
        self.assertIs(writer.call_args.args[4], prop.query)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
