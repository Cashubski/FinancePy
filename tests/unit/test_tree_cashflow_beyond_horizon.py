"""The swaption kernels must reject a cashflow that maps to a node past the
end of the tree arrays.

bermudan_swaption_tree_fast places each coupon on the nearest node,
n = round(t_cpn / dt), and writes fixed_leg_flows[n] and float_leg_values[n].
The kernels are compiled by numba without bounds checking, so a flow beyond
the last node is not an IndexError. On master the BK kernel raises
FinError("Cashflow beyond tree maturity") for such a flow, while the HW and
BDT kernels write past their arrays and abort the interpreter ("double free
or corruption", or "Fatal Python error: Aborted" under pytest). Pytest cannot
therefore report the HW and BDT cases of test_kernel_rejects_flow_beyond_tree,
or test_hw_kernel_rejects_half_step_beyond_tree, as failures on master: the
test run dies in bermudan_swaption instead.

The HW kernel rounds a coupon onto its node with round(), which sends an exact
half step to the even neighbour, while maturity_step uses int(x + 0.5), which
sends it up. A last flow half a step past an even last node therefore passes the
coupon guard and still writes the terminal row past the arrays, so the HW kernel
also checks maturity_step. BDT and BK use int(x + 0.5) for both.

The other tests pass on master and on the branch. They show that the guards
admit a flow on the last node and leave ordinary product valuations alone.
"""

import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.bdt_tree import BDTTree
from financepy.models.bk_tree import BKTree
from financepy.models.hw_tree import HWTree
from financepy.products.rates.ibor_bermudan_swaption import IborBermudanSwaption
from financepy.products.rates.ibor_swaption import IborSwaption
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import ExerciseTypes, SwapTypes

TREES = ["HW", "BDT", "BK"]
RATE = 0.05

# 50 steps to 1.0 give 52 nodes 0.02 apart; the last node, number 51, is at 1.02
NUM_STEPS = 50
TREE_MAT = 1.0
DT = TREE_MAT / NUM_STEPS
EXPIRY = 0.5  # node 25
LAST_NODE_TIME = TREE_MAT + DT  # 1.02, node 51
BEYOND_TIME = TREE_MAT + 2 * DT  # 1.04 maps to node 52, past the arrays


def flat_df(t):
    return np.exp(-RATE * t)


def make_tree(name, num_steps):
    if name == "HW":
        return HWTree(0.01, 0.1, num_steps)
    if name == "BDT":
        return BDTTree(0.2, num_steps)
    return BKTree(0.2, 0.1, num_steps)


def built_tree(name):
    """The named tree built to TREE_MAT on a flat RATE curve."""
    model = make_tree(name, NUM_STEPS)
    df_times = np.linspace(0.0, 3.0, 7)
    model.build_tree(TREE_MAT, df_times, flat_df(df_times))
    return model


########################################################################################


@pytest.mark.parametrize("tree", TREES)
def test_kernel_rejects_flow_beyond_tree(tree):
    """A flow at 1.04 maps to node 52 of a 52 node tree and must raise. On master
    BK already raises; HW and BDT abort the interpreter."""

    model = built_tree(tree)
    cpn_times = np.array([EXPIRY, TREE_MAT, BEYOND_TIME])
    cpn_flows = np.array([0.0, 0.025, 0.025])

    with pytest.raises(FinError, match="Cashflow beyond tree maturity"):
        model.bermudan_swaption(
            EXPIRY, BEYOND_TIME, 1.0, 1.0, cpn_times, cpn_flows, ExerciseTypes.EUROPEAN
        )


@pytest.mark.parametrize("tree", TREES)
def test_flow_on_last_node_is_accepted(tree):
    """A flow at 1.02 sits on node 51, the last one, and is inside the arrays.
    Both values are finite and receiver minus payer is the forward swap value:
    the fixed flows at 1.0 and 1.02 sit on nodes 50 and 51 and the expiry on
    node 25, so no placement adjustment enters."""

    model = built_tree(tree)
    cpn_times = np.array([EXPIRY, TREE_MAT, LAST_NODE_TIME])
    cpn_flows = np.array([0.0, 0.025, 0.025])

    pay, rec = model.bermudan_swaption(
        EXPIRY, LAST_NODE_TIME, 1.0, 1.0, cpn_times, cpn_flows, ExerciseTypes.EUROPEAN
    )

    assert np.isfinite(pay) and np.isfinite(rec)
    assert pay >= 0.0 and rec >= 0.0

    # Fixed leg, principal included, less the par floating leg at expiry: 0.022506
    forward_swap = 0.025 * flat_df(TREE_MAT) + 1.025 * flat_df(LAST_NODE_TIME) - flat_df(EXPIRY)
    # Off by 2.7e-16 (HW), 1.2e-16 (BDT) and 1.6e-11 (BK)
    assert rec - pay == pytest.approx(forward_swap, abs=1e-9)


# 7 steps to 1.75 give dt = 0.25 exactly and 9 nodes, 0 to 2.0 in steps of 0.25. A flow
# at 2.125 is 8.5 steps: round() puts it on node 8, the last, while int(8.5 + 0.5) is 9.
HALF_STEP_NUM_STEPS = 7
HALF_STEP_TREE_MAT = 1.75
HALF_STEP_DT = HALF_STEP_TREE_MAT / HALF_STEP_NUM_STEPS  # 0.25
HALF_STEP_LAST_NODE = HALF_STEP_NUM_STEPS + 1  # node 8 at 2.0
HALF_STEP_EXPIRY = 4 * HALF_STEP_DT  # 1.0, node 4
HALF_STEP_BEYOND_TIME = (HALF_STEP_LAST_NODE + 0.5) * HALF_STEP_DT  # 2.125


def test_hw_kernel_rejects_half_step_beyond_tree():
    """A last flow 8.5 steps out on a 9 node HW tree rounds to node 8, inside the
    arrays, so the coupon guard does not fire, but maturity_step is 9 and the
    terminal row fixed_leg_values[9, k] is past the matrix. The kernel must raise
    rather than write there. On master this case aborts the interpreter."""

    model = HWTree(0.01, 0.1, HALF_STEP_NUM_STEPS)
    df_times = np.linspace(0.0, 3.0, 7)
    model.build_tree(HALF_STEP_TREE_MAT, df_times, flat_df(df_times))

    # The two rounding rules the kernel uses really do straddle the last node
    assert model.dt == HALF_STEP_DT
    assert len(model.tree_times) == HALF_STEP_LAST_NODE + 1
    steps = HALF_STEP_BEYOND_TIME / model.dt
    assert steps == 8.5
    assert int(round(steps, 0)) == HALF_STEP_LAST_NODE  # the coupon node, n
    assert int(steps + 0.50) == HALF_STEP_LAST_NODE + 1  # maturity_step

    cpn_times = np.array([HALF_STEP_EXPIRY, HALF_STEP_BEYOND_TIME])
    cpn_flows = np.array([0.0, 0.025])

    with pytest.raises(FinError, match="Cashflow beyond tree maturity"):
        model.bermudan_swaption(
            HALF_STEP_EXPIRY,
            HALF_STEP_BEYOND_TIME,
            1.0,
            1.0,
            cpn_times,
            cpn_flows,
            ExerciseTypes.EUROPEAN,
        )


########################################################################################

# 1Y into 2Y payer swaption. Every fixed payment date (5 July 2016, 5 January 2017,
# 5 July 2017, 5 January 2018) is a weekday, so no payment moves off the maturity.
VALUE_DT = Date(5, 1, 2015)
EXERCISE_DT = Date(5, 1, 2016)
MATURITY_DT = Date(5, 1, 2018)
FIXED_CPN = 0.05

# Values on the branch with 100 steps. Master gives the same digits: the guard only
# adds a comparison in front of the existing array access.
PRODUCT_VALUES = {
    ("european", "HW"): 6907.3746834645,
    ("european", "BDT"): 8094.1028997015,
    ("european", "BK"): 7054.4164829199,
    ("bermudan", "HW"): 8282.8164777983,
    ("bermudan", "BDT"): 9333.1765021786,
    ("bermudan", "BK"): 8335.8860022418,
}


@pytest.mark.parametrize("product, tree", list(PRODUCT_VALUES))
def test_product_valuation_is_unchanged(product, tree):
    """Ordinary valuations through the products are not touched by the guard.
    IborSwaption values the HW case with Jamshidian's decomposition, so the
    Bermudan product is included to go through the HW kernel as well."""

    curve = FlatDiscountCurve(VALUE_DT, RATE)
    terms = (FIXED_CPN, FrequencyTypes.SEMI_ANNUAL, DayCountTypes.ACT_365F)

    if product == "european":
        option = IborSwaption(VALUE_DT, EXERCISE_DT, MATURITY_DT, SwapTypes.PAY, *terms)
    else:
        option = IborBermudanSwaption(
            VALUE_DT, EXERCISE_DT, MATURITY_DT, SwapTypes.PAY, ExerciseTypes.BERMUDAN, *terms
        )

    value = option.value(VALUE_DT, curve, make_tree(tree, 100))

    assert option.underlying_swap.fixed_leg.payment_dts[-1] == MATURITY_DT
    # One hundredth of a cent on a notional of one million
    assert value == pytest.approx(PRODUCT_VALUES[(product, tree)], abs=1e-4)
