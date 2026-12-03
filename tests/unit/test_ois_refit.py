"""Regression tests for optional repricing of OIS calibration instruments."""

import pytest

from financepy.market.curves.ois_curve import OISCurve
from financepy.products.rates.ois import OIS
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import SwapTypes


def test_ois_curve_reprices_with_optional_check():

    anchor = Date(3, 1, 2024)
    dc = DayCountTypes.ACT_360
    freq = FrequencyTypes.ANNUAL

    swaps = []

    for tenor, quote in (("1Y", 0.025), ("2Y", 0.028)):

        swap = OIS(
            anchor,
            tenor,
            SwapTypes.PAY,
            quote,
            freq,
            dc,
            notional=10.0,
        )

        swaps.append(swap)

    curve = OISCurve(
        anchor, [], [], swaps, check_refit_flag=True
    )

    for swap in swaps:

        pv = swap.value(anchor, curve)
        notional = swap.fixed_leg.notional

        assert abs(pv) / notional < 1e-8


def test_ois_curve_check_still_rejects_off_market_swap():

    anchor = Date(3, 1, 2024)
    dc = DayCountTypes.ACT_360
    freq = FrequencyTypes.ANNUAL

    swap = OIS(
        anchor, "1Y", SwapTypes.PAY, 0.025, freq, dc
    )

    curve = OISCurve(anchor, [], [], [swap])

    off_market_swap = OIS(
        anchor, "1Y", SwapTypes.PAY, 0.04, freq, dc
    )

    curve.used_swaps[0] = off_market_swap

    with pytest.raises(FinError, match="OIS not repriced: 03-JAN-2025, residual=-1.487200325071e-02"):
        curve.check_refit(1e-5, 1e-5)
