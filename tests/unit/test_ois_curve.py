# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

from financepy.utils.global_types import SwapTypes
from financepy.products.rates.ibor_deposit import IborDeposit
from financepy.products.rates.ois import OIS
from financepy.products.rates.ois_future import OISFuture
from financepy.market.curves.ois_curve import OISCurve
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.day_count import DayCountTypes
from financepy.utils.date import Date

########################################################################################


def test_bloomberg_pricing_example():
    """This is an example of a replication of a BBG example from
    https://github.com/vilen22/curve-building/blob/master/Bloomberg%20Curve%20Building%20Replication.xlsx
    """

    value_dt = Date(6, 6, 2018)

    # We do the O/N rate which settles on trade date
    spot_days = 0
    settle_dt = value_dt.add_weekdays(spot_days)
    accrual = DayCountTypes.THIRTY_E_360

    depo = IborDeposit(settle_dt, "1D", 1.712 / 100.0, accrual)
    depos = [depo]

    futures_prices = [
        97.6676,
        97.5200,
        97.3550,
        97.2450,
        97.1450,
        97.0750,
    ]

    futs = []
    vol = 0.01
    start_dt = value_dt.next_imm_date()

    for price in futures_prices:

        end_dt = start_dt.next_imm_date()

        fut = OISFuture(
            start_dt,
            end_dt,
            futures_price=price,
        )

        fut.convexity = fut.ho_lee_convexity(value_dt, vol)

        futs.append(fut)

        start_dt = end_dt

    accrual = DayCountTypes.THIRTY_E_360
    freq = FrequencyTypes.SEMI_ANNUAL
    spot_days = 2
    settle_dt = value_dt.add_weekdays(spot_days)
    pay_rec = SwapTypes.PAY
    lag = 1  # Not used

    swaps = []
    swap = OIS(settle_dt, "2Y", pay_rec, (2.77417 + 2.77844) / 200, freq, accrual)
    swaps.append(swap)
    swap = OIS(settle_dt, "3Y", pay_rec, (2.86098 + 2.86582) / 200, freq, accrual)
    swaps.append(swap)
    swap = OIS(settle_dt, "4Y", pay_rec, (2.90240 + 2.90620) / 200, freq, accrual)
    swaps.append(swap)
    swap = OIS(settle_dt, "5Y", pay_rec, (2.92944 + 2.92906) / 200, freq, accrual)
    swaps.append(swap)
    swap = OIS(settle_dt, "6Y", pay_rec, (2.94001 + 2.94499) / 200, freq, accrual)
    swaps.append(swap)
    swap = OIS(settle_dt, "7Y", pay_rec, (2.95352 + 2.95998) / 200, freq, accrual)
    swaps.append(swap)
    swap = OIS(settle_dt, "8Y", pay_rec, (2.96830 + 2.97400) / 200, freq, accrual)
    swaps.append(swap)
    swap = OIS(settle_dt, "9Y", pay_rec, (2.98403 + 2.98817) / 200, freq, accrual)
    swaps.append(swap)
    swap = OIS(settle_dt, "10Y", pay_rec, (2.99716 + 3.00394) / 200, freq, accrual)
    swaps.append(swap)
    swap = OIS(settle_dt, "11Y", pay_rec, (3.01344 + 3.01596) / 200, freq, accrual)
    swaps.append(swap)
    swap = OIS(settle_dt, "12Y", pay_rec, (3.02276 + 3.02684) / 200, freq, accrual)
    swaps.append(swap)
    swap = OIS(settle_dt, "15Y", pay_rec, (3.04092 + 3.04508) / 200, freq, accrual)
    swaps.append(swap)
    swap = OIS(settle_dt, "20Y", pay_rec, (3.04417 + 3.05183) / 200, freq, accrual)
    swaps.append(swap)
    swap = OIS(settle_dt, "25Y", pay_rec, (3.03219 + 3.03621) / 200, freq, accrual)
    swaps.append(swap)
    swap = OIS(settle_dt, "30Y", pay_rec, (3.01030 + 3.01370) / 200, freq, accrual)
    swaps.append(swap)
    swap = OIS(settle_dt, "40Y", pay_rec, (2.96946 + 2.97354) / 200, freq, accrual)
    swaps.append(swap)
    swap = OIS(settle_dt, "50Y", pay_rec, (2.91552 + 2.93748) / 200, freq, accrual)
    swaps.append(swap)

    ois_curve = OISCurve(value_dt, depos, futs, swaps)

    # The valuation of 53714.55 is very close to the spreadsheet value 53713.96
    assert round(swaps[0].value(value_dt, ois_curve, None), 4) == 0.0
    assert round(-swaps[0].fixed_leg.value(value_dt, ois_curve), 4) == 53708.953
    assert round(swaps[0].float_leg.value(value_dt, ois_curve, None), 4) == 53708.953

    assert round(swaps[0].value(settle_dt, ois_curve, None), 4) == 0.0
    assert round(-swaps[0].fixed_leg.value(settle_dt, ois_curve), 4) == 53714.9765
    assert round(swaps[0].float_leg.value(settle_dt, ois_curve, None), 4) == 53714.9765


test_bloomberg_pricing_example()
