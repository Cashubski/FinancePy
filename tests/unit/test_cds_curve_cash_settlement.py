"""Regression coverage for the cash settlement date used in CDS calibration."""

from math import exp

import numpy as np
import pytest

from financepy.market.curves.cds_curve import CDSCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.credit.cds import CDS
from financepy.utils.calendar import CalendarTypes
from financepy.utils.date import Date
from financepy.utils.error import FinError
from financepy.utils.global_types import CDSModelTypes


ANCHOR_DT = Date(15, 1, 2026)
STEP_IN_DT = Date(16, 1, 2026)
DEFAULT_SETTLE_DT = Date(18, 1, 2026)
EXPLICIT_SETTLE_DT = Date(29, 1, 2026)
NOTIONAL = 10_000_000.0
RECOVERY_RATE = 0.40
DISCOUNT_RATE = 0.05
PV_TOL = 0.01
SPREAD_TOL = 1e-9

SINGLE_QUOTE = ((Date(20, 12, 2030), 0.025),)
BASKET_QUOTES = (
    (Date(20, 12, 2026), 0.010),
    (Date(20, 12, 2028), 0.018),
    (Date(20, 12, 2030), 0.025),
)


@pytest.fixture(name="cds_model", params=list(CDSModelTypes), ids=lambda model: model.name)
def _cds_model(request):
    return request.param


def _contract(maturity_dt, running_cpn):
    return CDS(
        STEP_IN_DT, maturity_dt, running_cpn, NOTIONAL,
        calendar_type=CalendarTypes.NONE,
    )


def _curve(cds_model, quotes=SINGLE_QUOTE, *, rate=DISCOUNT_RATE,
           recovery=RECOVERY_RATE, **settlement):
    contracts = [_contract(maturity_dt, coupon) for maturity_dt, coupon in quotes]
    return CDSCurve(
        ANCHOR_DT, contracts, FlatDiscountCurve(ANCHOR_DT, rate), recovery,
        cds_model=cds_model, **settlement,
    )


def _assert_calibration_quotes_at_settlement(curve, settlement_dt, recovery):
    for contract in curve.cds_contracts:
        _, clean_pv = contract.value(
            ANCHOR_DT, curve, recovery, settle_dt=settlement_dt,
        )
        assert clean_pv == pytest.approx(0.0, abs=PV_TOL), contract.maturity_dt
        par_spread = contract.par_spread(
            ANCHOR_DT, curve, recovery_rate=recovery, settle_dt=settlement_dt,
        )
        assert par_spread == pytest.approx(
            contract.running_cpn, rel=0.0, abs=SPREAD_TOL,
        ), contract.maturity_dt


@pytest.mark.parametrize("calibration_settle_dt", [EXPLICIT_SETTLE_DT, ANCHOR_DT],
                         ids=["day-14", "same-day"])
def test_cds_curve_honors_explicit_cash_settlement(cds_model, calibration_settle_dt):
    curve = _curve(cds_model, settle_dt=calibration_settle_dt)
    _assert_calibration_quotes_at_settlement(curve, calibration_settle_dt, RECOVERY_RATE)


def test_cds_curve_default_cash_settlement_is_preserved(cds_model):
    omitted = _curve(cds_model)
    explicit_none = _curve(cds_model, settle_dt=None)
    explicit_default = _curve(cds_model, settle_dt=DEFAULT_SETTLE_DT)
    valuation_dates = [ANCHOR_DT, Date(20, 12, 2028), SINGLE_QUOTE[0][0]]
    quote = omitted.cds_contracts[0]
    assert quote.get_settle_dt(ANCHOR_DT) == DEFAULT_SETTLE_DT
    reference_value = quote.value(ANCHOR_DT, omitted, RECOVERY_RATE)

    for curve in (explicit_none, explicit_default):
        np.testing.assert_allclose(
            curve.survival_prob(valuation_dates), omitted.survival_prob(valuation_dates),
            rtol=0.0, atol=1e-12,
        )
        assert quote.value(
            ANCHOR_DT, curve, RECOVERY_RATE, settle_dt=DEFAULT_SETTLE_DT,
        ) == pytest.approx(reference_value, rel=0.0, abs=1e-7)
        _assert_calibration_quotes_at_settlement(curve, DEFAULT_SETTLE_DT, RECOVERY_RATE)


def test_cds_curve_uses_cash_settlement_for_each_calibration_quote(cds_model):
    curve = _curve(cds_model, BASKET_QUOTES, settle_dt=EXPLICIT_SETTLE_DT)
    _assert_calibration_quotes_at_settlement(curve, EXPLICIT_SETTLE_DT, RECOVERY_RATE)


def test_cds_curve_rejects_cash_settlement_before_anchor(cds_model):
    with pytest.raises(FinError, match="Settlement date cannot precede valuation date"):
        _curve(cds_model, settle_dt=Date(14, 1, 2026))


def test_cds_cash_settlement_changes_only_fixed_curve_clean_rebate(cds_model):
    calibration_settle_dt = EXPLICIT_SETTLE_DT
    curve = _curve(cds_model, settle_dt=calibration_settle_dt)
    contract = curve.cds_contracts[0]
    dirty_default, clean_default = contract.value(
        ANCHOR_DT, curve, RECOVERY_RATE, settle_dt=DEFAULT_SETTLE_DT,
    )
    dirty_explicit, clean_explicit = contract.value(
        ANCHOR_DT, curve, RECOVERY_RATE, settle_dt=EXPLICIT_SETTLE_DT,
    )
    accrued_fraction = (STEP_IN_DT - Date(20, 12, 2025)) / 360.0
    default_df = exp(-DISCOUNT_RATE * (DEFAULT_SETTLE_DT - ANCHOR_DT) / 365.0)
    explicit_df = exp(-DISCOUNT_RATE * (EXPLICIT_SETTLE_DT - ANCHOR_DT) / 365.0)
    expected_change = NOTIONAL * contract.running_cpn * accrued_fraction * (
        explicit_df - default_df
    )

    assert dirty_explicit == pytest.approx(dirty_default, rel=0.0, abs=1e-9)
    assert clean_explicit - clean_default == pytest.approx(
        expected_change, rel=0.0, abs=1e-8,
    )


def test_cds_curve_settlement_is_immaterial_at_zero_discount_rate(cds_model):
    default_curve = _curve(cds_model, rate=0.0)
    explicit_curve = _curve(cds_model, rate=0.0, settle_dt=EXPLICIT_SETTLE_DT)
    quote = default_curve.cds_contracts[0]
    assert explicit_curve.survival_prob(quote.maturity_dt) == pytest.approx(
        default_curve.survival_prob(quote.maturity_dt), rel=0.0, abs=1e-12,
    )
    assert quote.value(
        ANCHOR_DT, explicit_curve, RECOVERY_RATE, settle_dt=EXPLICIT_SETTLE_DT,
    ) == pytest.approx(
        quote.value(ANCHOR_DT, default_curve, RECOVERY_RATE, settle_dt=DEFAULT_SETTLE_DT),
        rel=0.0, abs=1e-7,
    )


def test_cds_sensitivities_rebuild_with_configured_cash_settlement(cds_model):
    curve = _curve(cds_model, BASKET_QUOTES, settle_dt=EXPLICIT_SETTLE_DT)
    trade = _contract(Date(20, 12, 2029), 0.020)
    quote_maturities = [maturity_dt for maturity_dt, _ in BASKET_QUOTES]
    survival_before = curve.survival_prob(quote_maturities)
    discount_before = curve.df(quote_maturities)
    dirty_before, clean_before = trade.value(
        ANCHOR_DT, curve, RECOVERY_RATE, settle_dt=EXPLICIT_SETTLE_DT,
    )

    bumped_recovery = RECOVERY_RATE + 0.01
    bumped_spreads = tuple(
        (maturity_dt, coupon + 0.0001) for maturity_dt, coupon in BASKET_QUOTES
    )
    alternatives = (
        (trade.spread_dv01, bumped_spreads, DISCOUNT_RATE, RECOVERY_RATE),
        (trade.ir_dv01, BASKET_QUOTES, DISCOUNT_RATE + 0.0001, RECOVERY_RATE),
        (trade.recovery_dv01, BASKET_QUOTES, DISCOUNT_RATE, bumped_recovery),
    )
    for sensitivity, quotes, rate, recovery in alternatives:
        rebuilt = _curve(
            cds_model, quotes, rate=rate, recovery=recovery, settle_dt=EXPLICIT_SETTLE_DT,
        )
        _assert_calibration_quotes_at_settlement(rebuilt, EXPLICIT_SETTLE_DT, recovery)
        dirty_bumped, _ = trade.value(
            ANCHOR_DT, rebuilt, recovery, settle_dt=EXPLICIT_SETTLE_DT,
        )
        assert sensitivity(
            ANCHOR_DT, curve, RECOVERY_RATE, settle_dt=EXPLICIT_SETTLE_DT,
        ) == pytest.approx(dirty_bumped - dirty_before, rel=0.0, abs=1e-6)

    np.testing.assert_array_equal(curve.survival_prob(quote_maturities), survival_before)
    np.testing.assert_array_equal(curve.df(quote_maturities), discount_before)
    assert tuple(quote.running_cpn for quote in curve.cds_contracts) == tuple(
        coupon for _, coupon in BASKET_QUOTES
    )
    assert curve.recovery_rate == RECOVERY_RATE
    assert curve.settle_dt == EXPLICIT_SETTLE_DT
    assert trade.value(
        ANCHOR_DT, curve, RECOVERY_RATE, settle_dt=EXPLICIT_SETTLE_DT,
    ) == (dirty_before, clean_before)
