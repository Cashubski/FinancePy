# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import pytest

from financepy.utils.amount import Amount
from financepy.utils.error import FinError

########################################################################################


def test_amount():

    amt = Amount(101000.232, "CAD")
    assert repr(amt) == "CAD 101,000.23"


def test_amount_subtraction():

    diff = Amount(100.0, "CAD") - Amount(40.0, "CAD")
    assert isinstance(diff, Amount)
    assert diff.amount == 60.0
    assert diff.ccy_name == "CAD"


def test_amount_subtraction_different_currencies():

    with pytest.raises(FinError):
        Amount(100.0, "CAD") - Amount(40.0, "USD")


def test_amount_equality():

    assert Amount(100.0, "CAD") == Amount(100.0, "CAD")
    assert Amount(100.0, "CAD") != Amount(101.0, "CAD")
    assert Amount(100.0, "CAD") != Amount(100.0, "USD")
    assert Amount(100.0, "CAD") != 100.0
