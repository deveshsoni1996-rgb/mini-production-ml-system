import pytest
from pydantic import ValidationError

from serving.schemas import Transaction


def test_valid_payload_parses(sample_request):
    tx = Transaction.model_validate(sample_request)
    assert tx.amount == sample_request["amount"]
    assert tx.timestamp.tzinfo is None  # normalised to IST wall-clock


def test_timezone_normalised_to_ist(sample_request):
    tx = Transaction.model_validate({**sample_request, "timestamp": "2026-06-14T20:44:00Z"})
    assert (tx.timestamp.hour, tx.timestamp.minute) == (2, 14)


@pytest.mark.parametrize("field,value", [
    ("amount", -1), ("amount", 0), ("amount", 1e12), ("amount", "abc"),
    ("channel", "telepathy"), ("country", "india"), ("transaction_id", "bad id!"),
    ("cust_txn_count_1h", -3), ("distance_from_home_km", 99_999),
])
def test_invalid_values_rejected(sample_request, field, value):
    with pytest.raises(ValidationError):
        Transaction.model_validate({**sample_request, field: value})


def test_extra_fields_forbidden(sample_request):
    with pytest.raises(ValidationError):
        Transaction.model_validate({**sample_request, "amout": 5})


def test_optional_fields_may_be_missing(sample_request):
    slim = {k: v for k, v in sample_request.items() if not k.startswith("cust_")}
    assert Transaction.model_validate(slim).cust_avg_amount_30d is None


def test_cross_field_consistency(sample_request):
    with pytest.raises(ValidationError):
        Transaction.model_validate({**sample_request, "cust_txn_count_1h": 10, "cust_txn_count_24h": 2})


def test_unseen_category_is_accepted(sample_request):
    assert Transaction.model_validate({**sample_request, "merchant_category": "Crypto_Exchange"}).merchant_category \
        == "crypto_exchange"
