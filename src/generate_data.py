"""Synthetic card-transaction generator with realistic fraud typologies.

No public dataset was provided, so we simulate one. The simulator is designed so
that the learning problem is *non-trivial* and *honest*:

* ~0.5% fraud prevalence (extreme imbalance, like real card fraud).
* Four fraud typologies (card testing, account takeover, cross-border skimming,
  stealth fraud that mimics genuine behaviour) -> no single rule separates them.
* Behaviour is customer-specific (each customer has their own spend level,
  home country and category preferences) so *relative* features matter.
* Two post-event "trap" columns (chargeback_received, review_outcome) that are
  highly predictive but unavailable at decision time -> the leakage audit must
  catch and exclude them.
* A ``--drift`` mode generates Jul-Aug data with covariate shift (inflation,
  a new merchant category, more cross-border spend) AND concept drift
  (fraudsters move to daytime, domestic, device-spoofed attacks). This feeds
  the drift-monitoring experiment.

Usage:
    python -m src.generate_data                # Jan-Jun 2026 training universe
    python -m src.generate_data --drift        # Jul-Aug 2026 drifted traffic
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from src import config

log = logging.getLogger("generate_data")

CATEGORIES = np.array(
    ["grocery", "restaurants", "fuel", "online_retail", "electronics",
     "travel", "gaming", "jewelry", "utilities", "atm_withdrawal"]
)
CAT_WEIGHTS = np.array([0.22, 0.16, 0.10, 0.17, 0.06, 0.05, 0.04, 0.02, 0.10, 0.08])
CAT_AMOUNT_MULT = dict(grocery=0.6, restaurants=0.7, fuel=0.8, online_retail=1.0,
                       electronics=3.0, travel=4.0, gaming=0.5, jewelry=5.0,
                       utilities=1.2, atm_withdrawal=1.5)
# probability that a txn in this category is "online"
CAT_ONLINE_P = dict(grocery=0.15, restaurants=0.25, fuel=0.0, online_retail=0.95,
                    electronics=0.55, travel=0.85, gaming=0.95, jewelry=0.25,
                    utilities=0.90, atm_withdrawal=0.0)
HIGH_RISK = np.array(["electronics", "gaming", "jewelry", "online_retail", "travel"])

COUNTRIES = np.array(["IN", "US", "GB", "AE", "SG", "DE"])
HOME_WEIGHTS = np.array([0.88, 0.04, 0.02, 0.03, 0.02, 0.01])
FOREIGN_FRAUD_COUNTRIES = np.array(["US", "GB", "AE", "SG", "DE", "NG", "RU", "BR"])

# Hour-of-day profile for genuine spend (peaks midday/evening)
HOUR_PROFILE = np.array([1, 0.6, 0.4, 0.3, 0.3, 0.5, 1.2, 2.5, 4, 5, 5.5, 6,
                         6.5, 6, 5.5, 5.5, 6, 6.5, 7, 7, 6, 4.5, 3, 1.8])
HOUR_PROFILE = HOUR_PROFILE / HOUR_PROFILE.sum()

DEFAULT_PARAMS = dict(
    start=config.DATA_START, end=config.DATA_END, n_customers=5000,
    amount_inflation=1.0, home_country_p=0.97, new_category=None,
    new_category_share=0.0, fraud_rate_target=0.0055,
    ato_night_p=0.55, ato_home_p=0.15, ato_amount_mu=1.3, ato_new_device_p=0.70,
)
DRIFT_PARAMS = dict(
    start=config.DRIFT_START, end=config.DRIFT_END, n_customers=5000,
    amount_inflation=1.35, home_country_p=0.90, new_category="crypto_exchange",
    new_category_share=0.04, fraud_rate_target=0.0065,
    ato_night_p=0.10, ato_home_p=0.85, ato_amount_mu=0.4, ato_new_device_p=0.15,
)


def _make_customers(rng: np.random.Generator, p: dict) -> pd.DataFrame:
    n = p["n_customers"]
    start = pd.Timestamp(p["start"])
    span_days = (pd.Timestamp(p["end"]) - start).days
    opened_in_period = rng.random(n) < 0.10
    open_offset = np.where(opened_in_period,
                           rng.uniform(0, span_days - 10, n),
                           -rng.uniform(60, 2500, n))
    return pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n)],
        "home_country": rng.choice(COUNTRIES, n, p=HOME_WEIGHTS),
        "median_amount": np.exp(rng.normal(np.log(1500), 0.7, n)),
        "rate_per_day": rng.gamma(2.0, 0.125, n),
        "fav_category": rng.choice(CATEGORIES, n, p=CAT_WEIGHTS),
        "open_date": start + pd.to_timedelta(open_offset, unit="D"),
    })


def _channel_and_device(rng, categories: np.ndarray, force_online=None):
    online_p = np.array([CAT_ONLINE_P.get(c, 0.95) for c in categories])
    if force_online is not None:
        online_p = np.full(len(categories), force_online)
    is_online = rng.random(len(categories)) < online_p
    atm = categories == "atm_withdrawal"
    contactless = rng.random(len(categories)) < 0.45
    channel = np.where(atm, "atm", np.where(is_online, "online",
                       np.where(contactless, "contactless", "pos")))
    device = np.where(channel == "online",
                      np.where(rng.random(len(categories)) < 0.62, "mobile_app", "web"),
                      np.where(channel == "atm", "atm_terminal", "pos_terminal"))
    return channel, device


def _genuine(rng, cust: pd.DataFrame, p: dict) -> pd.DataFrame:
    start = pd.Timestamp(p["start"])
    span_days = (pd.Timestamp(p["end"]) - start).days
    counts = rng.poisson(cust["rate_per_day"].to_numpy() * span_days)
    idx = np.repeat(np.arange(len(cust)), counts)
    n = len(idx)
    c = cust.iloc[idx].reset_index(drop=True)

    day = rng.integers(0, span_days, n)
    hour = rng.choice(24, n, p=HOUR_PROFILE)
    ts = start + pd.to_timedelta(day, unit="D") + pd.to_timedelta(hour, unit="h") \
        + pd.to_timedelta(rng.integers(0, 3600, n), unit="s")

    cat_weights = CAT_WEIGHTS.copy()
    cats = rng.choice(CATEGORIES, n, p=cat_weights)
    use_fav = rng.random(n) < 0.35
    cats = np.where(use_fav, c["fav_category"].to_numpy(), cats).astype(object)
    if p["new_category"]:
        new_mask = rng.random(n) < p["new_category_share"]
        cats[new_mask] = p["new_category"]
    cats = cats.astype(str)

    mult = np.array([CAT_AMOUNT_MULT.get(x, 2.0) for x in cats])
    amount = c["median_amount"].to_numpy() * mult * np.exp(rng.normal(0, 0.6, n)) * p["amount_inflation"]

    at_home = rng.random(n) < p["home_country_p"]
    country = np.where(at_home, c["home_country"].to_numpy(), rng.choice(COUNTRIES, n))
    is_home = country == c["home_country"].to_numpy()
    distance = np.where(is_home, np.exp(rng.normal(np.log(6), 1.0, n)),
                        np.exp(rng.normal(np.log(3500), 0.6, n)))
    channel, device = _channel_and_device(rng, cats)
    return pd.DataFrame({
        "customer_id": c["customer_id"], "timestamp": ts, "amount": amount,
        "merchant_category": cats, "channel": channel, "device_type": device,
        "country": country, "home_country": c["home_country"],
        "distance_from_home_km": distance,
        "is_new_device": rng.random(n) < 0.03,
        "is_fraud": 0, "fraud_type": "none",
    }).merge(cust[["customer_id", "open_date", "median_amount"]], on="customer_id")


def _fraud(rng, cust: pd.DataFrame, p: dict, n_target: int) -> pd.DataFrame:
    start = pd.Timestamp(p["start"])
    span_days = (pd.Timestamp(p["end"]) - start).days
    rows = []
    # newer accounts are 3x more likely to be victims / mule accounts
    recent = (cust["open_date"] > start - pd.Timedelta(days=90)).to_numpy()
    w = np.where(recent, 3.0, 1.0)
    w = w / w.sum()
    total = 0
    while total < n_target:
        ci = rng.choice(len(cust), p=w)
        cu = cust.iloc[ci]
        t0 = max(start, cu["open_date"]) + pd.Timedelta(
            seconds=float(rng.uniform(0, max(1, (start + pd.Timedelta(days=span_days) - max(start, cu["open_date"])).total_seconds() - 86400))))
        kind = rng.choice(["card_testing", "account_takeover", "skimming", "stealth"],
                          p=[0.25, 0.45, 0.20, 0.10])
        home = cu["home_country"]
        med = cu["median_amount"]
        if kind == "card_testing":
            k = rng.integers(3, 7)
            gaps = rng.exponential(120, k)
            amounts = list(rng.uniform(10, 200, k - 1)) + [med * np.exp(rng.normal(1.5, 0.5))]
            cats = rng.choice(["online_retail", "gaming", "electronics"], k)
            countries = [home] * k if rng.random() < 0.6 else [rng.choice(FOREIGN_FRAUD_COUNTRIES)] * k
            new_dev = rng.random(k) < 0.6
            online = 1.0
        elif kind == "account_takeover":
            k = rng.integers(1, 5)
            gaps = rng.exponential(600, k)
            amounts = med * np.exp(rng.normal(p["ato_amount_mu"], 0.7, k))
            cats = np.where(rng.random(k) < 0.7, rng.choice(HIGH_RISK, k), rng.choice(CATEGORIES[:4], k))
            countries = [home if rng.random() < p["ato_home_p"] else rng.choice(FOREIGN_FRAUD_COUNTRIES)] * k
            new_dev = rng.random(k) < p["ato_new_device_p"]
            online = 0.9
            if rng.random() < p["ato_night_p"]:
                t0 = t0.normalize() + pd.Timedelta(hours=float(rng.uniform(0, 5)))
            else:
                t0 = t0.normalize() + pd.Timedelta(hours=float(rng.uniform(9, 20)))
        elif kind == "skimming":
            k = rng.integers(1, 4)
            gaps = rng.exponential(3600, k)
            amounts = med * np.exp(rng.normal(1.0, 0.6, k))
            cats = rng.choice(["atm_withdrawal", "jewelry", "electronics", "fuel"], k)
            countries = [rng.choice(FOREIGN_FRAUD_COUNTRIES) if rng.random() < 0.8 else home] * k
            new_dev = np.zeros(k, bool)
            online = 0.0
        else:  # stealth: looks like normal behaviour
            k = 1
            gaps = np.array([0.0])
            amounts = med * np.exp(rng.normal(0.2, 0.5, k))
            cats = rng.choice(CATEGORIES, k, p=CAT_WEIGHTS)
            countries = [home]
            new_dev = rng.random(k) < 0.1
            online = None
        cats = np.asarray(cats).astype(str)
        channel, device = _channel_and_device(rng, cats, force_online=online)
        ts = t0 + pd.to_timedelta(np.cumsum(gaps), unit="s")
        countries = np.asarray(countries)
        distance = np.where(countries == home, np.exp(rng.normal(np.log(9), 1.1, k)),
                            np.exp(rng.normal(np.log(5000), 0.5, k)))
        for j in range(k):
            rows.append(dict(customer_id=cu["customer_id"], timestamp=ts[j],
                             amount=float(amounts[j]) * p["amount_inflation"],
                             merchant_category=cats[j], channel=channel[j],
                             device_type=device[j], country=countries[j],
                             home_country=home, distance_from_home_km=distance[j],
                             is_new_device=bool(new_dev[j]), is_fraud=1, fraud_type=kind,
                             open_date=cu["open_date"], median_amount=med))
        total += k
    return pd.DataFrame(rows)


def generate(params: dict, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cust = _make_customers(rng, params)
    genuine = _genuine(rng, cust, params)
    n_fraud = int(len(genuine) * params["fraud_rate_target"])
    fraud = _fraud(rng, cust, params, n_fraud)
    df = pd.concat([genuine, fraud], ignore_index=True)
    df = df[(df["timestamp"] >= df["open_date"]) & (df["timestamp"] < pd.Timestamp(params["end"]))]
    df["account_age_days"] = (df["timestamp"] - df["open_date"]).dt.total_seconds() / 86400.0
    df["card_present"] = df["channel"].isin(["pos", "contactless", "atm"])
    df["amount"] = df["amount"].round(2)

    # Post-event "trap" columns: known only weeks after the transaction.
    cb = np.where(df["is_fraud"] == 1, rng.random(len(df)) < 0.92, rng.random(len(df)) < 0.002)
    df["chargeback_received"] = cb
    df["review_outcome"] = np.where(df["is_fraud"] == 1,
                                    np.where(rng.random(len(df)) < 0.8, "confirmed_fraud", "not_reviewed"),
                                    np.where(rng.random(len(df)) < 0.01, "cleared", "not_reviewed"))

    # Missing values, as in real feeds: distance unknown for ~2% (GPS off)
    miss = rng.random(len(df)) < 0.02
    df.loc[miss, "distance_from_home_km"] = np.nan

    df = df.sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "transaction_id", [f"T{h:012x}" for h in rng.integers(0, 2**47, len(df))])
    df = df.drop_duplicates("transaction_id")
    return df.drop(columns=["open_date", "median_amount"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drift", action="store_true", help="generate drifted Jul-Aug traffic")
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()
    params = DRIFT_PARAMS if args.drift else DEFAULT_PARAMS
    out = config.DRIFT_RAW_PATH if args.drift else config.RAW_PATH
    df = generate(params, args.seed + (1000 if args.drift else 0))
    config.DATA_DIR.mkdir(exist_ok=True, parents=True)
    df.to_parquet(out, index=False)
    log.info("wrote %s rows=%d fraud_rate=%.4f%% period=%s..%s", out.name, len(df),
             100 * df["is_fraud"].mean(), df["timestamp"].min(), df["timestamp"].max())
    log.info("fraud typology mix: %s", df.loc[df.is_fraud == 1, "fraud_type"].value_counts().to_dict())


if __name__ == "__main__":
    main()
