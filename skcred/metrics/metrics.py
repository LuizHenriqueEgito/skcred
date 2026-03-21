import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score


def gini_score(y_true, y_pred):
    roc_auc = roc_auc_score(y_true, y_pred)
    return (2 * roc_auc) - 1


def ks_score(y_true, y_score):
    y_true = np.array(y_true)
    y_score = np.array(y_score)

    order = np.argsort(-y_score)
    y_true_sorted = y_true[order]

    good = (y_true_sorted == 0).astype(int)
    bad = (y_true_sorted == 1).astype(int)

    cum_good = np.cumsum(good) / good.sum()
    cum_bad = np.cumsum(bad) / bad.sum()

    ks = np.max(np.abs(cum_bad - cum_good))
    return ks


def lift_score(y_true, y_score, top_perc=0.1):
    y_true = np.array(y_true)
    y_score = np.array(y_score)

    order = np.argsort(-y_score)
    y_true_sorted = y_true[order]

    cutoff = int(len(y_true) * top_perc)
    top = y_true_sorted[:cutoff]

    overall_bad_rate = np.mean(y_true)
    top_bad_rate = np.mean(top)

    return top_bad_rate / overall_bad_rate


def bad_rate_score(y_true, y_pred, bins=10):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # criar bins por quantil
    quantiles = np.linspace(0, 1, bins + 1)
    breakpoints = np.quantile(y_pred, quantiles)
    breakpoints = np.unique(breakpoints)

    bin_ids = np.digitize(y_pred, breakpoints, right=True)
    overall_bad_rate = np.mean(y_true)

    results = []
    for b in range(1, len(breakpoints)):
        mask = bin_ids == b
        if np.sum(mask) == 0:
            continue

        count = np.sum(mask)
        bads = np.sum(y_true[mask])
        bad_rate = bads / count

        avg_score = np.mean(y_pred[mask])
        min_score = np.min(y_pred[mask])
        max_score = np.max(y_pred[mask])

        lift = bad_rate / overall_bad_rate

        results.append({
            "bin": b,
            "count": count,
            "bads": bads,
            "bad_rate": bad_rate,
            "avg_score": avg_score,
            "min_score": min_score,
            "max_score": max_score,
            "lift": lift
        })

    df = pl.DataFrame(results).sort("bin")

    # checar monotonicidade
    bad_rates = df["bad_rate"].to_numpy()
    is_monotonic = np.all(np.diff(bad_rates) >= 0)

    print(df)
    print(f"\nMonotonic increasing bad rate: {is_monotonic}")

    return df


def psi_score(expected, actual, bins=10):
    expected = np.array(expected)
    actual = np.array(actual)

    quantiles = np.linspace(0, 1, bins + 1)
    breakpoints = np.quantile(expected, quantiles)

    # garantir bins únicos
    breakpoints = np.unique(breakpoints)

    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    expected_perc = expected_counts / len(expected)
    actual_perc = actual_counts / len(actual)

    epsilon = 1e-6
    expected_perc = np.where(expected_perc == 0, epsilon, expected_perc)
    actual_perc = np.where(actual_perc == 0, epsilon, actual_perc)

    psi = np.sum((expected_perc - actual_perc) * np.log(expected_perc / actual_perc))
    return psi


# retorne a bad por bin e o gini geral o psi do predict e quebre por percentis para ver tudo isso
def credit_classification_report(): pass


def psi_report(): pass


def calibration_score(): pass


if __name__ == '__main__':
    np.random.seed(42)

    n = 1000
    y_pred = np.random.uniform(0, 1, n)
    y_true = (y_pred + np.random.normal(0, 0.2, n) > 0.6).astype(int)

    y_pred_prod = y_pred + np.random.normal(0.05, 0.05, n)

    print("Gini:", gini_score(y_true, y_pred))
    print("KS:", ks_score(y_true, y_pred))
    print("Lift (top 10%):", lift_score(y_true, y_pred))
    print("\nBad Rate Table:")
    bad_rate_score(y_true, y_pred, bins=20)
    print("\nPSI (train vs prod):", psi_score(y_pred, y_pred_prod))