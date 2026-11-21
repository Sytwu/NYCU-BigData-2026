"""Rule baseline: predict activity a when the user did a >= m times in the k most recent
observed (gap-free) days. (k, m) is tuned per activity on older weeks, reported on newer ones."""
import numpy as np
import pandas as pd

import data
from data import DAY, EVENTS, LAG, ROOT, TEST_START

STUDENT_ID = "315551056"
K = [1, 2, 3, 5, 7, 14, 28, 56]
M = [1, 2, 3, 5, 8]
# ponytail: only weeks since 9/9; Jun-Aug have ~3-5% of normal non-push volume upstream
N_VAL, N_TUNE = 3, 4

ev, cohort = data.load()
end = data.data_end(ev)
gaps = data.gap_days(ev, end)


def counts(uids, cutoff):
    """Per activity, (users x len(K)) event counts over the last k observed days."""
    return {a: np.cumsum(c, 1)[:, np.array(K) - 1] for a, c in data.recent_counts(ev, uids, cutoff, gaps).items()}


def predict(cs, uids, params):
    return pd.DataFrame({a: (cs[a][:, K.index(k)] >= m).astype(int) for a, (k, m) in params.items()},
                        index=pd.Index(uids, name="UserID"))[EVENTS]


# weekly samples aligned with the test window, newest first, labels fully observed
weeks = []
start = TEST_START - 7 * DAY
while len(weeks) < N_VAL + N_TUNE:
    if start + 7 * DAY <= end:
        uids = data.eligible(ev, cohort, start)
        weeks.append((start, uids, counts(uids, start - LAG), data.labels(ev, uids, start), data.scored(gaps, start)))
    start -= 7 * DAY
val, tune = weeks[:N_VAL], weeks[N_VAL:]

params = {}
for a in EVENTS:
    best = (-1, None)
    for k in K:
        for m in M:
            tp = fp = fn = 0
            for _, _, cs, y, mask in tune:
                if a in mask:
                    p, t = cs[a][:, K.index(k)] >= m, y[a].to_numpy() == 1
                    tp, fp, fn = tp + (p & t).sum(), fp + (p & ~t).sum(), fn + (~p & t).sum()
            best = max(best, (2 * tp / (2 * tp + fp + fn), (k, m)))
    params[a] = best[1]
print("tune weeks:", [str(w[0].date()) for w in tune])
print("params (k days, >= m):", params)

last_week = {a: (7, 1) for a in EVENTS}
for name, p in [("last-7-days >= 1", last_week), ("tuned", params)]:
    s = data.score([predict(cs, u, p) for _, u, cs, _, _ in val], [w[3] for w in val], [w[4] for w in val])
    print(f"val {[str(w[0].date()) for w in val]} {name}: {s}")
print("skipped (week, activity) in val:", [(str(w[0].date()), sorted(set(EVENTS) - set(w[4]))) for w in val])

# final prediction from the latest data
test = pd.read_csv(ROOT / "assignment2/submission/test_input.csv").UserID.to_numpy()
out = predict(counts(test, end), test, params)
assert list(out.columns) == EVENTS and len(out) == len(set(test)) and out.isin([0, 1]).all().all()
path = ROOT / "outputs/baseline.csv"  # not output_{STUDENT_ID}.csv: the submission comes from model.py
path.parent.mkdir(exist_ok=True)
out.to_csv(path)
print(f"wrote {path} (data up to {end}), positive rate:", out.mean().round(3).to_dict())
