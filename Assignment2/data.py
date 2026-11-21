from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DB = ROOT / "data/db"  # written by assignment2/scripts/preprocess.py (see run.sh)
DAY = pd.Timedelta(days=1)
TEST_START = pd.Timestamp("2026-11-21 16:00")  # 11/22 00:00 Taiwan
LIST_LAG = TEST_START - pd.Timestamp("2026-11-04 12:00")  # test users were picked 17 days before the test week
LAG = pd.Timedelta(hours=3)  # final run fetches data up to ~11/21 13:00 UTC, ~3h before the test window
EVENTS =["open_pr", "open_issue", "issue_comment", "pr_review", "pr_review_comment", "push"]
# activity -> (table, user column, event time column, row time column)
SRC = {
    "open_pr": ("PullRequests", "author_id", "created_at", "first_seen_at"),
    "open_issue": ("Issues", "author_id", "created_at", "first_seen_at"),
    "issue_comment": ("IssueComments", "author_id", "created_at", "created_at"),
    "pr_review": ("PRReviews", "reviewer_id", "submitted_at", "first_seen_at"),
    "pr_review_comment": ("PRReviewComments", "author_id", "created_at", "created_at"),
    "push": ("Pushes", "user_id", "created_at", "created_at"),
}


def load():
    """Per activity, a frame of (uid=github_user_id, t=event time, seen=row time), sorted by t."""
    users = pd.read_parquet(DB / "Users.parquet", columns=["github_user_id", "is_cohort"])
    gid = users.github_user_id.to_numpy()  # PK user_id == row number
    ev = {}
    for a, (tab, uc, tc, sc) in SRC.items():
        cols = list({uc, tc, sc} | ({"is_pull_request"} if a == "open_issue" else set()))
        df = pd.read_parquet(DB / f"{tab}.parquet", columns=cols)
        if a == "open_issue":
            df = df[~df.is_pull_request]
        df = df.dropna(subset=[uc, tc])
        ev[a] = pd.DataFrame({"uid": gid[df[uc].astype(np.int64)], "t": df[tc], "seen": df[sc]}).sort_values("t")
    return ev, set(gid[users.is_cohort.to_numpy()])


def labels(ev, uids, start, days=7):
    """0/1 frame (index=uid) of which activities each user did in [start, start+days)."""
    end = pd.Timestamp(start) + pd.Timedelta(days=days)
    out = pd.DataFrame(0, index=pd.Index(uids, name="UserID"), columns=EVENTS)
    for a, df in ev.items():
        hit = df.uid[(df.t >= start) & (df.t < end)].unique()
        out.loc[out.index.isin(hit), a] = 1
    return out


def data_end(ev):
    return max(df.seen.max() for df in ev.values())


def gap_days(ev, end):
    """Per activity, the UTC days missing upstream (GH Archive): 0 rows, or < 25% of the local median."""
    days = pd.date_range("2025-12-01", end.floor("D"))
    gaps = {}
    for a, df in ev.items():
        n = df.t.dt.floor("D").value_counts().reindex(days, fill_value=0)
        med = n.rolling(15, center=True, min_periods=1).median()
        gaps[a] = set(n.index[(n == 0) | (n < 0.25 * med)])
    return gaps


def scored(gaps, start, days=7):
    """Activities whose label window [start, start+days) has no gap day, i.e. labels are trustworthy."""
    span = set(pd.date_range(start.floor("D"), (start + days * DAY).floor("D")))
    return [a for a in EVENTS if not span & gaps[a]]


def eligible(ev, cohort, start):
    """Test users of the week starting at start: cohort users with >= 3 activity records in the 90 days before
    start - LIST_LAG. Reproduces test_input.csv exactly (checked in __main__)."""
    cutoff = start - LIST_LAG
    u = pd.concat([df.uid[(df.t >= cutoff - 90 * DAY) & (df.t < cutoff) & (df.seen < cutoff)] for df in ev.values()])
    n = u[u.isin(cohort)].value_counts()
    return np.sort(n.index[n >= 3].to_numpy())


def observed_bins(cutoff, gaps, a, n):
    """Offsets b of the n most recent 24h bins before cutoff (bin b = t in (cutoff-(b+1)d, cutoff-b*d])
    that do not touch a gap day of activity a."""
    starts = cutoff - pd.to_timedelta(np.arange(1, n * 3 + 1), "D")  # ponytail: assumes < 2/3 of recent bins are gaps
    return np.flatnonzero([s.floor("D") not in gaps[a] and (s + DAY).floor("D") not in gaps[a] for s in starts])[:n]


def recent_counts(ev, uids, cutoff, gaps, ndays=56):
    """Per activity, (users x ndays) counts over the ndays most recent 24h bins before cutoff
    that do not touch a gap day; column 0 is the most recent observed bin."""
    idx = pd.Index(uids)
    out = {}
    for a, df in ev.items():
        ok = observed_bins(cutoff, gaps, a, ndays)
        d = df[(df.t < cutoff) & (df.seen < cutoff) & (df.t > cutoff - (ok[-1] + 1) * DAY)]
        r = idx.get_indexer(d.uid)
        b = ((cutoff - d.t) // DAY).to_numpy()
        m = np.zeros((len(idx), ok[-1] + 1), np.int32)
        np.add.at(m, (r[r >= 0], b[r >= 0]), 1)
        out[a] = m[:, ok]
    return out


def score(preds, truths, masks):
    """(macro-F1 + micro-F1) / 2 as in evaluate.py, pooling tp/fp/fn over weeks;
    (week, activity) pairs not in that week's mask are skipped, like the TA's rule for missing data."""
    tp, fp, fn = (pd.Series(0, index=EVENTS) for _ in range(3))
    for p, t, m in zip(preds, truths, masks):
        p, t = p[m], t.loc[p.index, m]
        tp[m] += ((p == 1) & (t == 1)).sum()
        fp[m] += ((p == 1) & (t == 0)).sum()
        fn[m] += ((p == 0) & (t == 1)).sum()
    used = sorted({a for m in masks for a in m}, key=EVENTS.index)
    f1 = (2 * tp / (2 * tp + fp + fn))[used]
    micro = 2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum())
    return {"score": (f1.mean() + micro) / 2, "macro": f1.mean(), "micro": micro, **f1.round(4).to_dict()}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "assignment2/scripts"))
    from evaluate import scores  # the official scorer

    ev, cohort = load()
    gaps = gap_days(ev, data_end(ev))
    start = pd.Timestamp("2026-09-26 16:00")  # 9/27 00:00 Taiwan, the week of the README reference scores
    uids = eligible(ev, cohort, start)
    truth = labels(ev, uids, start)
    copy = labels(ev, uids, start - 7 * DAY)  # "Copy last week"
    s, ref = score([copy], [truth], [EVENTS]), scores(copy.reset_index(), truth.reset_index())
    assert abs(s["score"] - ref["score"]) < 1e-9, (s, ref)
    test = pd.read_csv(ROOT / "assignment2/submission/test_input.csv").UserID
    print(f"ok: score() == evaluate.py; copy-last-week on 09-27: {s['score']:.4f} (README reference 0.4961), "
          f"gap activities that week: {sorted(set(EVENTS) - set(scored(gaps, start)))}")
    el = eligible(ev, cohort, TEST_START)
    assert set(el) == set(test), (len(el), len(test))
    print(f"ok: eligible() reproduces the {len(test)} test users")
