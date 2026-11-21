"""The 8 tables as one PyG heterogeneous graph: a node per row, an edge per non-null FK (plus its reverse).
Every node keeps its row time; a snapshot at cutoff c keeps only edges whose two rows were seen before c,
so message passing never sees the future. Known-later columns (merged_*, closed_at, state_reason,
dismissed_at) are not used at all."""
import numpy as np
import pandas as pd
import torch
import torch_geometric.transforms as T
from torch_geometric.data import HeteroData

from data import DB

EPOCH = pd.Timestamp("2025-01-01")
# table -> (PK, row time column, {FK column: referenced table})
SCHEMA = {
    "Users": ("user_id", "first_seen_at", {}),
    "Repositories": ("repo_id", "first_seen_at", {}),
    "PullRequests": ("pr_id", "first_seen_at", {"repo_id": "Repositories", "author_id": "Users", "merged_by_id": "Users"}),
    "Issues": ("issue_id", "first_seen_at", {"repo_id": "Repositories", "author_id": "Users",
                                             "assignee_id": "Users", "pull_request_id": "PullRequests"}),
    "IssueComments": ("comment_id", "created_at", {"issue_id": "Issues", "repo_id": "Repositories", "author_id": "Users"}),
    "PRReviews": ("review_id", "first_seen_at", {"pr_id": "PullRequests", "repo_id": "Repositories", "reviewer_id": "Users"}),
    "PRReviewComments": ("comment_id", "created_at", {"pr_id": "PullRequests", "repo_id": "Repositories", "author_id": "Users",
                                                      "pull_request_review_id": "PRReviews",
                                                      "in_reply_to_id": "PRReviewComments"}),
    "Pushes": ("push_id", "created_at", {"user_id": "Users", "repo_id": "Repositories"}),
}
KNOWN_LATER = {("PullRequests", "merged_by_id")}


def _features(t, d):
    """Static per-row features from non-text columns (a constant 1 so every table has one)."""
    f = {"one": np.ones(len(d))}
    if t == "Users":
        f |= {"bot": d.is_bot, "cohort": d.is_cohort}
    elif t == "Repositories":
        f |= {"org": d.org_id.notna()}
    elif t == "PullRequests":
        f |= {"draft": d.draft.fillna(False), "cross": d.is_cross_repo.fillna(False)}
    elif t == "Issues":
        f |= {"is_pr": d.is_pull_request, "labels": np.log1p(d.num_labels.fillna(0)), "locked": d.locked.fillna(False),
              "assigned": d.assignee_id.notna(), "app": d.created_via_app.notna()}
    elif t == "IssueComments":
        f |= {"is_pr": d.is_pull_request, "app": d.via_app.notna()}
    elif t == "PRReviews":
        f |= {s: d.state == s for s in ["approved", "commented", "changes_requested", "dismissed"]}
    elif t == "PRReviewComments":
        f |= {"reply": d.in_reply_to_id.notna(), "outdated": d.position.isna()}
    elif t == "Pushes":
        f |= {"new_ref": d.is_new_ref.fillna(False)}
    return torch.tensor(np.stack([np.asarray(v, np.float32) for v in f.values()], 1))


def build():
    data = HeteroData()
    for t, (pk, tc, fks) in SCHEMA.items():
        d = pd.read_parquet(DB / f"{t}.parquet")
        assert (d[pk].to_numpy() == np.arange(len(d))).all() and d[tc].notna().all(), t
        data[t].x = _features(t, d)
        data[t].time = torch.tensor(((d[tc] - EPOCH) / pd.Timedelta(days=1)).to_numpy(np.float32))
        for c, ref in fks.items():
            if (t, c) in KNOWN_LATER:
                continue
            ok = d[c].notna().to_numpy()
            data[t, c, ref].edge_index = torch.tensor(np.stack([np.flatnonzero(ok), d[c][ok].to_numpy(np.int64)]))
    return T.ToUndirected()(data)


def routes(data):
    """RelGNN-style atomic routes: each bridge row linking a user to another parent row gives a triple
    (user, bridge, parent), e.g. (User, Push, Repo), in both directions. Key (src, mid, dst, name) -> [3, n]."""
    out = {}
    for t, (_, _, fks) in SCHEMA.items():
        par = {}  # fk -> parent row per bridge row (-1 when null)
        for c, ref in fks.items():
            if (t, c, ref) in data.edge_types and ref != t:
                ei = data[t, c, ref].edge_index
                p = torch.full((data[t].num_nodes,), -1, device=ei.device)
                par[c] = (ref, p.index_put_((ei[0],), ei[1]))
        for cu, (ru, pu) in par.items():
            for co, (ro, po) in par.items():
                if ru == "Users" and ro != "Users":
                    ok = (pu >= 0) & (po >= 0)
                    tri = torch.stack([pu[ok], torch.nonzero(ok).squeeze(1), po[ok]])
                    out[ru, t, ro, f"{t}.{cu}.{co}"] = tri
                    out[ro, t, ru, f"{t}.{co}.{cu}"] = tri[[2, 1, 0]]
    return out


def snapshot_routes(data, rts, cutoff):
    return {k: r[:, (data[k[0]].time[r[0]] < cutoff) & (data[k[1]].time[r[1]] < cutoff) & (data[k[2]].time[r[2]] < cutoff)]
            for k, r in rts.items()}


def snapshot_edges(data, cutoff, window=0):
    """edge_index_dict restricted to edges between rows seen before cutoff (days since EPOCH);
    window > 0 also drops event rows (all but Users / Repositories) older than window days."""
    out = {}
    for (s, r, d), ei in data.edge_index_dict.items():
        keep = (data[s].time[ei[0]] < cutoff) & (data[d].time[ei[1]] < cutoff)
        for t, i in ((s, ei[0]), (d, ei[1])):
            if window and t not in ("Users", "Repositories"):
                keep &= data[t].time[i] >= cutoff - window
        out[s, r, d] = ei[:, keep]
    return out


def time_features(data, cutoff):
    """x_dict with each row's age at cutoff appended at several time scales."""
    out = {}
    for t in data.node_types:
        age = (cutoff - data[t].time).clamp(min=0).unsqueeze(1)
        out[t] = torch.cat([data[t].x, torch.log1p(age), torch.exp(-age), torch.exp(-age / 7), torch.exp(-age / 30)], 1)
    return out


if __name__ == "__main__":
    g = build()
    print(g)
    c = float((pd.Timestamp("2026-09-01") - EPOCH) / pd.Timedelta(days=1))
    for (s, _, d), ei in snapshot_edges(g, c).items():
        assert (g[s].time[ei[0]] < c).all() and (g[d].time[ei[1]] < c).all()
    print("ok: snapshot edges respect the cutoff;", sum(e.shape[1] for e in snapshot_edges(g, c).values()), "edges before 9/1")
    for (s, _, d), ei in snapshot_edges(g, c, 90).items():
        assert all((g[t].time[i] >= c - 90).all() for t, i in ((s, ei[0]), (d, ei[1])) if t not in ("Users", "Repositories"))
    print("ok: window=90 keeps", sum(e.shape[1] for e in snapshot_edges(g, c, 90).values()), "edges")
    rts = routes(g)
    s, m, d = rts["Users", "Pushes", "Repositories", "Pushes.user_id.repo_id"]
    assert (g["Pushes", "user_id", "Users"].edge_index[1][m] == s).all()  # FK edges are stored in row order
    for k, r in snapshot_routes(g, rts, c).items():
        assert all((g[k[i]].time[r[i]] < c).all() for i in range(3))
    print(f"ok: {len(rts)} routes,", sum(r.shape[1] for r in rts.values()), "triples")
