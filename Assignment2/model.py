"""Temporal heterogeneous GNN over the relational graph (graph.py), one snapshot per weekly cutoff.

  python model.py       train on every labelled week (then fine-tune on the post-summer ones), predict the test week
                        -> outputs/output_315551056.csv
  python model.py exp [variant ...]   hold out the 3 newest weeks, compare the GNN with the baseline and ablations
                                      ("gnn, hidden=32" etc. runs an hp config there; hp also takes variant names)
  python model.py hp [config ...]   pick hyperparameters on the 3 weeks before those (the 3 newest stay untouched)
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import HeteroConv, SAGEConv
from torch_geometric.utils import scatter

import data
import graph
from data import DAY, EVENTS, LAG, ROOT, TEST_START

STUDENT_ID = "315551056"
K = [1, 2, 3, 5, 7, 14, 28, 56]  # recency windows (observed days) for the user count features
FIRST = pd.Timestamp("2026-01-27")  # data starts 2025-12-01; earlier cutoffs lack 56 days of history
# ponytail: hard-coded; non-push volume collapsed upstream here (see analysis.html)
SUMMER = (pd.Timestamp("2026-06-09"), pd.Timestamp("2026-09-03"))
N_EVAL, N_TUNE, N_SEEDS = 3, 8, 3
HP = {"hidden": 64, "layers": 3, "lr": 1e-3, "epochs": 15,
      "pos_weight": 0,  # BCE positive weight (negatives / positives) ** pos_weight per activity; 0 = unweighted
      "window": 0}  # > 0: the graph keeps only event rows from the last window days before the cutoff; 0 = all history
HP_GRID = [{}, {"hidden": 32}, {"hidden": 128}, {"layers": 2}, {"layers": 4},  # one change at a time from HP
           {"lr": 3e-4}, {"lr": 3e-3}, {"epochs": 8}, {"epochs": 30}, {"pos_weight": 0.5}, {"window": 180}, {"window": 90}, {"window": 30}]
TUNE_ALT = [2, 4]  # other threshold windows (newest scored weeks) also scored for the final variant in exp/hp
VARIANTS = {  # name -> (use graph, temporal encoding, RelGNN-style routes, staleness features, training weeks,
    #                  per-week logit offsets, fine-tune on the weeks from this date on, or None)
    "gnn": (True, True, False, False, "all", False, None),
    "gnn + staleness": (True, True, False, True, "all", False, None),
    "gnn + routes": (True, True, True, False, "all", False, None),
    "no-graph (Q2)": (False, True, False, False, "all", False, None),
    "no-temporal (Q3)": (True, False, False, False, "all", False, None),
    "no row ages (Q3)": (True, "counts", False, False, "all", False, None),  # temporal parts one at a time:
    "no recent counts (Q3)": (True, "ages", False, False, "all", False, None),  # True = both, False = neither
    "gnn, no summer weeks": (True, True, False, False, "no-summer", False, None),
    "gnn, recent weeks": (True, True, False, False, "recent", False, None),
    "gnn + week offsets": (True, True, False, False, "all", True, None),
    "gnn + recent fine-tune": (True, True, False, False, "all", False, SUMMER[1]),
    "gnn + week offsets + fine-tune": (True, True, False, False, "all", True, SUMMER[1]),
    "gnn + fine-tune from 9/18": (True, True, False, False, "all", False, pd.Timestamp("2026-09-18")),
}
FINAL = "gnn"  # fine-tune / offsets / routes tied or lost on both sets of validation weeks (outputs/exp.csv, hp.csv)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ev, cohort = data.load()
end = data.data_end(ev)
gaps = data.gap_days(ev, end)
g = graph.build().to(dev)
rts = {k: r.to(dev) for k, r in graph.routes(g).items()}
user_row = pd.Index(pd.read_parquet(data.DB / "Users.parquet", columns=["github_user_id"]).github_user_id)


def days(ts):
    return float((ts - graph.EPOCH) / DAY)


def sample(start, cutoff, uids):
    cs = data.recent_counts(ev, uids, cutoff, gaps)
    multi = np.concatenate([np.log1p(np.cumsum(cs[a], 1)[:, np.array(K) - 1]) for a in EVENTS], 1).astype(np.float32)
    # per activity, gap days skipped by the last 7 observed bins: tells fresh counts from counts pushed back by gaps
    stale = np.log1p([data.observed_bins(cutoff, gaps, a, 7)[-1] - 6 for a in EVENTS]).astype(np.float32)
    s = {"start": start, "cutoff": days(cutoff), "uids": uids, "multi": multi, "stale": np.tile(stale, (len(uids), 1)),
         "rows": torch.tensor(user_row.get_indexer(uids), device=dev)}
    if start + 7 * DAY <= end:
        s["y"] = data.labels(ev, uids, start)
        s["scored"] = data.scored(gaps, start)
    return s


class Net(nn.Module):
    def __init__(self, use_graph, temporal, use_routes, stale, hidden, layers, window=0):
        super().__init__()
        self.use_graph, self.temporal, self.use_routes, self.stale, self.window = use_graph, temporal, use_routes, stale, window
        self.ages, self.counts = temporal in (True, "ages"), temporal in (True, "counts")
        n_extra = len(EVENTS) * ((len(K) if self.counts else 1) + stale)
        if use_graph:
            self.enc = nn.ModuleDict({t: nn.Linear(g[t].x.shape[1] + 4 * self.ages, hidden) for t in g.node_types})
            self.convs = nn.ModuleList(HeteroConv({et: SAGEConv(hidden, hidden) for et in g.edge_types}, aggr="sum")
                                       for _ in range(layers))
        if use_routes:  # per layer and route: message relu(W_src h_src + W_mid h_bridge), mean over each dst row
            self.route = nn.ModuleList(nn.ModuleDict({k[3].replace(".", "_"): nn.ModuleList([nn.Linear(hidden, hidden), nn.Linear(hidden, hidden, bias=False)])
                                                      for k in rts}) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(hidden * use_graph + n_extra, hidden), nn.ReLU(), nn.Linear(hidden, len(EVENTS)))

    def forward(self, s):
        # without temporal encoding: only the 56-day totals, no row ages (snapshots still cut at the cutoff)
        z = [torch.tensor(s["multi"] if self.counts else s["multi"][:, len(K) - 1::len(K)], device=dev)]
        if self.stale:
            z.append(torch.tensor(s["stale"], device=dev))
        if self.use_graph:
            x = graph.time_features(g, s["cutoff"]) if self.ages else g.x_dict
            ei = graph.snapshot_edges(g, s["cutoff"], self.window)
            h = {t: self.enc[t](v).relu() for t, v in x.items()}
            rt = graph.snapshot_routes(g, rts, s["cutoff"]) if self.use_routes else {}
            for i, conv in enumerate(self.convs):
                out = conv(h, ei)
                for (src, mid, dst, name), (a, b, c) in rt.items():
                    ws, wm = self.route[i][name.replace(".", "_")]
                    msg = (ws(h[src])[a] + wm(h[mid])[b]).relu()
                    out[dst] = out[dst] + scatter(msg, c, 0, dim_size=out[dst].shape[0], reduce="mean")
                h = {t: v.relu() + h[t] for t, v in out.items()}
            z.insert(0, h["Users"][s["rows"]])
        return self.head(torch.cat(z, 1))


def fit(variant, train, seed=0, hp=HP):
    torch.manual_seed(seed)
    week_bias, finetune = VARIANTS[variant][5:]
    net = Net(*VARIANTS[variant][:4], hp["hidden"], hp["layers"], hp.get("window", 0)).to(dev)
    # per training week and activity, a logit offset that absorbs that week's base rate (rates swing ~10x with
    # upstream gaps and the summer collapse), so the shared net only has to rank users; dropped when predicting
    wb = torch.zeros(len(train), len(EVENTS), device=dev, requires_grad=week_bias)
    opt = torch.optim.Adam([*net.parameters()] + [wb] * week_bias, lr=hp["lr"])
    pos = np.array([np.mean([s["y"][a].mean() for s in train if a in s["scored"]]) for a in EVENTS])
    pw = torch.tensor(((1 - pos) / pos) ** hp["pos_weight"], dtype=torch.float32, device=dev)

    def epoch(order, ep):
        tot = 0.0
        for i in order:
            s = train[i]
            m = torch.tensor([a in s["scored"] for a in EVENTS], device=dev)
            loss = F.binary_cross_entropy_with_logits((net(s) + wb[i])[:, m], torch.tensor(s["y"].to_numpy(np.float32), device=dev)[:, m],
                                                      pos_weight=pw[m])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        print(f"  epoch {ep}: loss {tot / len(order):.4f}", flush=True)

    for ep in range(hp["epochs"]):
        epoch(np.random.default_rng(seed + ep).permutation(len(train)), ep)
    if finetune is not None:  # concept drift: a few more epochs on the recent weeks only, at a tenth of the learning rate
        recent = [i for i, s in enumerate(train) if s["start"] >= finetune]
        for group in opt.param_groups:
            group["lr"] = hp["lr"] / 10
        for ep in range(3):
            epoch(np.random.default_rng(seed + ep).permutation(recent), f"fine-tune {ep}")
    return net


@torch.no_grad()
def proba(net, s):
    """net may be a list of nets (a seed ensemble): their probabilities are averaged."""
    return np.mean([torch.sigmoid(n(s)).cpu().numpy() for n in (net if isinstance(net, list) else [net])], 0)


def thresholds(net, weeks, n=N_TUNE):
    """Per activity, the probability cut maximising F1 pooled over the n newest weeks where it is scored
    (base rates drift a lot, so only recent weeks are trusted for calibration)."""
    out = {}
    for j, a in enumerate(EVENTS):
        ws = [s for s in weeks if a in s["scored"]][:n]
        p = np.concatenate([proba(net, s)[:, j] for s in ws])
        y = np.concatenate([s["y"][a].to_numpy() for s in ws]) == 1
        grid = np.linspace(0.01, 0.99, 99)
        f1 = [2 * (y & (p >= c)).sum() / (y.sum() + (p >= c).sum()) for c in grid]
        out[a] = grid[int(np.argmax(f1))]
    return out


def predict(net, s, th):
    p = proba(net, s)
    return pd.DataFrame({a: (p[:, j] >= th[a]).astype(int) for j, a in enumerate(EVENTS)},
                        index=pd.Index(s["uids"], name="UserID"))


def train_weeks(weeks, period):
    if period == "recent":
        return [s for s in weeks if s["start"] >= SUMMER[1]]
    if period == "no-summer":
        return [s for s in weeks if not SUMMER[0] <= s["start"] < SUMMER[1]]
    return weeks


t0 = time.time()
weeks = []  # labelled weekly samples aligned with the test window, newest first
start = TEST_START - 7 * DAY
while start >= FIRST:
    if start + 7 * DAY <= end:
        weeks.append(sample(start, start - LAG, data.eligible(ev, cohort, start)))
    start -= 7 * DAY
print(f"{len(weeks)} weeks {weeks[-1]['start']:%m-%d}..{weeks[0]['start']:%m-%d}, graph on {dev}, {time.time() - t0:.0f}s")

if sys.argv[1:2] in (["exp"], ["hp"]):
    hp_mode = sys.argv[1] == "hp"  # hp: validate on the 3 weeks before the eval weeks, train on the weeks before those
    ev_w, rest = (weeks[N_EVAL:2 * N_EVAL], weeks[2 * N_EVAL:]) if hp_mode else (weeks[:N_EVAL], weeks[N_EVAL:])
    truths, masks = [s["y"] for s in ev_w], [s["scored"] for s in ev_w]
    last7 = [pd.DataFrame((s["multi"][:, K.index(7)::len(K)] > 0).astype(int), index=s["y"].index, columns=EVENTS)
             for s in ev_w]
    print("eval weeks", [f"{s['start']:%m-%d}" for s in ev_w], "skipped:",
          [(f"{s['start']:%m-%d}", sorted(set(EVENTS) - set(s["scored"]))) for s in ev_w])
    rows = [{"variant": "baseline last-7-days >= 1", "seed": 0, **data.score(last7, truths, masks)}]
    grid = [(", ".join(f"{k}={x}" for k, x in c.items()) or "default", "gnn", HP | c) for c in HP_GRID]
    variants = [(v, v, HP) for v in VARIANTS]
    # named runs work in both modes: `exp "gnn, hidden=32"` checks an hp pick on the held-out weeks,
    # `hp "gnn + week offsets"` gives a variant a second, independent set of validation weeks
    runs = [r for r in grid + variants + [(f"gnn, {n}", v, hp) for n, v, hp in grid] if r[0] in sys.argv[2:]]
    runs = runs or (grid if hp_mode else variants)
    for name, v, hp in runs:
        nets = []
        for seed in range(N_SEEDS):
            t0 = time.time()
            try:
                net = fit(v, train_weeks(rest, VARIANTS[v][4]), seed, hp)
            except torch.OutOfMemoryError:
                print(f"{name}: out of GPU memory, skipped", flush=True)
                torch.cuda.empty_cache()
                break
            th = thresholds(net, rest)
            rows.append({"variant": name, "seed": seed, **data.score([predict(net, s, th) for s in ev_w], truths, masks)})
            print(f"{name} seed {seed}: {rows[-1]['score']:.4f} {time.time() - t0:.0f}s", flush=True)
            nets.append(net)
            for n in TUNE_ALT * (name == FINAL):  # same nets, thresholds from a shorter / longer window
                th = thresholds(net, rest, n)
                rows.append({"variant": f"{name}, thresholds from {n} weeks", "seed": seed,
                             **data.score([predict(net, s, th) for s in ev_w], truths, masks)})
        if len(nets) > 1:  # seed ensemble: average the seeds' probabilities, then tune thresholds on that
            th = thresholds(nets, rest)
            rows.append({"variant": f"{name}, seed ensemble", "seed": 0,
                         **data.score([predict(nets, s, th) for s in ev_w], truths, masks)})
            print(f"{name}, seed ensemble: {rows[-1]['score']:.4f}", flush=True)
    # RESULTS=name writes outputs/name.csv instead, so parallel runs (one per GPU) do not overwrite each other
    res, path = pd.DataFrame(rows), ROOT / f"outputs/{os.environ.get('RESULTS', sys.argv[1])}.csv"
    if path.exists():  # keep earlier results of variants not rerun now
        old = pd.read_csv(path)
        res = pd.concat([old[~old.variant.isin(res.variant)], res])
    res.to_csv(path, index=False)
    print(res.drop(columns="seed").groupby("variant", sort=False).agg(["mean", "std"]).round(4).to_string())
else:
    test = pd.read_csv(ROOT / "assignment2/submission/test_input.csv").UserID.to_numpy()
    net = fit(FINAL, train_weeks(weeks, VARIANTS[FINAL][4]))
    th = thresholds(net, weeks)
    out = predict(net, sample(TEST_START, end, test), th)[EVENTS]
    assert len(out) == len(set(test)) and out.isin([0, 1]).all().all()
    path = ROOT / f"outputs/output_{STUDENT_ID}.csv"
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path)
    torch.save({"state_dict": net.state_dict(), "hp": HP, "thresholds": th}, ROOT / f"outputs/model_{STUDENT_ID}.pt")
    print(f"wrote {path} (data up to {end}), thresholds {th}, positive rate:", out.mean().round(3).to_dict())
