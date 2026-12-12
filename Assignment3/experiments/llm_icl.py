"""E7d pilot: can an LLM predict quality by in-context learning from labelled example rows?

For 400 held-out rows (fold 0 of folds(0)), the prompt lists 40 labelled train rows as text, then the query row;
the score is the expected quality under the LLM's next-token probabilities for the digits 3..8.
Variants: named features + 40 nearest neighbours, anonymous features (x1..x11, no chemistry prior) + the same
neighbours, named features + 40 random rows. Baselines on the same rows: mean label of the 40 neighbours, ebm_clf.

GPU (Qwen3-8B is cached on gpu8 and gpu9):  HOSTS="gpu8|gpu9" gpu_run.sh 60 $PWD 'HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO python -m experiments.llm_icl'
Writes outputs/e7/llm_icl.npz; prints Spearman correlation with the true quality.
"""
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.dataset import TARGET, folds, load
from experiments.zoo import OUT

K, N = 40, 400


def row_text(x, names, label=None):
    return ", ".join(f"{n}={v:g}" for n, v in zip(names, x)) + f" -> quality={'' if label is None else label}"


def main():
    train, _ = load()
    feats = list(train.columns.drop(["id", TARGET]))
    X, y = train[feats].to_numpy(), train[TARGET].to_numpy()
    a, b = next(folds(0).split(X, y))
    rng = np.random.default_rng(0)
    rows = rng.choice(b, N, replace=False)
    scale = StandardScaler().fit(X[a]).transform
    w = np.ones(11); w[-1] = 3.0  # same alcohol stretch as knn400a3
    nbrs = a[NearestNeighbors(n_neighbors=K).fit(scale(X[a]) * w).kneighbors(scale(X[rows]) * w)[1]]

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    llm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda").eval()
    digits = np.arange(3, 9)
    ids = [tok.convert_tokens_to_ids(str(d)) for d in digits]
    named = ("Red wine samples: physicochemical measurements and the quality score (0-10) given by tasters.\n", feats)
    anon = ("Samples: 11 numeric features and an integer label.\n", [f"x{i + 1}" for i in range(11)])

    @torch.inference_mode()
    def score(header, names, ctx, q):
        lines = [row_text(X[j], names, y[j]) for j in ctx[::-1]]  # nearest example last, next to the query
        prompt = header + "\n".join(lines + [row_text(X[q], names)])
        logits = llm(**tok(prompt, return_tensors="pt").to("cuda")).logits[0, -1, ids].float()
        return float(torch.softmax(logits, 0).cpu().numpy() @ digits)

    out = {"rows": rows, "y": y[rows], "knn_mean": y[nbrs].mean(1),
           "ebm_clf": np.load(OUT / "ebm_clf_s0.npz")["oof"][rows]}
    rand = [rng.choice(a, K, replace=False) for _ in rows]
    for name, (header, names), ctx in [("llm_named_knn", named, nbrs), ("llm_anon_knn", anon, nbrs),
                                       ("llm_named_rand", named, rand)]:
        out[name] = np.array([score(header, names, c, q) for c, q in zip(ctx, rows)])
        print(name, "done", flush=True)
    np.savez(OUT / "llm_icl.npz", **out)
    for k, v in out.items():
        if k not in ("rows", "y"):
            print(f"{k:16s} spearman {spearmanr(v, out['y'])[0]:.4f}")


if __name__ == "__main__":
    main()
