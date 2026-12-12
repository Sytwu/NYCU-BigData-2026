"""Train a model from core.models, report 5-fold OOF QWK, write a Kaggle submission.

Usage: python train.py --model linear
"""
import argparse
import json

from sklearn.model_selection import cross_val_predict

from core.dataset import ROOT, TARGET, folds, load, write_submission
from core.metrics import fit_cuts, qwk, to_grade
from core.models import MODELS


def run(name):
    train, test = load()
    features = test.columns.drop("id")

    # 1. CV score: out-of-fold predictions for every train row, cut points fitted on them
    oof = cross_val_predict(MODELS[name](), train[features], train[TARGET], cv=folds())
    cuts = fit_cuts(train[TARGET], oof)
    score = qwk(train[TARGET], to_grade(oof, cuts))
    print(f"{name}: OOF QWK {score:.4f}")

    # 2. submission: refit on all of train, predict test with the OOF cut points
    model = MODELS[name]().fit(train[features], train[TARGET])
    out = ROOT / "outputs" / "runs" / name
    write_submission(test["id"], to_grade(model.predict(test[features]), cuts), out / "submission.csv")
    (out / "score.json").write_text(json.dumps({"oof_qwk": score, "cuts": cuts.round(4).tolist()}, indent=2) + "\n")
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="linear", choices=MODELS)
    run(parser.parse_args().model)
