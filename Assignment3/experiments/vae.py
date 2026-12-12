"""E7 wild idea: a VAE compresses the 11 features into a small latent code; a model then predicts quality from it.

VAELatent is a sklearn transformer (fit on the training fold's features only, no labels): transform() returns
the latent means, appended to the original features unless only=True.
"""
import numpy as np
import torch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from torch import nn


class VAELatent(TransformerMixin, BaseEstimator):
    def __init__(self, dim=4, epochs=60, beta=1.0, only=False, seed=0):
        self.dim, self.epochs, self.beta, self.only, self.seed = dim, epochs, beta, only, seed

    def fit(self, X, y=None):
        torch.manual_seed(self.seed)
        torch.set_num_threads(4)
        self.scaler_ = StandardScaler().fit(X)
        Z = torch.tensor(self.scaler_.transform(X), dtype=torch.float32)
        d = Z.shape[1]
        self.enc_ = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2 * self.dim))
        dec = nn.Sequential(nn.Linear(self.dim, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, d))
        opt = torch.optim.Adam([*self.enc_.parameters(), *dec.parameters()], lr=2e-3)
        for _ in range(self.epochs):
            for batch in torch.randperm(len(Z)).split(256):
                x = Z[batch]
                mu, logvar = self.enc_(x).chunk(2, 1)
                z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
                kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1).mean()
                loss = ((dec(z) - x) ** 2).sum(1).mean() + self.beta * kl
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    def transform(self, X):
        with torch.no_grad():
            mu = self.enc_(torch.tensor(self.scaler_.transform(X), dtype=torch.float32)).chunk(2, 1)[0].numpy()
        return mu if self.only else np.hstack([np.asarray(X, dtype=float), mu])
