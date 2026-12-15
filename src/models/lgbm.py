"""Pixel-shared LightGBM per-lead forecaster wrapper (with TreeSHAP attribution hook)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from configs.constants import SEED_DEFAULT


@dataclass
class LGBMForecaster:
    """Multi-lead independent LightGBM regressor operating on 2D tabular features `(N, F)`."""

    leads: tuple[int, ...]
    seed: int = SEED_DEFAULT
    params: dict[str, Any] = field(default_factory=dict)
    models: dict[int, Any] = field(default_factory=dict, init=False)

    def default_params(self) -> dict[str, Any]:
        base = {
            "objective": "regression",
            "metric": "mae",
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 50,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "n_estimators": 1000,
            "random_state": self.seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        base.update(self.params)
        return base

    def fit(self, x_train, y_train_by_lead: dict[int, Any], x_val=None, y_val_by_lead=None) -> None:
        import lightgbm as lgb

        cfg = self.default_params()
        for lead in self.leads:
            reg = lgb.LGBMRegressor(**cfg)
            fit_kwargs: dict[str, Any] = {}
            if x_val is not None and y_val_by_lead is not None:
                fit_kwargs["eval_set"] = [(x_val, y_val_by_lead[lead])]
                fit_kwargs["callbacks"] = [lgb.early_stopping(50, verbose=False)]
            reg.fit(x_train, y_train_by_lead[lead], **fit_kwargs)
            self.models[lead] = reg

    def predict(self, x_test) -> dict[int, Any]:
        return {lead: self.models[lead].predict(x_test) for lead in self.leads}
