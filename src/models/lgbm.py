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
        from inspect import signature

        import lightgbm as lgb
        import numpy as np

        def finite_rows(x, labels):
            y = np.asarray(labels)
            ok = np.isfinite(y)
            if not ok.any():
                raise ValueError("No valid labels for this lead")
            return x[ok], y[ok]

        cfg = self.default_params()
        for lead in self.leads:
            reg = lgb.LGBMRegressor(**cfg)
            fit_kwargs: dict[str, Any] = {}
            if x_val is not None and y_val_by_lead is not None:
                validation = finite_rows(x_val, y_val_by_lead[lead])
                if "eval_X" in signature(reg.fit).parameters:
                    fit_kwargs["eval_X"], fit_kwargs["eval_y"] = validation
                else:
                    fit_kwargs["eval_set"] = [validation]
                fit_kwargs["callbacks"] = [lgb.early_stopping(50, verbose=False)]
            reg.fit(*finite_rows(x_train, y_train_by_lead[lead]), **fit_kwargs)
            self.models[lead] = reg

    def predict(self, x_test) -> dict[int, Any]:
        return {lead: self.models[lead].predict(x_test) for lead in self.leads}

    def treeshap_summary(self, x, feature_names=None, batch_size=4096):
        """Mean absolute and signed exact contributions, excluding the bias column."""
        import numpy as np

        names = list(range(x.shape[1])) if feature_names is None else list(feature_names)
        if (
            not len(x)
            or len(names) != x.shape[1]
            or len(set(names)) != len(names)
            or batch_size < 1
        ):
            raise ValueError("Expected samples and one unique name per feature")
        result = {}
        for lead in self.leads:
            signed = np.zeros(len(names))
            absolute = np.zeros_like(signed)
            for i in range(0, len(x), batch_size):
                values = self.models[lead].predict(x[i : i + batch_size], pred_contrib=True)[:, :-1]
                signed += values.sum(0)
                absolute += np.abs(values).sum(0)
            result[lead] = {
                name: dict(mean_abs_shap=a / len(x), mean_shap=b / len(x))
                for name, a, b in zip(names, absolute, signed)
            }
        return result
