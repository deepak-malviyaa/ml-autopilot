import json
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import joblib
import numpy as np
import pandas as pd
import pytest

from ml_autopilot.config import Metadata
from ml_autopilot.evaluation import gate, score
from ml_autopilot.model import ModelBundle
from ml_autopilot.preparation import FeatureSchema, fit_features, split_rows
from ml_autopilot.serving import handler
from ml_autopilot.training import fit_model


FEATURES = FeatureSchema(("amount",), ("segment",))


def data(classes=2):
    index = np.arange(120)
    labels = np.array(["A", "B", "C"])
    return pd.DataFrame({"amount": index.astype(float), "segment": labels[index % classes],
                         "target": labels[index % classes]})


def test_preprocessor_learns_only_from_train_and_handles_unknown(config):
    train = pd.DataFrame({"amount": [1, 3, np.nan, 5], "segment": ["A", "B", "A", None],
                          "target": ["A", "B", "B", "A"]})
    fitted = fit_features(train, FEATURES, config)
    numeric = fitted.transformer.named_transformers_["numeric"]
    assert numeric["impute"].statistics_.tolist() == [3]
    assert numeric["scale"].mean_.tolist() == [3]
    categories = fitted.transformer.named_transformers_["categorical"]["encode"].categories_[0]
    assert categories.tolist() == ["value:A", "value:B"]
    assert fitted.transform(pd.DataFrame({"amount": [None], "segment": ["unseen"]})).shape == (1, 3)


def test_split_membership_is_reproducible_disjoint_and_stratified(config):
    frame = data()
    one = split_rows(frame, config)
    two = split_rows(frame, config)
    assert sum(map(len, one.values())) == len(frame)
    assert len(pd.concat(one.values()).amount.unique()) == len(frame)
    for key, split in one.items():
        pd.testing.assert_frame_equal(split, two[key])
        assert split.target.value_counts().to_dict() == {"A": len(split) // 2, "B": len(split) // 2}


def test_missing_target_policy_and_rare_class_validation(config):
    frame = data()
    frame.loc[0, "target"] = None
    with pytest.raises(ValueError, match="missing values"):
        split_rows(frame, config)
    drop = Metadata.model_validate(config.model_dump() | {"preprocessing": {"missing_target": "drop"}})
    assert sum(map(len, split_rows(frame, drop).values())) == 119
    frame.loc[1, "target"] = "C"
    with pytest.raises(ValueError, match="Cannot split"):
        split_rows(frame, drop)


@pytest.mark.parametrize("algorithm,classes", [
    ("logistic_regression", 2), ("random_forest", 2), ("xgboost", 2), ("logistic_regression", 3),
])
def test_classification_train_evaluate_and_raw_prediction(config, algorithm, classes, tmp_path):
    params = {} if algorithm == "logistic_regression" else {"n_estimators": 10}
    evaluation = config.evaluation.model_dump()
    if classes == 2:
        evaluation["positive_label"] = "A"
    cfg = Metadata.model_validate(config.model_dump() | {
        "training": {"algorithm": algorithm, "hyperparameters": params}, "evaluation": evaluation,
    })
    splits = split_rows(data(classes), cfg)
    train = splits["train"]
    fitted = fit_features(train, FEATURES, cfg)
    assert fitted.labels == (("B", "A") if classes == 2 else ("A", "B", "C"))
    model = fit_model(cfg, fitted.transform(train), fitted.target(train.target))
    validation = splits["validation"]
    metrics = score(cfg, model, fitted.transform(validation), fitted.target(validation.target))
    assert all(0.9 <= value <= 1 for value in metrics.values())
    assert gate(cfg, metrics)["passed"]
    assert not gate(cfg, {"f1": 0.4})["passed"]
    path = tmp_path / "model.joblib"
    joblib.dump(ModelBundle(fitted, model, algorithm), path)
    served = joblib.load(path).predict([{"amount": 100, "segment": "B"}])[0]
    assert served["label"] == "B"
    assert sum(served["probabilities"].values()) == pytest.approx(1, abs=1e-6)


@pytest.mark.parametrize("algorithm", ["random_forest", "xgboost"])
def test_regression_metrics_and_error_gate(config, algorithm):
    cfg = Metadata.model_validate(config.model_dump() | {
        "problem_type": "regression", "validation": {"strategy": "random"},
        "training": {"algorithm": algorithm, "hyperparameters": {"n_estimators": 20}},
        "evaluation": {"metrics": ["mae", "rmse", "r2"], "gate_metric": "rmse", "threshold": 5.0},
    })
    frame = data()
    frame["target"] = frame.amount * 0.25 + 1
    splits = split_rows(frame, cfg)
    train = splits["train"]
    fitted = fit_features(train, FEATURES, cfg)
    model = fit_model(cfg, fitted.transform(train), fitted.target(train.target))
    test = splits["test"]
    features = fitted.transform(test)
    metrics = score(cfg, model, features, fitted.target(test.target))
    assert set(metrics) == {"mae", "rmse", "r2"}
    assert metrics["r2"] > 0.8
    assert gate(cfg, metrics)["passed"]
    assert not gate(cfg, {"rmse": 5.1})["passed"]
    with np.errstate(divide="ignore"):
        assert score(cfg, model, features, np.ones(len(test)), allow_undefined=True)["r2"] is None


def test_http_serving_contract(config):
    frame = data()
    fitted = fit_features(frame, FEATURES, config)
    model = fit_model(config, fitted.transform(frame), fitted.target(frame.target))
    bundle = ModelBundle(fitted, model, config.training.algorithm)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler(bundle, "/health", "/predict")) as server:
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(server.serve_forever)
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urlopen(f"{base}/health", timeout=5) as reply:
                    assert json.load(reply) == {"status": "ready"}
                for instance, status in (({"amount": None, "segment": "A"}, 200), ({"amount": True}, 400)):
                    request = Request(
                        f"{base}/predict", json.dumps({"instances": [instance]}).encode(),
                        {"Content-Type": "application/json"},
                    )
                    if status == 200:
                        with urlopen(request, timeout=5) as reply:
                            assert json.load(reply)["predictions"][0]["label"] == "A"
                    else:
                        with pytest.raises(HTTPError) as failed:
                            urlopen(request, timeout=5)
                        with failed.value as reply:
                            assert reply.code == status
            finally:
                server.shutdown()
