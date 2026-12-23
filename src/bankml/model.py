import lightgbm as lgb
import numpy as np

BASE_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "num_leaves": 255,
    "max_depth": 12,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "min_data_in_leaf": 30,
    "lambda_l1": 0.5,
    "lambda_l2": 0.5,
    "verbose": -1,
}


def train_ensemble(train, valid, features, categorical, config):
    positive_count = int(train["flag"].sum())
    negative_count = len(train) - positive_count
    if positive_count == 0 or negative_count == 0:
        raise ValueError("Training data must contain both target classes")

    models = []
    for seed, learning_rate in zip(config.seeds, config.learning_rates):
        params = {
            **BASE_PARAMS,
            "seed": seed,
            "learning_rate": learning_rate,
            "scale_pos_weight": negative_count / positive_count,
            "n_jobs": config.n_jobs,
        }
        train_set = lgb.Dataset(
            train[features], label=train["flag"], categorical_feature=categorical
        )
        valid_set = lgb.Dataset(
            valid[features],
            label=valid["flag"],
            reference=train_set,
            categorical_feature=categorical,
        )
        model = lgb.train(
            params,
            train_set,
            num_boost_round=config.num_boost_round,
            valid_sets=[valid_set],
            callbacks=[
                lgb.early_stopping(config.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(0),
            ],
        )
        models.append(model)
    return models


def predict_ensemble(models, frame):
    predictions = [model.predict(frame) for model in models]
    return np.mean(predictions, axis=0)
