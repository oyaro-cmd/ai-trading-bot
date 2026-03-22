import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import yaml
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def train(config):
    cfg_m = config['model']
    df    = pd.read_csv(config['data']['processed_path'], index_col=0, parse_dates=True)

    features = cfg_m['features']
    X = df[features]
    y = df[cfg_m['target']]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg_m['test_size'], shuffle=False
    )

    os.makedirs("models", exist_ok=True)

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=50,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test))
    joblib.dump(rf, cfg_m['model_path'])
    print(f"🌲 Random Forest Accuracy: {rf_acc:.4f}")

    # XGBoost
    scale = (y_train == 0).sum() / (y_train == 1).sum()
    xgb   = XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.02,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale,
        eval_metric='auc',
        random_state=42,
        n_jobs=-1
    )
    xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    xgb_acc = accuracy_score(y_test, xgb.predict(X_test))
    joblib.dump(xgb, cfg_m['xgb_path'])
    print(f"🚀 XGBoost Accuracy:       {xgb_acc:.4f}")

    print(f"\n📊 XGBoost Classification Report:")
    print(classification_report(y_test, xgb.predict(X_test), target_names=["SELL", "BUY"]))

    # Feature importance chart
    fi = pd.Series(xgb.feature_importances_, index=features).sort_values(ascending=False)
    print(f"📈 Top Features:\n{fi.to_string()}\n")

    fig, ax = plt.subplots(figsize=(10, 5))
    fi.plot(kind='bar', ax=ax, color='steelblue')
    ax.set_title("XGBoost Feature Importance")
    ax.set_ylabel("Score")
    plt.tight_layout()
    plt.savefig("data/feature_importance.png")
    print("💾 Saved → data/feature_importance.png")

    return rf, xgb, X_test, y_test


if __name__ == "__main__":
    config = load_config()
    train(config)
