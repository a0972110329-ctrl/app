"""第二步：讀入清理後的 CSV，以隨機森林分類器訓練及評估。"""

import json
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from prepare_data import BASE_DIR, CSV_PATH, FEATURES, TARGET

NUMERIC_FEATURES = ["pclass", "age", "sibsp", "parch", "fare", "family_size", "alone"]
CATEGORICAL_FEATURES = ["sex", "embarked"]


def train_from_csv(csv_source: Path | BytesIO = CSV_PATH) -> dict:
    """所有訓練資料都來自 CSV；回傳模型及獨立測試集的評估。"""
    data = pd.read_csv(csv_source)
    missing = set(FEATURES + [TARGET]) - set(data.columns)
    if missing:
        raise ValueError(f"CSV 缺少必要欄位：{', '.join(sorted(missing))}")
    if data.empty or data[TARGET].isna().any() or set(data[TARGET].unique()) != {0, 1}:
        raise ValueError("CSV 的 survived 欄位必須包含 0 與 1，且不可缺失。")

    # 分層抽樣維持生存／未生存的比例；固定亂數種子以利重現。
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.2,
        random_state=42, stratify=data[TARGET],
    )
    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ("category", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL_FEATURES),
    ])
    # Pipeline 保證補值與編碼只在訓練集 fit，預測時沿用相同轉換。
    model = Pipeline([
        ("preprocess", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=2,
            random_state=42, n_jobs=-1,
        )),
    ])
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    survival_index = list(model.classes_).index(1)
    probability = model.predict_proba(x_test)[:, survival_index]
    metrics = {
        "total_rows": len(data), "train_rows": len(x_train), "test_rows": len(x_test),
        "accuracy": float(accuracy_score(y_test, predicted)),
        "f1": float(f1_score(y_test, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probability)),
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
        "random_state": 42,
    }
    return {"model": model, "metrics": metrics, "data": data}


if __name__ == "__main__":
    if not CSV_PATH.exists():
        raise SystemExit("找不到清理後的 CSV，請先執行：python prepare_data.py")
    result = train_from_csv()
    artifact_dir = BASE_DIR / "artifacts"
    artifact_dir.mkdir(exist_ok=True)
    joblib.dump(result["model"], artifact_dir / "random_forest.joblib")
    (artifact_dir / "metrics.json").write_text(
        json.dumps(result["metrics"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"隨機森林訓練完成，測試集準確率：{result['metrics']['accuracy']:.2%}")
    print(f"模型與評估已儲存至：{artifact_dir}")
