"""第一步：使用 seaborn 載入 Titanic，清理並輸出 CSV。"""

from pathlib import Path

import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "titanic_clean.csv"
RAW_FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
FEATURES = RAW_FEATURES + ["family_size", "alone"]
TARGET = "survived"


def add_family_features(data: pd.DataFrame) -> pd.DataFrame:
    """訓練與網頁共用相同公式，避免特徵定義不一致。"""
    result = data.copy()
    result["family_size"] = result["sibsp"] + result["parch"] + 1
    result["alone"] = (result["family_size"] == 1).astype(int)
    return result


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    # 只取預測時能提供的欄位；alive 與答案等價，必須排除。
    # class、embark_town 是重複資訊，deck 缺失過多，因此不採用。
    data = raw[[TARGET] + RAW_FEATURES].copy()
    for column in [TARGET, "pclass", "age", "sibsp", "parch", "fare"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["sex"] = data["sex"].astype("string").str.strip().str.lower()
    data["embarked"] = data["embarked"].astype("string").str.strip().str.upper()
    data["embarked"] = data["embarked"].where(data["embarked"].isin(["C", "Q", "S"]))

    # 缺少標籤、艙等、性別或家庭人數的紀錄無法可靠使用。
    valid = data[TARGET].isin([0, 1]) & data["pclass"].isin([1, 2, 3])
    valid &= data["sex"].isin(["male", "female"])
    for column in ["sibsp", "parch"]:
        valid &= data[column].ge(0) & data[column].mod(1).eq(0)
    data = data.loc[valid].copy()
    for column in [TARGET, "pclass", "sibsp", "parch"]:
        data[column] = data[column].astype(int)

    # 不使用全資料的中位數補值；保留空值，訓練時只向訓練集學習。
    data.loc[~data["age"].between(0, 100), "age"] = float("nan")
    data.loc[~data["fare"].between(0, 10000), "fare"] = float("nan")
    # 沒有乘客 ID，特徵相同不代表同一人，因此不任意去除重複列。
    return add_family_features(data)[[TARGET] + FEATURES].reset_index(drop=True)


def prepare_data(output_path: Path = CSV_PATH) -> pd.DataFrame:
    # 將 seaborn 快取放在專案內；首次下載需要網路。
    cache_dir = BASE_DIR / ".cache" / "seaborn"
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw = sns.load_dataset("titanic", data_home=str(cache_dir))
    cleaned = clean_data(raw)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False, encoding="utf-8-sig")
    return cleaned


if __name__ == "__main__":
    frame = prepare_data()
    print(f"已輸出 {len(frame)} 筆清理後資料：{CSV_PATH}")
    print("空值將於切分資料後，由訓練集的中位數／眾數補齊：")
    print(frame.isna().sum().to_string())
