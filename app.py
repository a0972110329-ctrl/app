"""鐵達尼號生存預測：中文 Streamlit 互動網頁。"""

from io import BytesIO

import pandas as pd
import streamlit as st

from prepare_data import CSV_PATH, FEATURES, add_family_features
from train_model import train_from_csv

st.set_page_config(page_title="鐵達尼號｜生存預測", page_icon="🚢", layout="wide")


@st.cache_resource(show_spinner="正在讀取 CSV 並訓練隨機森林模型…")
def load_model(csv_content: bytes) -> dict:
    # 以 CSV 內容為快取鍵：資料更改才重訓，操作表單不會重複訓練。
    return train_from_csv(BytesIO(csv_content))


st.caption("TITANIC · MACHINE LEARNING LAB")
st.title("鐵達尼號生存預測")
st.write("輸入乘客的基本資料，探索隨機森林如何預測生存結果。")

if not CSV_PATH.exists():
    st.warning("尚未建立資料集。請先在終端機執行下列指令，再重新整理網頁。")
    st.code("python prepare_data.py", language="bash")
    st.stop()

try:
    csv_content = CSV_PATH.read_bytes()
    result = load_model(csv_content)
except (OSError, ValueError) as error:
    st.error(f"讀取資料或訓練失敗：{error}")
    st.info("請執行 python prepare_data.py 重新產生 CSV，然後重新整理。")
    st.stop()

model, metrics, data = result["model"], result["metrics"], result["data"]

with st.sidebar:
    st.header("🚢 乘客資料實驗室")
    st.write("從歷史資料出發，體驗完整的機器學習流程。")
    st.divider()
    st.markdown("**資料流程**\n\n1. seaborn 載入 Titanic\n2. 清理、轉換並輸出 CSV\n3. 讀入 CSV，切分訓練／測試集\n4. 訓練隨機森林分類模型\n5. 輸入乘客資料並預測")
    st.divider()
    st.caption("模型設定：300 棵決策樹、最大深度 8、葉節點至少 2 筆資料，亂數種子 42。")
    st.caption("本專案為歷史資料的教學示範，預測值不代表真實個人的命運。")

stat_columns = st.columns(3)
stat_columns[0].metric("資料筆數", f"{metrics['total_rows']:,}")
stat_columns[1].metric("測試集準確率", f"{metrics['accuracy']:.1%}")
stat_columns[2].metric("訓練／測試筆數", f"{metrics['train_rows']} / {metrics['test_rows']}")
st.divider()

prediction_tab, model_tab, data_tab = st.tabs(["乘客生存預測", "模型評估", "資料與清理說明"])

with prediction_tab:
    input_column, output_column = st.columns([1.3, 1], gap="large")
    with input_column:
        st.subheader("建立乘客資料")
        st.caption("票價為當時的英鎊金額；同行親屬人數不包含乘客本人。")
        with st.form("passenger_form"):
            left, right = st.columns(2)
            pclass = left.selectbox("船艙等級", [1, 2, 3], index=2,
                                    format_func=lambda value: {1: "一等艙", 2: "二等艙", 3: "三等艙"}[value])
            sex = right.selectbox("性別（原始資料分類）", ["female", "male"],
                                  format_func=lambda value: {"female": "女性", "male": "男性"}[value])
            age = left.number_input("年齡（歲）", min_value=0.0, max_value=100.0, value=28.0, step=0.5)
            fare = right.number_input("票價（英鎊）", min_value=0.0, max_value=10000.0, value=32.0, step=1.0)
            sibsp = left.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=8, value=0, step=1)
            parch = right.number_input("同行父母／子女人數", min_value=0, max_value=6, value=0, step=1)
            embarked = st.selectbox("登船港口", ["S", "C", "Q"], format_func=lambda value: {
                "S": "南安普敦 Southampton", "C": "瑟堡 Cherbourg", "Q": "皇后鎮 Queenstown",
            }[value])
            submitted = st.form_submit_button("預測生存結果", type="primary", width="stretch")

    with output_column:
        st.subheader("預測結果")
        if submitted:
            passenger = add_family_features(pd.DataFrame([{
                "pclass": pclass, "sex": sex, "age": age, "sibsp": sibsp,
                "parch": parch, "fare": fare, "embarked": embarked,
            }]))[FEATURES]
            # 與訓練共用 Pipeline，類別編碼及補值不需在網頁手動重做。
            predicted = int(model.predict(passenger)[0])
            probability = float(model.predict_proba(passenger)[0, list(model.classes_).index(1)])
            if predicted == 1:
                st.success("模型預測：生存")
            else:
                st.warning("模型預測：未生存")
            st.metric("模型估計生存機率", f"{probability:.1%}")
            st.progress(probability)
            st.caption("此數值為隨機森林的機率估計，未經額外機率校準；並非結果保證。")
            st.write(f"家庭總人數：**{sibsp + parch + 1} 人**（包含本人）")
            st.write(f"旅行型態：**{'獨自旅行' if sibsp + parch == 0 else '與親屬同行'}**")
            if age > data["age"].max() or fare > data["fare"].max():
                st.info("年齡或票價超出此資料集的觀測範圍，請審慎解讀預測。")
            st.caption("以上結果對應最近一次按下按鈕時提交的資料；修改輸入後請再次預測。")
        else:
            st.info("填寫左側資料後，按下「預測生存結果」。")
            st.markdown("模型會綜合考慮 **艙等、性別、年齡、票價、親屬人數與登船港口**，再給出生存分類與機率估計。")

with model_tab:
    st.subheader("在未參與訓練的資料上評估")
    st.write("採用分層隨機切分，80% 用於訓練、20% 用於測試。網頁預測使用同一個受評估的模型。")
    score_columns = st.columns(3)
    score_columns[0].metric("準確率 Accuracy", f"{metrics['accuracy']:.3f}")
    score_columns[1].metric("生存類別 F1", f"{metrics['f1']:.3f}")
    score_columns[2].metric("ROC AUC", f"{metrics['roc_auc']:.3f}")
    st.caption("準確率衡量整體答對比例；F1 綜合生存類別的精確率與召回率；ROC AUC 衡量模型區分兩類的能力。")
    st.markdown("**混淆矩陣**")
    st.dataframe(pd.DataFrame(metrics["confusion_matrix"],
                              index=["實際未生存", "實際生存"],
                              columns=["預測未生存", "預測生存"]), width="stretch")
    st.caption("評估來自單次固定切分，並不代表所有資料或情境的表現。")

with data_tab:
    st.subheader("清理後的 Titanic 資料")
    st.markdown("""
    - **目標欄位**：`survived`，0 表示未生存、1 表示生存。
    - **選取欄位**：艙等、性別、年齡、同行親屬人數、票價及登船港口。
    - **資料轉換**：修正數值型別、統一類別文字，建立家庭總人數與是否獨行特徵。
    - **避免答案洩漏**：排除 `alive`；不採用重複資訊 `class`、`embark_town` 與缺失過多的 `deck`。
    - **缺失值**：CSV 保留年齡、票價或港口的空值；切分後，僅使用訓練集計算數值中位數與類別眾數。
    - **類別編碼**：性別與港口使用 One-hot encoding；訓練及預測沿用同一個 Pipeline。
    """)
    st.dataframe(data.head(30), hide_index=True, width="stretch")
    st.download_button("下載完整清理後 CSV", csv_content, file_name="titanic_clean.csv", mime="text/csv")
    st.caption("表格顯示前 30 筆；下載檔包含全部資料。")
