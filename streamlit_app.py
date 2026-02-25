import importlib
import pickle
import sys

import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="CD vs UC 预测", page_icon="🧬", layout="wide")


# --- 解决：部分模型用 numpy 2.x 保存，在 numpy 1.x 环境加载会找不到 numpy._core 相关模块 ---
def _ensure_numpy_pickle_compat():
    aliases = {
        "numpy._core": "numpy.core",
        "numpy._core.multiarray": "numpy.core.multiarray",
        "numpy._core._multiarray_umath": "numpy.core._multiarray_umath",
        "numpy._core.umath": "numpy.core.umath",
    }
    for old, new in aliases.items():
        if old not in sys.modules:
            sys.modules[old] = importlib.import_module(new)


@st.cache_resource
def load_model(model_path: str):
    _ensure_numpy_pickle_compat()
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model


def predict_df(model, df: pd.DataFrame, label_map: dict, fill_missing: str):
    # 从模型获取需要的特征列
    if hasattr(model, "feature_names_in_"):
        feature_cols = list(model.feature_names_in_)
    else:
        # 兜底：如果模型里没有 feature_names_in_，就用除 Outcome 外的全部数值列（不太推荐，但能跑）
        feature_cols = [c for c in df.columns if c != "Outcome"]

    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"数据缺少模型需要的列：{missing_cols}")

    X = df[feature_cols].copy()

    # 缺失值处理
    if X.isna().any().any():
        if fill_missing == "median":
            X = X.fillna(X.median(numeric_only=True))
        elif fill_missing == "mean":
            X = X.fillna(X.mean(numeric_only=True))
        else:  # drop
            keep_idx = ~X.isna().any(axis=1)
            df = df.loc[keep_idx].copy()
            X = X.loc[keep_idx].copy()

    # 预测
    pred = model.predict(X)

    # 概率（你的 SVC 模型有 predict_proba）
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        classes = list(model.classes_)
    else:
        classes = list(np.unique(pred))

    # 生成输出
    out = df.copy()
    out["pred_label_raw"] = pred
    out["pred_disease"] = [label_map.get(int(p), str(p)) for p in pred]

    if proba is not None:
        # 把每个类别的概率列展开（例如 proba_0, proba_1）
        for i, cls in enumerate(classes):
            out[f"proba_{cls}"] = proba[:, i]

        # 同时给出 CD/UC 两列概率（根据映射）
        # 如果映射是 0->CD,1->UC，则 proba_0=CD概率, proba_1=UC概率
        inv_map = {v: k for k, v in label_map.items()}
        if "CD" in inv_map and inv_map["CD"] in classes:
            out["proba_CD"] = out[f"proba_{inv_map['CD']}"]
        if "UC" in inv_map and inv_map["UC"] in classes:
            out["proba_UC"] = out[f"proba_{inv_map['UC']}"]

    return out, feature_cols


def main():
    st.title("🧬 疾病预测：CD vs UC（SVM 模型）")

    with st.sidebar:
        st.header("设置")
        model_path = st.text_input("模型路径", value="svm_model.pkl")
        default_csv = st.checkbox("使用默认 testdata.csv（本地同目录）", value=True)

        st.subheader("标签映射（很重要）")
        st.caption("如果你确定 Outcome/类别编码含义，可在这里指定。默认：0=CD, 1=UC。")
        map_mode = st.radio("映射方式", ["0=CD, 1=UC（默认）", "0=UC, 1=CD"], index=0)
        if map_mode.startswith("0=CD"):
            label_map = {0: "CD", 1: "UC"}
        else:
            label_map = {0: "UC", 1: "CD"}

        st.subheader("缺失值处理")
        fill_missing = st.selectbox("策略", ["median", "mean", "drop"], index=0)

    # 读数据
    uploaded = None
    if not default_csv:
        uploaded = st.file_uploader("上传用于预测的 CSV", type=["csv"])

    try:
        model = load_model(model_path)
    except Exception as e:
        st.error(f"模型加载失败：{e}")
        st.stop()

    st.success(f"模型已加载：{type(model).__name__}")

    if default_csv:
        try:
            df = pd.read_csv("testdata.csv")
        except Exception as e:
            st.error(f"读取 testdata.csv 失败：{e}")
            st.stop()
    else:
        if uploaded is None:
            st.info("请上传 CSV 文件后开始预测。")
            st.stop()
        df = pd.read_csv(uploaded)

    st.write("数据预览：")
    st.dataframe(df.head(20), use_container_width=True)

    # 预测
    try:
        result, feature_cols = predict_df(model, df, label_map=label_map, fill_missing=fill_missing)
    except Exception as e:
        st.error(f"预测失败：{e}")
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("模型使用的特征列")
        st.write(feature_cols)
    with col2:
        st.subheader("预测结果统计")
        st.write(result["pred_disease"].value_counts(dropna=False))

    st.subheader("详细预测结果")
    st.dataframe(result, use_container_width=True)

    # 如果有真实标签 Outcome，则给出简单评估
    if "Outcome" in result.columns:
        st.subheader("（可选）与 Outcome 对比评估")
        # 统一 outcome 映射成 CD/UC
        try:
            true_disease = result["Outcome"].astype(int).map(label_map)
            pred_disease = result["pred_label_raw"].astype(int).map(label_map)
            acc = (true_disease == pred_disease).mean()
            st.write(f"Accuracy（按当前映射计算）：**{acc:.4f}**")

            cm = pd.crosstab(true_disease, pred_disease, rownames=["True"], colnames=["Pred"])
            st.write("混淆矩阵：")
            st.dataframe(cm, use_container_width=True)
        except Exception as e:
            st.warning(f"评估计算失败（可能是 Outcome 不是 0/1 或映射不一致）：{e}")

    # 下载
    st.download_button(
        label="⬇️ 下载预测结果 CSV",
        data=result.to_csv(index=False).encode("utf-8-sig"),
        file_name="predictions_cd_uc.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
