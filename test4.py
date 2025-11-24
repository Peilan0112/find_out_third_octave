# -*- coding: utf-8 -*-
"""
12 频点对比 & 模型评估（对数频率插值 + Keras 模型）
增加：在 RMSE 下面同时输出 MAE
"""
import os
import re
import numpy as np
import pandas as pd
data_layer=False
# ========== 配置区（请根据你的机器调整路径） ==========
TARGET_FREQS = [100.0, 160.0, 200.0, 315.0, 400.0, 630.0, 800.0,
                1250.0, 1600.0, 2500.0, 3150.0, 5000.0]
BASE_FREQS   = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0]  # CSV 必须存在
if data_layer:
    TRAIN_CSV_PATH = r"C:\Users\Administrator\Documents\porous_air_200000_22_test_0.4.csv"
    VAL_CSV_PATH   = r"C:\Users\Administrator\Documents\porous_air_50000_22_test_0.4.csv"  # 没有就留空 ""
    TEST_CSV_PATH  = r""  # 例如 r"C:\Users\Administrator\Documents\porous_air_test_50000_22.csv"
    SAVE_DIR   = r".\models\mixer6heads_test_0.4"
    FULL_MODEL = os.path.join(SAVE_DIR, "mixer6heads_12out_model.keras")  # 若你保存了 .keras
    BEST_WTS   = os.path.join(SAVE_DIR, "best.weights.h5")                 # 仅提示；无结构无法单独加载
    FEATURE_FREQS = BASE_FREQS[:]   # 模型输入使用 6 个基础频点列
else:
    TRAIN_CSV_PATH = r"C:\Users\Administrator\Documents\porous_air_200000_22.csv"
    VAL_CSV_PATH   = r"C:\Users\Administrator\Documents\porous_air_50000_22.csv"  # 没有就留空 ""
    TEST_CSV_PATH  = r""  # 例如 r"C:\Users\Administrator\Documents\porous_air_test_50000_22.csv"
    SAVE_DIR   = r".\models\mixer6heads"
    FULL_MODEL = os.path.join(SAVE_DIR, "mixer6heads_12out_model.keras")  # 若你保存了 .keras
    BEST_WTS   = os.path.join(SAVE_DIR, "best.weights.h5")                 # 仅提示；无结构无法单独加载
    FEATURE_FREQS = BASE_FREQS[:]   # 模型输入使用 6 个基础频点列



# ========== 工具函数：频点解析/映射/插值 ==========
def _parse_freq_from_name(name: str):
    """从列名结尾解析数字频点；失败返回 np.nan"""
    m = re.search(r'(\d+(?:\.\d+)?)\s*$', str(name))
    return float(m.group(1)) if m else np.nan


def _build_freq_to_col(df: pd.DataFrame):
    """建立 {频点: 列索引} 映射（按列名结尾数字识别；重复频点取首次出现）"""
    mp = {}
    for idx, name in enumerate(df.columns):
        f = _parse_freq_from_name(name)
        if not np.isnan(f) and f not in mp:
            mp[f] = idx
    return mp


def _get_feature_matrix_by_freqs(df: pd.DataFrame, freqs):
    """
    按列名结尾的频点数字，在 df 中依序提取 freqs 对应的列，返回 (N, len(freqs)) 的矩阵。
    若缺列会抛错，提醒补齐或检查列名。
    """
    freq2col = _build_freq_to_col(df)
    missing = [f for f in freqs if f not in freq2col]
    if missing:
        raise KeyError(f"CSV 缺少作为特征的频点列：{missing}（请确认列名以这些频点数字结尾）")
    X = np.stack([df.iloc[:, freq2col[f]].to_numpy(dtype=np.float64) for f in freqs], axis=1)
    return X, [freq for freq in freqs]


def _log_interp(v1, v2, f1, f2, ft):
    """在 log(f) 轴上线性插值：向量化支持"""
    f1 = np.asarray(f1, dtype=np.float64)
    f2 = np.asarray(f2, dtype=np.float64)
    ft = np.asarray(ft, dtype=np.float64)
    w = (np.log(ft) - np.log(f1)) / np.maximum(1e-12, (np.log(f2) - np.log(f1)))
    return v1 + w * (v2 - v1)


def _nearest_base_pair(ft):
    """给定目标频点，返回包围它的基础频点 (f_low, f_up)。超界则返回贴边 (x, x)。"""
    if ft <= BASE_FREQS[0]:
        return BASE_FREQS[0], BASE_FREQS[0]
    if ft >= BASE_FREQS[-1]:
        return BASE_FREQS[-1], BASE_FREQS[-1]
    for i in range(len(BASE_FREQS) - 1):
        if BASE_FREQS[i] <= ft <= BASE_FREQS[i + 1]:
            return BASE_FREQS[i], BASE_FREQS[i + 1]
    return BASE_FREQS[0], BASE_FREQS[0]


def _synthesize_from_bases(df: pd.DataFrame, target_freqs):
    """
    基于 CSV 的基础频点列（125/250/500/1000/2000/4000）合成 target_freqs 的数值矩阵。
    返回 synth: (N, M)
    """
    freq2col = _build_freq_to_col(df)
    missing = [f for f in BASE_FREQS if f not in freq2col]
    if missing:
        raise KeyError(f"CSV 缺少基础频点列：{missing}（请确保列名以这些频点数字结尾）")

    base_mat = np.stack([df.iloc[:, freq2col[f]].to_numpy(dtype=np.float64) for f in BASE_FREQS], axis=1)
    N = base_mat.shape[0]
    synth = np.zeros((N, len(target_freqs)), dtype=np.float64)

    for j, ft in enumerate(target_freqs):
        # 特殊规则
        if abs(ft - 100.0) < 1e-9:
            synth[:, j] = base_mat[:, BASE_FREQS.index(125.0)]
            continue
        if abs(ft - 160.0) < 1e-9 or abs(ft - 200.0) < 1e-9:
            v1 = base_mat[:, BASE_FREQS.index(125.0)]
            v2 = base_mat[:, BASE_FREQS.index(250.0)]
            synth[:, j] = _log_interp(v1, v2, 125.0, 250.0, ft)
            continue
        if ft >= 5000.0 - 1e-9:  # 5000 或更大都贴 4000
            synth[:, j] = base_mat[:, BASE_FREQS.index(4000.0)]
            continue

        # 一般规则：在相邻基础频点之间 log(f) 插值
        f1, f2 = _nearest_base_pair(ft)
        if f1 == f2:
            synth[:, j] = base_mat[:, BASE_FREQS.index(f1)]
        else:
            v1 = base_mat[:, BASE_FREQS.index(f1)]
            v2 = base_mat[:, BASE_FREQS.index(f2)]
            synth[:, j] = _log_interp(v1, v2, f1, f2, ft)

    return synth


# ========== 误差指标 ==========
def _rmse(a, b, axis=None, eps=1e-12):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.sqrt(np.mean((a - b) ** 2 + eps, axis=axis))


def _mae(a, b, axis=None):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.mean(np.abs(a - b), axis=axis)


# ========== 合成值 vs 真实：打印 RMSE & MAE ==========
def compare_and_print(csv_path, target_freqs, tag="TRAIN"):
    """
    - 基于基础频点生成 target_freqs 的“计算值”
    - 在 CSV 中寻找同频点“真实列”（列名以频点数字结尾）
    - 对齐能匹配到的列，计算逐列 RMSE/MAE 与总体 RMSE/MAE，打印结果
    """
    if not csv_path or not os.path.exists(csv_path):
        print(f"[{tag}] 路径不存在，跳过：{csv_path}")
        return

    df = pd.read_csv(csv_path)

    # 1) 计算“计算值”
    synth_all = _synthesize_from_bases(df, target_freqs)  # (N, M)

    # 2) 找“真实列”
    freq2col = _build_freq_to_col(df)
    real_cols, real_freqs, keep_idx = [], [], []
    for j, ft in enumerate(target_freqs):
        if ft in freq2col:
            real_cols.append(freq2col[ft])
            real_freqs.append(ft)
            keep_idx.append(j)
        else:
            print(f"[{tag}] 提示：CSV 未找到 {ft:g}Hz 的真实列，已跳过该频点。")

    if not keep_idx:
        print(f"[{tag}] 未匹配到任何目标频点的真实列，无法计算误差。")
        return

    synth = synth_all[:, keep_idx]
    real = df.iloc[:, real_cols].to_numpy(np.float64)

    # 误差指标
    col_rmses = _rmse(synth, real, axis=0)
    overall_rmse = _rmse(synth, real)

    col_maes = _mae(synth, real, axis=0)
    overall_mae = _mae(synth, real)

    headers = [f"{int(f) if f.is_integer() else f:g}Hz" for f in real_freqs]
    print(f"\n[{tag}] 计算 vs 真实 @ 目标频点  -> 逐列 RMSE & MAE 与总体误差")
    print("频点：")
    print(" | ".join([f"{h:>10s}" for h in headers]))

    print("列RMSE：")
    print(" | ".join([f"{v:>10.6f}" for v in col_rmses.tolist()]))
    print(f"总体RMSE：{overall_rmse:.6f}")

    print("列MAE ：")
    print(" | ".join([f"{v:>10.6f}" for v in col_maes.tolist()]))
    print(f"总体MAE ：{overall_mae:.6f}\n")


# ========== （可选）CSV 体检 ==========
def audit_csv(csv_path, target_freqs, tag="AUDIT"):
    if not csv_path or not os.path.exists(csv_path):
        print(f"[{tag}] 路径不存在：{csv_path}")
        return
    df = pd.read_csv(csv_path)
    freq2col = _build_freq_to_col(df)
    bases_missing = [f for f in BASE_FREQS if f not in freq2col]
    targets_missing = [f for f in target_freqs if f not in freq2col]
    print(f"\n[{tag}] 文件：{csv_path}")
    print(f"  行/列：{df.shape[0]} / {df.shape[1]}")
    print(f"  基础频点：{'齐全' if not bases_missing else '缺失 ' + str(bases_missing)}")
    if targets_missing:
        print(f"  缺少目标频点真实列（这些频点无法对比误差）：{targets_missing}")


# ========== 模型加载与评估 ==========
def _safe_import_tf():
    try:
        import tensorflow as tf  # noqa
        from tensorflow.keras.models import load_model  # noqa
        return True
    except Exception as e:
        print("[MODEL] 导入 TensorFlow 失败：", e)
        return False


def _find_latest_keras(save_dir):
    if not os.path.isdir(save_dir):
        return None
    cands = [os.path.join(save_dir, f) for f in os.listdir(save_dir) if f.endswith(".keras")]
    if not cands:
        return None
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return cands[0]


def load_trained_model():
    """
    优先加载 FULL_MODEL (.keras)；若不存在则尝试目录里最新的 .keras。
    仅有 h5 权重而没有网络结构（.json/.py 或 .keras）时无法单独装载。
    """
    if not _safe_import_tf():
        raise RuntimeError("TensorFlow/Keras 未安装或导入失败。请先安装 tensorflow。")
    from tensorflow.keras.models import load_model  # type: ignore

    model_path = None
    if os.path.exists(FULL_MODEL):
        model_path = FULL_MODEL
    else:
        alt = _find_latest_keras(SAVE_DIR)
        if alt:
            model_path = alt

    if not model_path:
        raise FileNotFoundError(
            f"未找到可加载的 .keras 模型。请确认存在：\n"
            f" - {FULL_MODEL}\n"
            f"或目录下有任意 .keras 文件：{SAVE_DIR}\n"
            f"（仅有权重 {BEST_WTS} 而无结构文件时无法直接加载）"
        )
    print(f"[MODEL] 正在加载模型：{model_path}")
    model = load_model(model_path, compile=False)
    try:
        model.compile()
    except Exception:
        pass
    return model


def _split_xy_by_targets(df: pd.DataFrame, target_freqs, feature_freqs):
    """
    y：按 target_freqs 顺序在 CSV 中寻找真实列（缺的会被跳过）
    X：明确使用 feature_freqs（例如 6 个基础频点）对应的列，保证与训练时一致
    返回：X(np.float64), y(np.float64), y_freqs_in_csv(list[float]), feature_names(list[str])
    """
    # y：只取 CSV 里真实存在的目标频点列，并保持 target_freqs 的顺序
    freq2col = _build_freq_to_col(df)
    y_cols, y_freqs = [], []
    for f in target_freqs:
        if f in freq2col:
            y_cols.append(freq2col[f])
            y_freqs.append(f)
    if not y_cols:
        raise ValueError("该 CSV 中找不到任何目标频点的真实列，无法构造 y。")
    y = df.iloc[:, y_cols].to_numpy(dtype=np.float64)

    # X：用固定频点列（如 6 个基础频点）
    X, used_feature_freqs = _get_feature_matrix_by_freqs(df, feature_freqs)
    feature_names = [f"{int(f) if f.is_integer() else f:g}Hz" for f in used_feature_freqs]
    return X, y, y_freqs, feature_names


def eval_model_on_csv(csv_path, target_freqs, tag="EVAL", batch_size=1024):
    """
    用已训练模型在 csv_path 上评估：
      - X 使用 FEATURE_FREQS（如 125/250/500/1000/2000/4000）
      - y 使用 CSV 中存在的目标频点真实列
      - 模型输出顺序应与 target_freqs 对齐（12 维）
    """
    if not csv_path or not os.path.exists(csv_path):
        print(f"[{tag}] 已跳过：文件不存在：{csv_path}")
        return

    df = pd.read_csv(csv_path)
    X, y_true, y_freqs_in_csv, feature_names = _split_xy_by_targets(df, target_freqs, FEATURE_FREQS)

    # 加载模型
    model = load_trained_model()

    # 维度校验（给出友好提示）
    try:
        exp_in = model.input_shape[-1]
        if X.shape[1] != exp_in:
            print(f"[{tag}] 警告：X 特征维度({X.shape[1]})与模型期望({exp_in})不一致。"
                  f"当前特征列（按频点）：{feature_names}")
    except Exception:
        pass

    # 预测
    y_pred_full = model.predict(X, batch_size=batch_size, verbose=0)
    y_pred_full = np.asarray(y_pred_full)
    if y_pred_full.ndim == 1:
        y_pred_full = y_pred_full.reshape(-1, 1)

    # 对齐到 CSV 中真实存在的目标频点列
    keep_indices = [TARGET_FREQS.index(f) for f in y_freqs_in_csv]
    if y_pred_full.shape[1] < (max(keep_indices) + 1):
        raise ValueError(f"[{tag}] 模型输出维度({y_pred_full.shape[1]})小于所需索引({max(keep_indices)})；"
                         f"请确认模型的输出维度与 TARGET_FREQS 一致。")
    y_pred = y_pred_full[:, keep_indices]

    # 误差指标：RMSE & MAE
    col_rmses = _rmse(y_pred, y_true, axis=0)
    overall_rmse = _rmse(y_pred, y_true)

    col_maes = _mae(y_pred, y_true, axis=0)
    overall_mae = _mae(y_pred, y_true)

    headers = [f"{int(f) if f.is_integer() else f:g}Hz" for f in y_freqs_in_csv]
    print(f"\n[{tag}] 模型预测 vs 真实  -> 逐列 RMSE & MAE 与总体误差")
    print("频点：")
    print(" | ".join([f"{h:>10s}" for h in headers]))

    print("列RMSE：")
    print(" | ".join([f"{v:>10.6f}" for v in col_rmses.tolist()]))
    print(f"总体RMSE：{overall_rmse:.6f}")

    print("列MAE ：")
    print(" | ".join([f"{v:>10.6f}" for v in col_maes.tolist()]))
    print(f"总体MAE ：{overall_mae:.6f}\n")

    return {
        "tag": tag,
        "freqs": y_freqs_in_csv,
        "col_rmses": col_rmses,
        "overall_rmse": overall_rmse,
        "col_maes": col_maes,
        "overall_mae": overall_mae,
        "n_samples": len(df)
    }


# ========== 统一的调用封装 ==========
def _try_compare(path_var_name, path_value, tag):
    try:
        if not path_value:
            print(f"[{tag}] 已跳过：{path_var_name} 未设置或为空。")
            return
        if not os.path.exists(path_value):
            print(f"[{tag}] 已跳过：{path_var_name} 指向的文件不存在：{path_value}")
            return
        # 可选：快速体检
        audit_csv(path_value, TARGET_FREQS, tag=f"{tag}-AUDIT")
        # 合成值 vs 真实
        compare_and_print(path_value, TARGET_FREQS, tag=tag)
    except Exception as e:
        print(f"[{tag}] 对比失败：", e)


def _try_eval(path_var_name, path_value, tag):
    try:
        if not path_value:
            print(f"[{tag}] 已跳过模型评估：{path_var_name} 未设置或为空。")
            return
        if not os.path.exists(path_value):
            print(f"[{tag}] 已跳过模型评估：{path_var_name} 文件不存在：{path_value}")
            return
        eval_model_on_csv(path_value, TARGET_FREQS, tag=f"{tag}-MODEL")
    except Exception as e:
        print(f"[{tag}] 模型评估失败：", e)


# ========== 主流程：逐个数据集运行 ==========
if __name__ == "__main__":
    # —— TRAIN —— #
    _try_compare("TRAIN_CSV_PATH", TRAIN_CSV_PATH, "TRAIN")
    _try_eval("TRAIN_CSV_PATH", TRAIN_CSV_PATH, "TRAIN")

    # —— VAL —— #
    _try_compare("VAL_CSV_PATH", VAL_CSV_PATH, "VAL")
    _try_eval("VAL_CSV_PATH", VAL_CSV_PATH, "VAL")

    # —— TEST —— #
    _try_compare("TEST_CSV_PATH", TEST_CSV_PATH, "TEST")
    _try_eval("TEST_CSV_PATH", TEST_CSV_PATH, "TEST")
