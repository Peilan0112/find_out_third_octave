# -*- coding: utf-8 -*-
"""
eval_single_sample.py
- 用已训练好的 mixer_6heads 模型/权重，对自带的 1x6 输入做预测，
  与 1x18 真实值对比，输出误差和 RMSE。
"""

import os
import numpy as np
import tensorflow as tf
from matplotlib import rcParams

data_layer=False
# === 中文字体与负号 ===
rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
    "Noto Sans CJK TC", "PingFang SC", "Arial Unicode MS"
]
rcParams["axes.unicode_minus"] = False

# ========= 配置：按你的保存路径改 =========
if data_layer:
    SAVE_DIR = r".\models\mixer6heads_test_0.4"
    FULL_MODEL = os.path.join(SAVE_DIR, "mixer6heads_12out_model.keras")  # 若你保存了 .keras
    BEST_WTS = os.path.join(SAVE_DIR, "best.weights.h5")  # 若只想加载权重
else:
    SAVE_DIR   = r".\models\mixer6heads"
    FULL_MODEL = os.path.join(SAVE_DIR, "mixer6heads_12out_model.keras")   # 若你保存了 .keras
    BEST_WTS   = os.path.join(SAVE_DIR, "best.weights.h5")           # 若只想加载权重

# 选择加载方式： "full" 用 .keras；"weights" 先建模再 load_weights
LOAD_MODE = "full"   # 或者改成 "weights"

# ========= 你的待评估数据（示例占位，换成你自己的） =========
# x6: 形状 (1,6) 或 (N,6)；已按训练时的方式标准化；dtype=float32
x6 = np.array([[0.01, 0.03, 0.129, 0.368, 0.643, 0.852],[0.08, 0.26, 0.629, 0.938, 0.943, 0.882],[0.19, 0.44, 0.819, 0.938, 0.833, 0.912],
               [0.02,0.148,0.495,0.791,0.868,0.913],[0.21,0.498,0.765,0.801,0.808,0.903],[0.36,0.568,0.755,0.771,0.798,0.923]], dtype=np.float32)

# y18: 形状 (1,18) 或 (N,18)；标签在 [0,1] 内
y12 = np.array([[0,  0.02, 0.01, 0.06,
             0.08, 0.189, 0.269, 0.467,
             0.576, 0.7, 0.796,0.922],
                [0.05,  0.12, 0.17, 0.37,
                 0.48,  0.769, 0.869, 0.987,
                 0.996, 0.86, 0.806, 0.942],
                [0.15, 0.23, 0.29, 0.6,
                 0.73, 0.919, 0.969, 0.907,
                 0.766, 0.93, 0.906, 0.932],
        [0.00,  0.049,0.079,0.258,
          0.376,0.612,0.737,0.822,
          0.862,0.88, 0.906,0.938],
        [0.13,0.299,0.349,0.648,
         0.706,0.812,0.807,0.802,
        0.812,0.81,0.876,0.938],
        [0.25 ,0.459,0.449,0.668,
        0.716,0.812,0.777,0.762,
        0.762,0.83, 0.876,0.958]
                ], dtype=np.float32)

y18 = np.array([[0, 0, 0.02, 0.01, 0.03, 0.06,
         0.08, 0.119, 0.189, 0.269, 0.368, 0.467,
         0.576, 0.643, 0.7, 0.796, 0.852, 0.922],
        [0.05, 0.08, 0.12, 0.17, 0.24, 0.37,
         0.48, 0.629, 0.769, 0.869, 0.958, 0.987,
         0.996, 0.973, 0.86, 0.806, 0.902, 0.942],
        [0.15, 0.18, 0.23, 0.29, 0.42, 0.6,
         0.73, 0.819, 0.919, 0.969, 0.948, 0.907,
         0.766, 0.793, 0.93, 0.906, 0.912, 0.932],
         [0.00, 0.02, 0.049,0.079,0.118,0.258,
          0.376,0.495,0.612,0.737,0.801,0.822,
          0.862,0.868,0.88, 0.906,0.903,0.938],
        [0.13,0.2,0.299,0.349,0.508,0.648,
         0.706,0.785,0.812,0.807,0.801,0.802,
        0.812,0.818,0.81,0.876,0.903,0.938],
        [0.25 ,0.38,0.459,0.449,0.578,0.668,
        0.716,0.745,0.812,0.777,0.771,0.762,
        0.762,0.818,0.83, 0.876,0.923,0.958]
        ], dtype=np.float32)

# ========= 如果使用“只加载权重”，需要一致的建模函数 =========
def build_mixer_heads_model(
        input_dim=6,
        trunk_dims=(64, 32),      # 跟你训练时一致（小模型）
    head_hidden=(16, 8),
    k_per_head=3,
    activation="gelu",
    dropout_rate=0.10
):
    inp = tf.keras.Input(shape=(input_dim,), name="x6")
    h = inp
    # 共享干路
    for i, u in enumerate(trunk_dims):
        h = tf.keras.layers.Dense(u, activation=activation, name=f"trunk_dense{i+1}")(h)
        h = tf.keras.layers.LayerNormalization(name=f"trunk_ln{i+1}")(h)
        if dropout_rate and dropout_rate > 0:
            h = tf.keras.layers.Dropout(dropout_rate, name=f"trunk_do{i+1}")(h)
    # 6 个 head
    outs = []
    for i in range(6):
        hi = h
        for j, u in enumerate(head_hidden):
            hi = tf.keras.layers.Dense(u, activation=activation, name=f"h{i}_dense{j+1}")(hi)
            hi = tf.keras.layers.LayerNormalization(name=f"h{i}_ln{j+1}")(hi)
        oi = tf.keras.layers.Dense(k_per_head, activation="sigmoid", name=f"h{i}_out")(hi)
        outs.append(oi)
    y = tf.keras.layers.Concatenate(name="concat_out")(outs)  # (None, 18)
    model = tf.keras.Model(inp, y, name="mixer_6heads")
    return model

# ========= 加载模型 =========
if LOAD_MODE.lower() == "full":
    # 加载 .keras（训练时已保存 include_optimizer=False，无需 custom_objects）
    model = tf.keras.models.load_model(FULL_MODEL, compile=False)
else:
    # 只加载权重：需先构建相同结构
    model = build_mixer_heads_model()
    model.load_weights(BEST_WTS)

# ========= 评估函数 =========
def evaluate_arrays(model, X, Y_true=None, print_detail=True, print_all_details=False):
    """
    X: (N,6) float32
    Y_true: (N,18) float32 or None
    返回: dict，包含 pred, err, mae, rmse
    - 每个样本都会单独打印一行 RMSE（和 MAE）
    - 只对第一个样本打印详细 18 维对比；若 print_all_details=True 则对所有样本都打印详细对比
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    assert X.shape[1] == 6, f"X second dim must be 6, got {X.shape}"

    Y_pred = model.predict(X, verbose=0)  # (N,18)
    result = {"pred": Y_pred}

    if Y_true is not None:
        Y_true = np.asarray(Y_true, dtype=np.float32)
        if Y_true.ndim == 1:
            Y_true = Y_true.reshape(1, -1)
        assert Y_true.shape == Y_pred.shape, f"Y_true shape {Y_true.shape} must match pred {Y_pred.shape}"

        err  = Y_pred - Y_true                    # (N,18)
        mae  = np.mean(np.abs(err), axis=1)       # (N,)
        rmse = np.sqrt(np.mean(err**2, axis=1))   # (N,)

        result.update({"err": err, "mae": mae, "rmse": rmse})

        N = Y_pred.shape[0]
        for i in range(N):
            # 每个样本单独输出一行 RMSE（和 MAE）
            print(f"[Sample {i}] RMSE={rmse[i]:.6f}  MAE={mae[i]:.6f}")

            # 打印详细对比：默认只打印第一个样本；如需全部，设 print_all_details=True
            if print_detail and (i == 0 or print_all_details):
                print(f"  pred[{i}]:", np.round(Y_pred[i], 6).tolist())
                print(f"  true[{i}]:", np.round(Y_true[i], 6).tolist())
                print(f"  err[{i} ]:", np.round(err[i],   6).tolist())
    else:
        if print_detail:
            print("Pred shape:", Y_pred.shape)
            print("pred[0][:12]:", np.round(Y_pred[0][:12], 6).tolist())

    return result

# ========= 运行评估 =========
_ = evaluate_arrays(model, x6, y12, print_detail=True)

# ========= 绘图：将 12 个预测值与 6 个 x6 合并为 18 点并与 y18 对比 =========
import matplotlib.pyplot as plt
import numpy as np

def merge_pred_with_x6(pred12, x6):
    """
    将 12 个预测值与 6 个 x6 按指定顺序合并为 18 个点：
    p1, x1, p2, p3, x2, p4, p5, x3, p6, p7, x4, p8, p9, x5, p10, p11, x6, p12
    pred12: (12,)  ndarray
    x6:     (6,)   ndarray
    return: (18,)  ndarray
    """
    p = pred12.reshape(-1)
    x = x6.reshape(-1)
    assert p.shape[0] == 12, f"期望 12 个预测值，得到 {p.shape[0]}"
    assert x.shape[0] == 6,  f"期望 6 个 x6 值，得到 {x.shape[0]}"

    merged = [
        p[0],  x[0],
        p[1],  p[2],  x[1],
        p[3],  p[4],  x[2],
        p[5],  p[6],  x[3],
        p[7],  p[8],  x[4],
        p[9],  p[10], x[5],
        p[11]
    ]
    return np.asarray(merged, dtype=np.float32)

def plot_sample(i, x6_i, y_i, pred12_i, rmse_i=None, mae_i=None, save_dir="."):
    """
    仅在 12 个“预测点”位置计算指标（不包含 6 个 x6 插入点）：
    预测点在合并序列中的 1-based 位置：
      [1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18]
    输出并展示：模型曲线与线性插值的 RMSE12 / MAE12
    """
    import numpy as np
    import matplotlib
    import matplotlib.pyplot as plt
    import os

    # 中文/负号（若已有全局设置可删）
    matplotlib.rcParams['axes.unicode_minus'] = False
    try:
        from matplotlib import font_manager
        installed = {f.name for f in font_manager.fontManager.ttflist}
        for name in ["Source Han Sans SC", "Microsoft YaHei", "SimHei", "PingFang SC", "STHeiti", "Noto Sans CJK SC"]:
            if name in installed:
                matplotlib.rcParams['font.sans-serif'] = [name]
                break
    except Exception:
        pass

    # --- 数据 ---
    x6_i     = np.asarray(x6_i,     dtype=np.float32).reshape(-1)
    pred12_i = np.asarray(pred12_i, dtype=np.float32).reshape(-1)
    y_i      = np.asarray(y_i,      dtype=np.float32).reshape(-1)

    assert x6_i.size == 6, "x6_i 需要 6 个值"
    assert pred12_i.size == 12, "pred12_i 需要 12 个值"
    if y_i.size not in (12, 18):
        print(f"[警告] 真实标签长度={y_i.size}，预期 12 或 18，将按自身长度绘制。")

    # --- 绿色：合并18点 ---
    def merge_pred_with_x6(pred12, x6):
        p = np.asarray(pred12, dtype=np.float32).reshape(-1)
        x = np.asarray(x6,     dtype=np.float32).reshape(-1)
        merged = [
            p[0],  x[0],
            p[1],  p[2],  x[1],
            p[3],  p[4],  x[2],
            p[5],  p[6],  x[3],
            p[7],  p[8],  x[4],
            p[9],  p[10], x[5],
            p[11]
        ]
        return np.asarray(merged, dtype=np.float32)

    merged18 = merge_pred_with_x6(pred12_i, x6_i)   # (18,)
    xs_18 = np.arange(1, 19, dtype=int)

    # --- 红色：线性插值 18 点（端点= x6 首尾）---
    x6_pos = np.array([2, 5, 8, 11, 14, 17], dtype=int)
    anchor_x = np.array([1, *x6_pos, 18], dtype=int)
    anchor_y = np.array([x6_i[0], *x6_i, x6_i[-1]], dtype=np.float32)
    red18 = np.interp(xs_18, anchor_x, anchor_y)

    # --- 实测横坐标 ---
    xs_true = np.arange(1, y_i.size + 1, dtype=int)

    # --- 只在 12 个预测点位置计算指标 ---
    pred_pos_1based = np.array([1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18], dtype=int)
    pred_idx = pred_pos_1based - 1  # 0-based

    if y_i.size == 18:
        y_for_metrics = y_i[pred_idx]
    else:  # y_i.size == 12
        # 认为实测的这 12 点对应上述 12 个预测点
        y_for_metrics = y_i

    green_for_metrics = merged18[pred_idx]
    red_for_metrics   = red18[pred_idx]

    # 指标（仅 12 个预测点）
    rmse_ml = float(np.sqrt(np.mean((green_for_metrics - y_for_metrics) ** 2)))
    mae_ml  = float(np.mean(np.abs(green_for_metrics - y_for_metrics)))
    rmse_li = float(np.sqrt(np.mean((red_for_metrics   - y_for_metrics) ** 2)))
    mae_li  = float(np.mean(np.abs(red_for_metrics   - y_for_metrics)))

    # --- 作图 ---
    plt.figure(figsize=(8, 6))

    # 蓝色：实测
    plt.plot(xs_true, y_i, linestyle='-', linewidth=3, label='实测', color='blue')

    # 绿色：合并（指标为 12 预测点）
    green_label = f"模拟 | RMSE={rmse_ml:.6f}  MAE={mae_ml:.6f}"
    plt.plot(xs_18, merged18, linestyle='-', linewidth=3, label=green_label, color='green')

    # 红色：线性插值（整条 18 点 + 锚点圆点；指标为 12 预测点）
    red_label = f"线性插值 | RMSE={rmse_li:.6f}  MAE={mae_li:.6f}"
    plt.plot(xs_18, red18, linestyle='--', linewidth=2.5, label=red_label, color='red')
    plt.plot(x6_pos, x6_i, linestyle='None', marker='o', markersize=8, color='red')

    # 标题
    air_gap = [
        "9mm PET多孔材料（无空气层）吸声系数对比",
        "9mm PET多孔材料（50 mm厚空气层）吸声系数对比",
        "9mm PET多孔材料（100 mm厚空气层）吸声系数对比",
        "18mm PET多孔材料（无空气层）吸声系数对比",
        "18mm PET多孔材料（50 mm厚空气层）吸声系数对比",
        "18mm PET多孔材料（100 mm厚空气层）吸声系数对比",
    ]
    plt.title(f"{air_gap[i]} ", fontsize=15)

    # X 轴：1/3 倍频带 100–5000 Hz
    freq_labels = [
        "100", "125", "160", "200", "250", "315",
        "400", "500", "630", "800", "1000", "1250",
        "1600", "2000", "2500", "3150", "4000", "5000",
    ]
    plt.xlim(1, 18)
    plt.xticks(np.arange(1, 19), labels=freq_labels, rotation=0)
    plt.xlabel("1/3倍频带中心频率 / Hz", fontsize=12)

    plt.ylabel("吸声系数", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best')

    out_path = os.path.join(save_dir, f"sample_{i}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.show()
    plt.close()
    print(f"[保存] {out_path}")
def extract_pred12_from_result(result):
    """
    从 evaluate_arrays 的返回结果中提取每个样本的 12 维预测值。
    - 若模型本身直接输出 12 维：直接返回。
    - 若输出 18 维：此处无法确定应当选取哪 12 维（你的任务描述要求 12 维），因此抛错提示。
      如你的模型输出 18 维且你清楚 12 维的选择/映射规则，请在此处改成所需的下标映射。
    """
    Y_pred = result["pred"]
    N, D = Y_pred.shape
    if D == 12:
        return Y_pred
    elif D == 18:
        raise ValueError(
            "当前模型预测为 18 维，但绘图需要 12 维预测值。\n"
            "请在 extract_pred12_from_result 中加入你期望的 18→12 的下标选择/映射规则，"
            "或改用 12 维模型。"
        )
    else:
        raise ValueError(f"未预期的预测维度：{D}，期望 12 或 18。")

# ========= 运行评估（已在上文运行）并绘图 =========
# 已有：_ = evaluate_arrays(model, x6, y18, print_detail=True)
# 这里从 evaluate_arrays 的返回值重新获取一遍（若你前面用 _ 接收了返回值就复用 _）
res = evaluate_arrays(model, x6, y12, print_detail=True)

Y_pred = res["pred"]                    # (N, 12) 期望
N = Y_pred.shape[0]

# 取出 12 维预测（如预测为 18 维，请在函数内按需要裁剪/映射到 12 维）
pred12_all = extract_pred12_from_result(res)  # (N, 12)

# 误差指标（若提供了 y18）
mae_all  = res.get("mae",  None)
rmse_all = res.get("rmse", None)

# 逐样本绘图：每个样本一张图
for i in range(N):
    # 第 i 个样本的 x6、y18、pred12
    x6_i     = x6[i]
    y18_i    = y18[i]
    pred12_i = pred12_all[i]

    rmse_i = rmse_all[i] if rmse_all is not None else None
    mae_i  = mae_all[i]  if mae_all  is not None else None

    plot_sample(i, x6_i, y18_i, pred12_i, rmse_i=rmse_i, mae_i=mae_i, save_dir=".")

