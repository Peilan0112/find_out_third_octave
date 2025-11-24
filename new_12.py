# -*- coding: utf-8 -*-
"""
train_mixer6heads_12out.py
- 共享干路 + 6 个 head（每个输出 2 维） -> 12 维输出
- 输入：CSV 第 10–15 列（iloc[:, 9:15]）
- 输出：CSV 指定 12 列（iloc 索引：[18,20,21,23,24,26,27,29,30,32,33,35]）
- 假设：X 已标准化；Y ∈ [0,1]
- 学习率：Warmup 3 epoch 到 8e-4，之后余弦衰减到 2e-5（共 80 epoch）
- 日志：每个 epoch 一行（loss / rmse / val_loss / val_rmse / lr）
"""
data_layer=True
# ========== (1) 日志静音（在 import TF 之前） ==========
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
# 如需更干净可关 oneDNN（可能稍慢一点）：
# os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import re
import logging, warnings
import numpy as np
import pandas as pd
import tensorflow as tf

tf.get_logger().setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

# ========== (2) 统一 float32 ==========
tf.keras.backend.set_floatx('float32')

# ========== (3) 可选：GPU mixed precision & XLA（CPU 不建议混合精度）==========
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        from tensorflow.keras import mixed_precision
        mixed_precision.set_global_policy('mixed_float16')
        tf.config.optimizer.set_jit(True)
        print(">> Using GPU mixed precision + XLA.")
    except Exception as e:
        print(">> Mixed precision/XLA not enabled:", e)
else:
    print(">> No GPU detected. Using float32 on CPU.")
    try:
        tf.config.optimizer.set_jit(True)
    except Exception:
        pass

# ========== (4) 配置 ==========
if data_layer:
    TRAIN_CSV_PATH = r"C:\Users\Administrator\Documents\porous_air_200000_22_test_0.4.csv"
    VAL_CSV_PATH   = r"C:\Users\Administrator\Documents\porous_air_50000_22_test_0.4.csv"  # 没有就留空 ""
    SAVE_DIR       = r".\models\mixer6heads_test_0.4"
else:
    TRAIN_CSV_PATH = r"C:\Users\Administrator\Documents\porous_air_200000_22.csv"
    VAL_CSV_PATH   = r"C:\Users\Administrator\Documents\porous_air_50000_22.csv"  # 没有就留空 ""
    SAVE_DIR       = r".\models\mixer6heads"

BATCH_SIZE = 128
EPOCHS     = 80            # 80个epoch
SEED       = 42

# 目标 Y 列（pandas 的 0-based iloc 索引）——共 12 列
Y_COLS = [17,19, 20,22, 23, 25, 26, 28, 29, 31, 32,  34]

HEADS = 6          # 6 组
K_PER_HEAD = 2     # 每组2维 -> 总 12

# ========== (5) 数据读取 ==========
def load_xy_from_csv(csv_path, y_cols):
    """
    X: 第 10–15 列 -> iloc[:, 9:15]  (N, 6)
    Y: 指定的 y_cols（长度应为 12），假定已在 [0,1]
    """
    df = pd.read_csv(csv_path)

    # 输入 X
    X = df.iloc[:, 9:15].to_numpy(dtype=np.float32)

    # 安全检查 & 取 Y
    max_col = df.shape[1] - 1
    for c in y_cols:
        if not (0 <= c <= max_col):
            raise IndexError(f"列索引 {c} 越界（最大 {max_col}），请检查 CSV 列数。")
    if len(y_cols) != HEADS * K_PER_HEAD:
        raise ValueError(f"Y_COLS 需要正好 {HEADS*K_PER_HEAD} 列，当前 {len(y_cols)} 列。")
    Y = df.iloc[:, y_cols].to_numpy(dtype=np.float32)

    # 打印选用列名尾部的频点（若能解析）
    centers_hz = []
    for c in y_cols:
        name = str(df.columns[c])
        m = re.search(r'(\d+)\s*$', name)
        centers_hz.append(float(m.group(1)) if m else np.nan)
    centers_hz = np.array(centers_hz, dtype=np.float64)

    return X, Y, centers_hz, y_cols

X_train_all, Y_train_all, centers_train, used_train_cols = load_xy_from_csv(TRAIN_CSV_PATH, Y_COLS)
print(f"Loaded TRAIN: N={X_train_all.shape[0]}, in_dim={X_train_all.shape[1]}, out_dim={Y_train_all.shape[1]}")
print("Train Y columns (iloc):", used_train_cols)
print("Train centers (Hz if parseable):", centers_train.tolist())

if VAL_CSV_PATH and os.path.exists(VAL_CSV_PATH):
    X_val, Y_val, centers_val, used_val_cols = load_xy_from_csv(VAL_CSV_PATH, Y_COLS)
    print(f"Loaded   VAL: N={X_val.shape[0]}, in_dim={X_val.shape[1]}, out_dim={Y_val.shape[1]}")
    print("Val   Y columns (iloc):", used_val_cols)
    print("Val   centers (Hz if parseable):", centers_val.tolist())
    X_train, Y_train = X_train_all, Y_train_all
else:
    # 无单独验证集时，90/10 随机划分
    rng = np.random.default_rng(SEED)
    idx = np.arange(X_train_all.shape[0]); rng.shuffle(idx)
    split = int(X_train_all.shape[0] * 0.9)
    train_idx, val_idx = idx[:split], idx[split:]
    X_train, Y_train = X_train_all[train_idx], Y_train_all[train_idx]
    X_val,   Y_val   = X_train_all[val_idx], Y_train_all[val_idx]
    centers_val = centers_train
    print(f"Auto VAL split: train={X_train.shape[0]}, val={X_val.shape[0]}")

print("Global floatx:", tf.keras.backend.floatx(),
      " | X_train dtype:", X_train.dtype, " | Y_train dtype:", Y_train.dtype)

# tf.data 管道
def make_dataset(Xa, Ya, batch, training=True):
    ds = tf.data.Dataset.from_tensor_slices((Xa, Ya))
    if training:
        buf = Xa.shape[0]
        ds = ds.cache().shuffle(buffer_size=buf, seed=SEED, reshuffle_each_iteration=True)
    else:
        ds = ds.cache()
    ds = ds.batch(batch).prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = make_dataset(X_train, Y_train, BATCH_SIZE, training=True)
val_ds   = make_dataset(X_val,   Y_val,   BATCH_SIZE, training=False)

# ========== (6) 模型：共享干路(128) + 6 heads(32->8->2)，输出 sigmoid ∈[0,1] ==========
def build_mixer_heads_model(
    input_dim=6,
    trunk_dims=(128,),     # 单元素 tuple 必须写 (128,)
    head_hidden=(64, 8),
    k_per_head=K_PER_HEAD, # 每个 head 输出 2
    activation="gelu",
    dropout_rate=0.10
):
    # 容错：若传的是 int，自动转成 1-tuple
    if isinstance(trunk_dims, int):
        trunk_dims = (trunk_dims,)
    if isinstance(head_hidden, int):
        head_hidden = (head_hidden,)

    inp = tf.keras.Input(shape=(input_dim,), name="x6")

    # 共享干路
    h = inp
    for i, u in enumerate(trunk_dims):
        h = tf.keras.layers.Dense(u, activation=activation, name=f"trunk_dense{i+1}")(h)
        h = tf.keras.layers.LayerNormalization(name=f"trunk_ln{i+1}")(h)
        if dropout_rate and dropout_rate > 0:
            h = tf.keras.layers.Dropout(dropout_rate, name=f"trunk_do{i+1}")(h)

    # 6 个 head（每个输出 k_per_head=2）
    outs = []
    for i in range(HEADS):
        hi = h
        for j, u in enumerate(head_hidden):
            hi = tf.keras.layers.Dense(u, activation=activation, name=f"h{i}_dense{j+1}")(hi)
            hi = tf.keras.layers.LayerNormalization(name=f"h{i}_ln{j+1}")(hi)
        oi = tf.keras.layers.Dense(k_per_head, activation="sigmoid", name=f"h{i}_out")(hi)
        outs.append(oi)

    y = tf.keras.layers.Concatenate(name="concat_out")(outs)  # (None, HEADS * k_per_head) = (None, 12)
    model = tf.keras.Model(inp, y, name="mixer_6heads_12out")

    # 若启用混合精度，强制输出为 float32，避免后处理的精度损失
    try:
        if tf.keras.mixed_precision.global_policy().compute_dtype == 'float16':
            y = tf.keras.layers.Activation('linear', dtype='float32', name="cast_out")(y)
            model = tf.keras.Model(inp, y, name="mixer_6heads_12out_fp32out")
    except Exception:
        pass
    return model

model = build_mixer_heads_model()

# —— 简洁 summary（不打印长表）——
def print_model_brief(m):
    try:
        in_shape = m.input_shape
    except Exception:
        in_shape = [tuple(s) for s in m.inputs[0].shape]
    try:
        out_shape = m.output_shape
    except Exception:
        out_shape = [tuple(s) for s in m.outputs[0].shape]
    print(f"Model: {m.name}")
    print(f"Inputs:  {in_shape}")
    print(f"Outputs: {out_shape}")
    print(f"Layers:  {len(m.layers)}  |  Params: {m.count_params():,}")

print_model_brief(model)

# ========== (7) 可序列化学习率：Warmup(3) + 余弦衰减（总80 epoch） ==========
@tf.keras.utils.register_keras_serializable(package="Custom")
class WarmupCosine(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, base_lr, min_lr, steps_per_epoch, warmup_epochs=3, total_epochs=80):
        super().__init__()
        self.base_lr_val = float(base_lr)
        self.min_lr_val = float(min_lr)
        self.steps_per_epoch_val = int(steps_per_epoch)
        self.warmup_epochs_val = int(warmup_epochs)
        self.total_epochs_val = int(total_epochs)
        self.base_lr = tf.constant(self.base_lr_val, dtype=tf.float32)
        self.min_lr  = tf.constant(self.min_lr_val,  dtype=tf.float32)
        self.warmup_steps = tf.constant(self.warmup_epochs_val * self.steps_per_epoch_val, dtype=tf.float32)
        self.total_steps  = tf.constant(self.total_epochs_val * self.steps_per_epoch_val, dtype=tf.float32)
        self.pi = tf.constant(np.pi, tf.float32)

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        return tf.where(
            step < self.warmup_steps,
            self.base_lr * (step / tf.maximum(1.0, self.warmup_steps)),
            self.min_lr + 0.5 * (self.base_lr - self.min_lr) *
            (1 + tf.cos(self.pi * (step - self.warmup_steps) /
                        tf.maximum(1.0, self.total_steps - self.warmup_steps)))
        )

    def get_config(self):
        return {
            "base_lr": self.base_lr_val,
            "min_lr": self.min_lr_val,
            "steps_per_epoch": self.steps_per_epoch_val,
            "warmup_epochs": self.warmup_epochs_val,
            "total_epochs": self.total_epochs_val,
        }

steps_per_epoch = int(np.ceil(X_train.shape[0] / BATCH_SIZE))
lr_schedule = WarmupCosine(
    base_lr=8e-4,    # 峰值 8e-4
    min_lr=2e-5,     # 最低 2e-5
    steps_per_epoch=steps_per_epoch,
    warmup_epochs=3, # 3
    total_epochs=EPOCHS
)

# AdamW + 轻权重衰减
optimizer = tf.keras.optimizers.AdamW(
    learning_rate=lr_schedule,
    weight_decay=1e-4,
    clipnorm=1.0
)

# ========== (8) 编译 ==========
model.compile(
    optimizer=optimizer,
    loss=tf.keras.losses.MeanSquaredError(),
    metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse")]
)

# ========== (9) 回调 ==========
os.makedirs(SAVE_DIR, exist_ok=True)
ckpt_path    = os.path.join(SAVE_DIR, "best.weights.h5")
log_csv_path = os.path.join(SAVE_DIR, "train_log.csv")

class PrintMetrics(tf.keras.callbacks.Callback):
    def __init__(self, steps_per_epoch, lr_schedule_or_value):
        super().__init__()
        self.steps_per_epoch = steps_per_epoch
        self.lr_sched = lr_schedule_or_value

    def _current_lr(self, epoch):
        try:
            if hasattr(self.lr_sched, "__call__"):
                step = (epoch + 1) * self.steps_per_epoch
                return float(self.lr_sched(step).numpy())
        except Exception:
            pass
        try:
            return float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        except Exception:
            return float(self.model.optimizer.learning_rate)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        loss     = logs.get("loss", float("nan"))
        rmse     = logs.get("rmse", float("nan"))
        val_loss = logs.get("val_loss", float("nan"))
        val_rmse = logs.get("val_rmse", float("nan"))
        cur_lr   = self._current_lr(epoch)
        total_ep = self.params.get('epochs', '?')
        print(f"\nEpoch {epoch+1:02d}/{total_ep}: "
              f"loss={loss:.6f}  rmse={rmse:.6f}  "
              f"val_loss={val_loss:.6f}  val_rmse={val_rmse:.6f}  lr={cur_lr:.6f}")

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=ckpt_path, save_weights_only=True,
        monitor="val_loss", mode="min", save_best_only=True, verbose=1
    ),
    tf.keras.callbacks.CSVLogger(log_csv_path, append=False),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True, verbose=1
    ),
    PrintMetrics(steps_per_epoch=steps_per_epoch, lr_schedule_or_value=lr_schedule),
]

# ========== (10) 训练 ==========
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    verbose=0,
    callbacks=callbacks
)

# ========== (11) 保存模型（不保存优化器状态） ==========
full_model_path = os.path.join(SAVE_DIR, "mixer6heads_12out_model.keras")
model.save(full_model_path, include_optimizer=False)
print("Saved model to:", full_model_path)
print("Best weights saved to:", ckpt_path)
print("Train log:", log_csv_path)

# ========== (12) 快速自检 ==========
y_pred = model.predict(X_val[:2], verbose=0)
print("Pred shape:", y_pred.shape)  # (2, 12)
print("pred[0][:12]:", np.round(y_pred[0][:12], 4).tolist())
print("true[0][:12]:", np.round(Y_val[0][:12], 4).tolist())

