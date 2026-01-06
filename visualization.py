
import os
import numpy as np
import matplotlib.pyplot as plt

run_dir = r"C:\Users\Qian\Documents\Python\TimeFilter\results\long_term_forecast_ETTh1_96_720_TimeFilter_ETTh1_ftM_sl96_ll48_pl720_dm128_nh4_el2_dl1_df128_fc3_ebtimeF_dtTrue_Exp_0"

npy_files = [f for f in os.listdir(run_dir) if f.endswith(".npy")]
print("npy files:", npy_files)

arrays = {}
for f in npy_files:
    p = os.path.join(run_dir, f)
    arr = np.load(p, allow_pickle=True)
    arrays[f] = arr
    try:
        shape = arr.shape
    except Exception:
        shape = "N/A"
    print(f"{f}: type={type(arr)}, shape={shape}")

# 尝试按文件名猜测 pred/true
pred_key = next((k for k in arrays if "pred" in k.lower()), None)
true_key = next((k for k in arrays if "true" in k.lower() or "trues" in k.lower()), None)

if pred_key is None or true_key is None:
    raise RuntimeError("未在文件名中找到 pred/true。请把 npy 文件名列表发我，我帮你匹配。")

pred = arrays[pred_key]
true = arrays[true_key]

# 常见形状：(batch, pred_len, channels) 或 (batch, pred_len) 或 (pred_len, channels)
pred = np.array(pred)
true = np.array(true)

# 选择第0个样本、第0个变量进行可视化（你可以改 sample_idx/var_idx）
sample_idx, var_idx = 0, 0
if pred.ndim == 3:
    y_pred = pred[sample_idx, :, var_idx]
    y_true = true[sample_idx, :, var_idx]
elif pred.ndim == 2:
    y_pred = pred[sample_idx, :]
    y_true = true[sample_idx, :]
elif pred.ndim == 1:
    y_pred = pred
    y_true = true
else:
    raise RuntimeError(f"不支持的 pred 维度: {pred.ndim}")

plt.figure()
plt.plot(y_true, label="true")
plt.plot(y_pred, label="pred")
plt.title(f"ETTh1 forecast (sample={sample_idx}, var={var_idx})")
plt.legend()
plt.show()
