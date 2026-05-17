import numpy as np
import matplotlib.pyplot as plt

# ======================
# 1. 加载数据
# ======================
npz_path = "/home/chen/oect_conv/response/weizmann_train_diff.npz"
data = np.load(npz_path)

X = data["data"]   # shape: (N, T, 128, 128, 1)
y = data["labels"] # shape: (N,)

print("X shape:", X.shape)
print("y shape:", y.shape)

# ======================
# 2. 找出 labels == 1 的所有样本
# ======================
target_label = 1
indices = np.where(y == target_label)[0]
print(f"标签为 {target_label} 的样本数:", len(indices))

# 如果没有该标签，直接退出
if len(indices) == 0:
    raise ValueError(f"没有找到标签为 {target_label} 的样本")

# ======================
# 3. 绘制这些样本的图像
#    每个样本有 T 帧，这里可以控制每个样本显示的帧数
# ======================

max_samples_to_show = len(indices)      # 你可以改成一个较小的数，比如 5
max_frames_to_show = None               # 为 None 表示显示该样本的所有帧

for sample_idx, idx in enumerate(indices[:max_samples_to_show]):
    sample = X[idx]  # shape: (T, 128, 128, 1)
    T = sample.shape[0]

    if max_frames_to_show is None:
        frames_to_show = T
    else:
        frames_to_show = min(T, max_frames_to_show)

    # 为该样本创建一个 figure，把若干帧按一行排开
    plt.figure(figsize=(2 * frames_to_show, 2))

    for t in range(frames_to_show):
        frame = sample[t, :, :, 0]  # 去掉最后一个通道维度

        plt.subplot(1, frames_to_show, t + 1)
        plt.imshow(frame, cmap="gray")
        plt.axis("off")
        plt.title(f"frame {t}")

    plt.suptitle(f"Sample #{idx}, label={target_label}")
    plt.tight_layout()
    plt.show()