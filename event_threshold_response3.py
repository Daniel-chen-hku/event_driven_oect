import cv2
import os
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

V = 1.0
threshold_norm = 0
lif_threshold = 0.99

def compute_J_ph_on(prev_frame, frame, V=1.0):
    # prev_frame, frame in [0,1], float32
    delta_P = np.abs(frame - prev_frame)
    P_bg = prev_frame
    J = 4.96e-5 * (delta_P ** 0.28) * np.exp(-7.2 * V) * np.exp(-1.8 * P_bg)
    return J

def rate_encoding(J, lif_threshold):
    """
    对输入 J 应用 rate encoding:
    - 每个像素的值变成其整除 lif_threshold 的部分。
    - 保证输出仍在归一化范围内。
    """
    if lif_threshold <= 0:
        raise ValueError("LIF threshold must be positive")
    encoded = np.floor(J / lif_threshold).astype(np.float32)
    return encoded

def collect_percentiles_for_normalization(dataset_path, num_frames=10, sample_videos_per_class=3,
                                          start_frames=[1, 6, 11, 16],
                                          q_low=5.0, q_high=99.0, max_pixels=5_000_000):
    """
    预采样若干视频，收集 J_ph_on 的分位数，用于稳健归一化。
    返回 (p_low, p_high)
    """
    rng = np.random.default_rng(42)
    class_names = sorted([d for d in os.listdir(dataset_path)
                          if os.path.isdir(os.path.join(dataset_path, d))])
    samples = []

    for action in class_names:
        action_dir = os.path.join(dataset_path, action)
        video_files = [f for f in os.listdir(action_dir)
                       if os.path.isfile(os.path.join(action_dir, f))]
        if not video_files:
            continue
        pick = min(sample_videos_per_class, len(video_files))
        chosen = list(video_files)
        rng.shuffle(chosen)
        chosen = chosen[:pick]

        for vf in chosen:
            video_path = os.path.join(action_dir, vf)
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                continue
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames < max(start_frames) + num_frames:
                cap.release()
                continue
            for sf in start_frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, sf)
                prev = None
                ok = True
                for i in range(num_frames):
                    ret, frame = cap.read()
                    if not ret:
                        ok = False
                        break
                    frame = cv2.resize(frame, (128, 128))
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                    if prev is not None:
                        J = compute_J_ph_on(prev, frame, V=V)
                        # 采样一部分像素，避免内存过大
                        flat = J.ravel()
                        if flat.size > 4096:
                            idx = rng.choice(flat.size, size=4096, replace=False)
                            flat = flat[idx]
                        samples.append(flat)
                    prev = frame
                if not ok:
                    break
            cap.release()

    if not samples:
        # 兜底，避免崩溃
        return 0.0, 1.0

    vals = np.concatenate(samples, axis=0)
    # 限制最多像素数量，避免占内存
    if vals.size > max_pixels:
        vals = rng.choice(vals, size=max_pixels, replace=False)

    p_low = np.percentile(vals, q_low)
    p_high = np.percentile(vals, q_high)
    # 防止退化
    if p_high <= p_low:
        p_low, p_high = float(vals.min()), float(vals.max() if vals.max() > vals.min() else vals.min() + 1e-12)
    return float(p_low), float(p_high)

def normalize_J(J, norm_params, mode="quantile"):
    """
    将物理量 J 归一化到[0,1]（或近似范围），返回 J_norm。
    mode 支持:
      - "quantile": 使用 (p_low, p_high) 的分位数归一化+截断
      - "minmax": 使用 (min_v, max_v) 线性归一化+截断
      - "log": 使用 (scale,) 做 log1p(J * scale) / c 的压缩
    """
    if mode == "quantile":
        p_low, p_high = norm_params["p_low"], norm_params["p_high"]
        Jc = np.clip(J, p_low, p_high)
        Jn = (Jc - p_low) / (p_high - p_low + 1e-12)
        return Jn
    elif mode == "minmax":
        min_v, max_v = norm_params["min_v"], norm_params["max_v"]
        Jc = np.clip(J, min_v, max_v)
        return (Jc - min_v) / (max_v - min_v + 1e-12)
    elif mode == "log":
        scale = norm_params.get("scale", 1.0)  # 放大再取log，默认1
        # 将J中负值（理论上不应有）置零
        Jp = np.maximum(J, 0.0)
        # c控制最大值处的归一化范围；例如 c=log1p(scale * p_high)
        c = norm_params.get("c", 1.0)
        return np.log1p(Jp * scale) / (c + 1e-12)
    else:
        raise ValueError("Unsupported normalization mode")

def extract_frames_with_diff_normalized(video_path, num_frames=10, start_frames=[1,6,11,16],
                                        V=1.0, norm_mode="quantile", norm_params=None,
                                        threshold_norm=0.5, lif_threshold=0.05):
    """
    先计算 J_ph_on（物理量），再按 norm_mode+norm_params 归一化到 [0,1]，最后与 threshold_norm 比较置零。
    返回:
        samples: 阈值后的 J_norm，形状 (segments, T, H, W, 1)
        counts: (pre_nonzero, post_nonzero) 这里指的是归一化前后的“非零统计”：
            - pre_nonzero: 归一化前 J 的非零像素数
            - post_nonzero: 阈值后 J_norm 的非零像素数
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"警告: 无法打开视频 {video_path}")
        return None, (0, 0)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < max(start_frames) + num_frames:
        print(f"警告: 视频 {video_path} 帧数不足，跳过")
        cap.release()
        return None, (0, 0)

    all_samples = []
    total_pre_nonzero = 0
    total_post_nonzero = 0

    for sf in start_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, sf)
        prev = None
        seg = []
        valid = True

        for i in range(num_frames):
            ret, frame = cap.read()
            if not ret:
                valid = False
                break
            frame = cv2.resize(frame, (128, 128))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

            if prev is not None:
                J = compute_J_ph_on(prev, frame, V=V)

                # 统计“归一化前”的非零
                total_pre_nonzero += np.count_nonzero(J)

                # 归一化到[0,1]
                Jn = normalize_J(J, norm_params, mode=norm_mode)

                # 与阈值比较置零（在归一化域进行）
                mask = Jn < threshold_norm
                Jn = Jn.copy()
                Jn[mask] = 0.0

                total_post_nonzero += np.count_nonzero(Jn)

                # 应用 rate encoding
                J_encoded = rate_encoding(Jn, lif_threshold)

                seg.append(J_encoded[..., np.newaxis])
            prev = frame

        if valid and len(seg) == num_frames - 1:
            all_samples.append(seg)

    cap.release()
    if not all_samples:
        return None, (total_pre_nonzero, total_post_nonzero)

    return all_samples, (total_pre_nonzero, total_post_nonzero)

def process_dataset_with_diff_normalized(dataset_path, output_file_train, output_file_test,
                                         num_frames=10, test_size=0.2, V=1.0,
                                         norm_mode="quantile", threshold_norm=0.5,
                                         quantile_low=5.0, quantile_high=99.0, lif_threshold=0.05):
    # 第一步：统计归一化参数（以分位数为例）
    print("收集分位数用于归一化参数...")
    p_low, p_high = collect_percentiles_for_normalization(
        dataset_path, num_frames=num_frames, q_low=quantile_low, q_high=quantile_high
    )
    norm_params = {"p_low": p_low, "p_high": p_high}
    print(f"归一化参数(quantile): p_low={p_low:.3e}, p_high={p_high:.3e}")
    print(f"阈值在归一化域中阈值 threshold_norm = {threshold_norm}")

    data, labels = [], []
    total_pre_nonzero, total_post_nonzero = 0, 0

    class_names = sorted([d for d in os.listdir(dataset_path)
                          if os.path.isdir(os.path.join(dataset_path, d))])
    label_map = {a:i for i,a in enumerate(class_names)}

    for action in tqdm(class_names, desc="Processing actions"):
        action_dir = os.path.join(dataset_path, action)
        video_files = [f for f in os.listdir(action_dir)
                       if os.path.isfile(os.path.join(action_dir, f))]
        for vf in tqdm(video_files, desc=action, leave=False):
            video_path = os.path.join(action_dir, vf)
            samples, (pre_nz, post_nz) = extract_frames_with_diff_normalized(
                video_path, num_frames=num_frames, start_frames=[1,6,11,16],
                V=V, norm_mode=norm_mode, norm_params=norm_params,
                threshold_norm=threshold_norm, lif_threshold=lif_threshold
            )
            total_pre_nonzero += pre_nz
            total_post_nonzero += post_nz
            if samples is not None:
                data.extend(samples)
                labels.extend([label_map[action]] * len(samples))

    if not data:
        raise RuntimeError("未生成任何样本")

    data = np.array(data, dtype=np.float32)   # (N, T, H, W, 1) in [0,1], thresholded
    labels = np.array(labels, dtype=np.int64)

    print(f"数据形状: {data.shape}, 标签形状: {labels.shape}")
    print(f"归一化前非零像素总数: {total_pre_nonzero}, 阈值(归一化域)后非零像素总数: {total_post_nonzero}")

    X_train, X_test, y_train, y_test = train_test_split(
        data, labels, test_size=test_size, random_state=42, stratify=labels
    )
    np.savez_compressed(output_file_train, data=X_train, labels=y_train,
                        norm_mode=norm_mode, p_low=p_low, p_high=p_high, threshold_norm=threshold_norm)
    np.savez_compressed(output_file_test, data=X_test, labels=y_test,
                        norm_mode=norm_mode, p_low=p_low, p_high=p_high, threshold_norm=threshold_norm)
    print(f"训练集保存到 {output_file_train}")
    print(f"测试集保存到 {output_file_test}")

# 数据集路径和输出路径
dataset_path = "/home/chen/oect_conv/weizmann"
output_file_train = "/home/chen/oect_conv/response/weizmann_train_diff.npz"
output_file_test = "/home/chen/oect_conv/response/weizmann_test_diff.npz"

# 处理数据集
process_dataset_with_diff_normalized(
    dataset_path, output_file_train, output_file_test,
    num_frames=10, test_size=0.2, threshold_norm=threshold_norm,lif_threshold=lif_threshold
)


