import cv2
import os
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tqdm import tqdm

# Use a normalized threshold in [0,1]
threshold_norm = 0
num_interpolated_frames = 0
V = 1.0

'''
def integrate_and_save_single_sample(j_ph_on_samples, output_dir, sample_name="sample"):
    """
    对第一个 J_ph_on 样本进行积分（逐像素累加每一帧的值），并绘制累加后的数据图保存。

    Args:
        j_ph_on_samples (List[np.ndarray]): 样本列表，每个样本包含多帧 (H, W, 1) 的 J_ph_on 数据。
        output_dir (str): 输出目录，用于保存累加后的数据图。
        sample_name (str): 样本名称，用于命名输出图片文件。
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 检查是否有样本
    if len(j_ph_on_samples) == 0:
        print("错误：样本列表为空！")
        return

    # 选取第一个样本
    first_sample = j_ph_on_samples[0]

    # 检查第一个样本的数据格式
    first_sample = np.array(first_sample)  # (T, H, W, 1)
    if len(first_sample.shape) != 4 or first_sample.shape[-1] != 1:
        raise ValueError(f"第一个样本的数据格式错误，预期 (T, H, W, 1)，实际 {first_sample.shape}")

    # 去掉最后一维 (H, W, 1) -> (H, W)
    first_sample = first_sample[..., 0]

    # 对每帧的 J_ph_on 值进行逐像素累加 (H, W)
    integrated_frame = np.sum(first_sample, axis=0)

    # 绘制和保存累加数据图
    plt.figure(figsize=(8, 8))
    plt.imshow(integrated_frame, cmap="hot", interpolation="nearest")
    plt.colorbar(label="Integrated J_ph_on Value")
    plt.title(f"Integrated J_ph_on for {sample_name}")
    plt.axis("off")  # 关闭坐标轴
    output_file = os.path.join(output_dir, f"{sample_name}_integrated"+str(num_interpolated_frames*4+4)+".png")
    plt.savefig(output_file, bbox_inches="tight")
    plt.close()

    print(f"第一个样本的累加数据图已保存到 {output_file}")
'''

def integrate_and_save_single_sample(j_ph_on_samples, output_dir, sample_name="sample"):
    """
    对第一个 J_ph_on 样本进行分段积分（每四分之一帧积累一次），并保存累加后的数据图和矩阵到文件。

    Args:
        j_ph_on_samples (List[np.ndarray]): 样本列表，每个样本包含多帧 (H, W, 1) 的 J_ph_on 数据。
        output_dir (str): 输出目录，用于保存累加后的数据图和矩阵。
        sample_name (str): 样本名称，用于命名输出文件。
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 检查是否有样本
    if len(j_ph_on_samples) == 0:
        print("错误：样本列表为空！")
        return

    # 选取第一个样本
    first_sample = j_ph_on_samples[0]

    # 检查第一个样本的数据格式
    first_sample = np.array(first_sample)  # (T, H, W, 1)
    if len(first_sample.shape) != 4 or first_sample.shape[-1] != 1:
        raise ValueError(f"第一个样本的数据格式错误，预期 (T, H, W, 1)，实际 {first_sample.shape}")

    # 去掉最后一维 (H, W, 1) -> (H, W)
    first_sample = first_sample[..., 0]

    # 获取帧数
    total_frames = first_sample.shape[0]
    quarter_frames = total_frames // 4  # 每四分之一的帧数

    # 检查帧数是否足够分成四部分
    if total_frames < 4:
        print("错误：帧数不足，无法分成四部分进行积分！")
        return

    # 对每四分之一数据进行积分并保存
    for i in range(4):
        start_idx = i * quarter_frames
        end_idx = (i + 1) * quarter_frames if i < 3 else total_frames  # 确保最后一部分包含所有剩余帧
        partial_sample = first_sample[start_idx:end_idx]  # 取出对应部分帧

        # 对这一部分帧进行逐像素累加
        integrated_frame = np.sum(partial_sample, axis=0)

        # 保存累加后的数据图为图片
        plt.figure(figsize=(8, 8))
        plt.imshow(integrated_frame, cmap="hot", interpolation="nearest")
        plt.colorbar(label="Integrated J_ph_on Value")
        plt.title(f"Integrated J_ph_on for {sample_name} (Part {i + 1})")
        plt.axis("off")  # 关闭坐标轴
        output_image_file = os.path.join(output_dir, f"{sample_name}_integrated_part_{i + 1}.png")
        plt.savefig(output_image_file, bbox_inches="tight")
        plt.close()
        print(f"第 {i + 1} 部分的累加数据图已保存到 {output_image_file}")

        # 保存累加矩阵到 txt 文件
        output_txt_file = os.path.join(output_dir, f"{sample_name}_integrated_part_{i + 1}.txt")
        np.savetxt(output_txt_file, integrated_frame, fmt="%.6f", delimiter=",")
        print(f"第 {i + 1} 部分的累加矩阵已保存到 {output_txt_file}")

def interpolate_frames(frames, num_interpolated_frames=1):
    """
    使用线性插值在帧序列之间插入额外的帧。

    Args:
        frames (List[np.ndarray]): 输入的帧序列，每帧形状为 (H, W) 或 (H, W, C)。
        num_interpolated_frames (int): 在每两帧之间插入的帧数。

    Returns:
        List[np.ndarray]: 包含插值帧的扩展序列。
    """
    if len(frames) < 2:
        raise ValueError("帧序列必须至少包含两帧以进行插值。")
    
    interpolated_sequence = []
    
    for i in range(len(frames) - 1):
        # 当前帧和下一帧
        frame_a = frames[i]
        frame_b = frames[i + 1]
        
        # 将当前帧加入插值序列
        interpolated_sequence.append(frame_a)
        
        # 生成插值帧
        for j in range(1, num_interpolated_frames + 1):
            alpha = j / (num_interpolated_frames + 1)  # 插值比例
            frame_c = (1 - alpha) * frame_a + alpha * frame_b  # 线性插值
            interpolated_sequence.append(frame_c.astype(np.float32))
    
    # 添加最后一帧
    interpolated_sequence.append(frames[-1])
    
    return interpolated_sequence

def extract_frames_with_diff(video_path, num_frames=10, start_frames=[1, 6, 11, 16],
                             threshold_norm=0.5, V=1.0, num_interpolated_frames=0):
    """
    从视频中提取多组帧差样本，并基于光电流模型 (J_ph_on) 计算像素值，并支持插帧扩展。

    Args:
        video_path (str): 视频路径。
        num_frames (int): 每段样本的帧数。
        start_frames (List[int]): 每段样本起始帧列表（基于0或1都可，但需与CAP设置一致）。
        threshold_norm (float): 对 J_ph_on 的结果进行阈值处理，小于该值的设为 0，范围 [0,1]。
        V (float): 模型常数项，默认 1.0。
        num_interpolated_frames (int): 每两帧之间插入的帧数。

    Returns:
        Tuple[List[List[np.ndarray]], int, int]:
            - all_samples: 每组样本包含插帧后的 (H, W, 1) J_ph_on 图；
            - total_pre_nonzero: 阈值前的非零像素总数；
            - total_post_nonzero: 阈值后的非零像素总数。
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"警告: 无法打开视频 {video_path}")
        return None, 0, 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < max(start_frames) + num_frames:
        print(f"警告: 视频 {video_path} 帧数不足，跳过")
        cap.release()
        return None, 0, 0

    all_samples = []
    total_pre_nonzero = 0
    total_post_nonzero = 0

    for start_frame in start_frames:
        sample_diffs = []
        prev_frame = None
        pre_nonzero_count = 0
        post_nonzero_count = 0

        # 如果start_frames以1为起始，你可改成 start_frame-1
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        valid = True
        for i in range(num_frames):
            ret, frame = cap.read()
            if not ret:
                print(f"警告: 无法读取视频 {video_path} 的帧 {start_frame + i}，跳过该段")
                valid = False
                break

            # 转为灰度并缩放, 归一化到[0,1]
            frame = cv2.resize(frame, (128, 128))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

            if prev_frame is not None:
                # 计算物理模型
                delta_P = np.abs(frame - prev_frame)
                P_bg = prev_frame
                # J_ph_on = 4.96e-5 * (delta_P ** 0.28) * np.exp(-7.2 * V) * np.exp(-1.8 * P_bg)
                # 没有进行归一化
                # output range (0,1.1exp-4)
                J_ph_on = 0.496 * (delta_P ** 0.28) * np.exp(-7.2 * V) * np.exp(-1.8 * P_bg)

                # 统计阈值前非零
                pre_nonzero_count += np.count_nonzero(J_ph_on)

                # 阈值处理（已在[0,1]范围内）
                mask = J_ph_on < threshold_norm
                J_ph_on = J_ph_on.copy()
                J_ph_on[mask] = 0.0

                # 统计阈值后非零
                post_nonzero_count += np.count_nonzero(J_ph_on)

                # 保持模型输入格式 (H,W,1)
                sample_diffs.append(J_ph_on[..., np.newaxis])

            prev_frame = frame

        if valid and len(sample_diffs) == num_frames - 1:
            # 调用插帧函数
            extended_sample_diffs = interpolate_frames(sample_diffs, num_interpolated_frames)
            all_samples.append(extended_sample_diffs)

        print(f"视频 {video_path}, 起始帧 {start_frame}: 阈值前非零像素 = {pre_nonzero_count}, 阈值后非零像素 = {post_nonzero_count}")

        total_pre_nonzero += pre_nonzero_count
        total_post_nonzero += post_nonzero_count

    cap.release()

    if not all_samples:
        return None, total_pre_nonzero, total_post_nonzero

    return all_samples, total_pre_nonzero, total_post_nonzero

def process_dataset_with_diff(dataset_path, output_file_train, output_file_test,
                              num_frames=10, test_size=0.2, threshold_norm=0.5):
    """
    对数据集进行预处理，生成时间驱动帧差数据，添加阈值处理，并划分为训练集和测试集。
    """
    print(f"使用归一化阈值 threshold_norm = {threshold_norm}")
    data = []
    labels = []

    class_names = sorted([d for d in os.listdir(dataset_path)
                          if os.path.isdir(os.path.join(dataset_path, d))])
    label_map = {action: idx for idx, action in enumerate(class_names)}

    # 总的非零像素统计（从函数返回聚合）
    total_pre_nonzero = 0
    total_post_nonzero = 0

    for action in tqdm(class_names, desc="Processing actions"):
        action_dir = os.path.join(dataset_path, action)
        video_files = [f for f in os.listdir(action_dir)
                       if os.path.isfile(os.path.join(action_dir, f))]
        for video_file in tqdm(video_files, desc=f"{action}", leave=False):
            video_path = os.path.join(action_dir, video_file)
            samples, pre_nz, post_nz = extract_frames_with_diff(
                video_path, num_frames=num_frames, threshold_norm=threshold_norm, V=V
            )

            total_pre_nonzero += pre_nz
            total_post_nonzero += post_nz

            if samples is not None:
                data.extend(samples)
                labels.extend([label_map[action]] * len(samples))

    if len(data) == 0:
        raise RuntimeError("未生成任何样本，检查数据集路径或视频读取问题。")

    # 转换为 NumPy 数组；数据已在[0,1]，不再除以255
    data = np.array(data, dtype=np.float32)  # 形状 (N, T, H, W, 1)
    labels = np.array(labels, dtype=np.int64)

    print(f"数据形状: {data.shape}, 标签形状: {labels.shape}")
    print(f"数据集阈值前非零像素总数: {total_pre_nonzero}, 阈值后非零像素总数: {total_post_nonzero}")

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        data, labels, test_size=test_size, random_state=42, stratify=labels
    )
    print(f"训练集样本数: {len(y_train)}, 测试集样本数: {len(y_test)}")

    # 保存为 NumPy 格式
    np.savez_compressed(output_file_train, data=X_train, labels=y_train)
    np.savez_compressed(output_file_test, data=X_test, labels=y_test)
    print(f"训练集保存到 {output_file_train}")
    print(f"测试集保存到 {output_file_test}")


# 数据集路径和输出路径
dataset_path = "/home/chen/oect_conv/weizmann"
output_file_train = "/home/chen/oect_conv/response/weizmann_train_diff.npz"
output_file_test = "/home/chen/oect_conv/response/weizmann_test_diff.npz"

# 处理数据集
process_dataset_with_diff(
    dataset_path, output_file_train, output_file_test,
    num_frames=4, test_size=0.2, threshold_norm=threshold_norm
)