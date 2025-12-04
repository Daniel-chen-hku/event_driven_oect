import os
import numpy as np
import cv2
import matplotlib.pyplot as plt

num_interpolated_frames = 15

def interpolate_frames(frames, num_interpolations=1):
    """
    在相邻帧之间插入若干帧，使用线性插值。

    Args:
        frames (List[np.ndarray]): 原始帧列表，每帧形状为 (H, W)。
        num_interpolations (int): 每对相邻帧之间插入的帧数。

    Returns:
        List[np.ndarray]: 包含插帧后的帧列表。
    """
    interpolated_frames = []
    for i in range(len(frames) - 1):
        interpolated_frames.append(frames[i])  # 添加当前帧

        # 在当前帧和下一帧之间插入帧
        for t in range(1, num_interpolations + 1):
            alpha = t / (num_interpolations + 1)  # 插值权重
            interpolated_frame = (1 - alpha) * frames[i] + alpha * frames[i + 1]
            interpolated_frames.append(interpolated_frame)

    interpolated_frames.append(frames[-1])  # 添加最后一帧
    return interpolated_frames

def extract_frames_with_diff(video_path, num_frames=10, num_interpolations=1, threshold_norm=0.5, V=1.0):
    """
    从视频中提取帧差样本，插帧并计算 J_ph_on 值。

    Args:
        video_path (str): 视频路径。
        num_frames (int): 每段样本的帧数。
        num_interpolations (int): 每对相邻帧之间插入的帧数。
        threshold_norm (float): 对 J_ph_on 的结果进行阈值处理，小于该值的设为 0。
        V (float): 模型常数项。

    Returns:
        List[np.ndarray]: 时间序列帧的 J_ph_on 值列表，每帧形状为 (H, W, 1)。
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"警告: 无法打开视频 {video_path}")
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < num_frames:
        print(f"警告: 视频 {video_path} 帧数不足，跳过")
        cap.release()
        return None

    frames = []
    for _ in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            print(f"警告: 无法读取视频 {video_path} 的帧，跳过")
            cap.release()
            return None

        # 转为灰度并缩放到 (128, 128)，归一化到 [0, 1]
        frame = cv2.resize(frame, (128, 128))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        frames.append(frame)

    cap.release()

    # 插帧
    frames = interpolate_frames(frames, num_interpolations=num_interpolations)

    sample_diffs = []  # 用于存储 J_ph_on 的时间序列
    prev_frame = None

    for frame in frames:
        if prev_frame is not None:
            # 计算物理模型
            delta_P = np.abs(frame - prev_frame)
            P_bg = prev_frame
            J_ph_on = 0.496 * (delta_P ** 0.28) * np.exp(-7.2 * V) * np.exp(-1.8 * P_bg)

            # 阈值处理
            J_ph_on[J_ph_on < threshold_norm] = 0.0

            # 保持模型输入格式 (H, W, 1)
            sample_diffs.append(J_ph_on[..., np.newaxis])

        prev_frame = frame

    return sample_diffs  # 返回时间序列 (T, H, W, 1)

'''
def integrate_and_save_single_sample(j_ph_on_samples, output_dir, sample_name="sample"):
    """
    对第一个 J_ph_on 样本进行积分，绘制和保存积分图。

    Args:
        j_ph_on_samples (List[np.ndarray]): 样本列表，每个样本包含多帧 (H, W, 1) 的 J_ph_on 数据。
        output_dir (str): 输出目录，用于保存累加后的数据图。
        sample_name (str): 样本名称，用于命名输出图片文件。
    """
    os.makedirs(output_dir, exist_ok=True)

    if len(j_ph_on_samples) == 0:
        print("错误：样本列表为空！无法生成积分图。")
        return

    # 检查第一个样本的数据格式
    first_sample = np.array(j_ph_on_samples)  # (T, H, W, 1)
    assert len(first_sample.shape) == 4 and first_sample.shape[-1] == 1, \
        f"数据格式错误，预期 (T, H, W, 1)，实际为 {first_sample.shape}"

    # 去掉最后一维 (T, H, W, 1) -> (T, H, W)
    first_sample = first_sample[..., 0]  # 结果形状为 (T, H, W)

    # 对每帧的 J_ph_on 值进行逐像素累加
    integrated_frame = np.sum(first_sample, axis=0)  # 结果形状为 (H, W)

    # 绘制和保存累加数据图
    plt.figure(figsize=(8, 8))
    plt.imshow(integrated_frame, cmap="hot", interpolation="nearest")
    plt.colorbar(label="Integrated J_ph_on Value")
    plt.title(f"Integrated J_ph_on for {sample_name}")
    plt.axis("off")
    output_file = os.path.join(output_dir, f"{sample_name}_integrated"+str(num_interpolated_frames*4+4)+".png")
    plt.savefig(output_file, bbox_inches="tight")
    plt.close()

    print(f"第一个样本的累加数据图已保存到 {output_file}")
'''

def integrate_and_save_single_sample(j_ph_on_samples, output_dir, sample_name="sample"):
    """
    对第一个 J_ph_on 样本的时间序列进行分段积分，每四分之一数据积分一次并保存图片和矩阵。

    Args:
        j_ph_on_samples (List[np.ndarray]): 样本列表，每个样本包含多帧 (H, W, 1) 的 J_ph_on 数据。
        output_dir (str): 输出目录，用于保存累加后的数据图和矩阵。
        sample_name (str): 样本名称，用于命名输出文件。
    """
    os.makedirs(output_dir, exist_ok=True)

    if len(j_ph_on_samples) == 0:
        print("错误：样本列表为空！无法生成积分图。")
        return

    # 检查第一个样本的数据格式
    first_sample = np.array(j_ph_on_samples)  # (T, H, W, 1)
    assert len(first_sample.shape) == 4 and first_sample.shape[-1] == 1, \
        f"数据格式错误，预期 (T, H, W, 1)，实际为 {first_sample.shape}"

    # 去掉最后一维 (T, H, W, 1) -> (T, H, W)
    first_sample = first_sample[..., 0]  # 结果形状为 (T, H, W)
    num_frames = first_sample.shape[0]

    # 计算分段积分的帧数：每四分之一数据
    segment_size = num_frames // 3
    print('long:',num_frames)

    for i in range(3):
        # 确定当前分段的起始和结束帧索引
        start_idx = i * segment_size
        end_idx = (i + 1) * segment_size if i < 2 else num_frames  # 最后一段包含所有剩余帧

        # 对当前分段进行逐像素积分
        segment = first_sample[start_idx:end_idx]  # 当前分段 (segment_size, H, W)
        # print('start:',start_idx,'end:',end_idx)
        integrated_frame = np.sum(segment, axis=0)  # 结果形状为 (H, W)

        # 保存积分矩阵为图片
        plt.figure(figsize=(8, 8))
        plt.imshow(integrated_frame, cmap="hot", interpolation="nearest")
        plt.colorbar(label="Integrated J_ph_on Value")
        plt.title(f"Integrated J_ph_on for {sample_name} (Segment {i + 1})")
        plt.axis("off")
        output_image_file = os.path.join(output_dir, f"{sample_name}_segment_{i + 1}_long_{num_frames}.png")
        plt.savefig(output_image_file, bbox_inches="tight")
        plt.close()

        # 保存积分矩阵为 txt 文件
        output_txt_file = os.path.join(output_dir, f"{sample_name}_segment_{i + 1}_long_{num_frames}.txt")
        np.savetxt(output_txt_file, integrated_frame, fmt="%.6f")

        print(f"分段 {i + 1} 的积分图已保存到 {output_image_file}")
        print(f"分段 {i + 1} 的积分矩阵已保存到 {output_txt_file}")


def process_dataset(dataset_path, output_dir_visualization, num_frames=10, num_interpolations=1, threshold_norm=0.5, V=1.0):
    """
    处理数据集文件夹，提取样本并生成累加数据图。

    Args:
        dataset_path (str): 数据集主目录路径，包含类别文件夹。
        output_dir_visualization (str): 输出目录，用于保存累加数据图。
        num_frames (int): 每段样本的帧数。
        num_interpolations (int): 每对相邻帧之间插入的帧数。
        threshold_norm (float): 对 J_ph_on 的结果进行阈值处理。
        V (float): 模型常数项。
    """
    # 获取类别名称（子文件夹名）
    class_names = sorted([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])
    label_map = {action: idx for idx, action in enumerate(class_names)}
    print(f"类别映射: {label_map}")

    for class_name in class_names:
        class_dir = os.path.join(dataset_path, class_name)
        output_class_dir = os.path.join(output_dir_visualization, class_name)
        os.makedirs(output_class_dir, exist_ok=True)

        # 遍历类别文件夹中的所有视频
        for video_file in os.listdir(class_dir):
            video_path = os.path.join(class_dir, video_file)
            if not video_path.endswith(('.mp4', '.avi', '.mkv')):
                continue

            print(f"处理视频: {video_path}")
            j_ph_on_samples = extract_frames_with_diff(
                video_path,
                num_frames=num_frames,
                num_interpolations=num_interpolations,
                threshold_norm=threshold_norm,
                V=V
            )
            if j_ph_on_samples:
                # 绘制并保存第一个样本的积分图
                sample_name = os.path.splitext(video_file)[0]
                integrate_and_save_single_sample(j_ph_on_samples, output_class_dir, sample_name)
            else:
                print(f"跳过视频: {video_path}，未提取到有效样本。")


# 主流程调用
if __name__ == "__main__":
    # 数据集路径和输出路径
    dataset_path = "/home/chen/oect_conv/weizmann"
    output_dir_visualization = "/home/chen/oect_conv/response"

    # 处理数据集
    process_dataset(
        dataset_path,
        output_dir_visualization,
        num_frames=4,           # 每段样本的帧数
        num_interpolations=num_interpolated_frames,   # 每对相邻帧之间插入的帧数
        threshold_norm=0,     # 阈值
        V=1.0                   # 模型常数
    )