import cv2
import os
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

threshold = int(0.5 * 255)
V = 1.0

def extract_frames_with_diff(video_path, num_frames=10, start_frames=[1, 6, 11, 16],
                             threshold=25, V=1.0):
    """
    从视频中提取多组帧差样本，并基于光电流模型(J_ph_on)计算像素值。

    J_ph_on = 4.96e-5 * (delta_P ** 0.28) * exp(-7.2 * V) * exp(-1.8 * P_bg)
    
    Args:
        video_path (str): 视频路径。
        num_frames (int): 每段样本的帧数。
        start_frames (List[int]): 每段样本起始帧列表。
        threshold (float): 对 J_ph_on 的结果进行阈值处理，小于该值的设为 0。
        V (float): 光电流模型中的常数项，默认 1.0。

    Returns:
        Tuple[List[List[np.array]], float, float]:
            - all_samples: 每组样本包含 num_frames-1 张 J_ph_on 图；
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

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        for i in range(num_frames):
            ret, frame = cap.read()
            if not ret:
                print(f"警告: 无法读取视频 {video_path} 的帧 {start_frame + i}，跳过该段")
                break

            # 转为灰度并缩放
            frame = cv2.resize(frame, (128, 128))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

            if prev_frame is not None:
                # ===== 计算物理模型 =====
                delta_P = np.abs(frame - prev_frame)
                P_bg = prev_frame  # 背景像素是上一帧
                # J_ph_on = 4.96e-5 * (delta_P ** 0.28) * np.exp(-7.2 * V) * np.exp(-1.8 * P_bg)
                # 假定所有的变化都是on
                # J_ph_on 模型计算
                J_ph_on = 4.96e-5 * (delta_P ** 0.28) * np.exp(-7.2 * V) * np.exp(-1.8 * P_bg)

                # 阈值统计
                pre_nonzero_count += np.count_nonzero(J_ph_on)
                J_ph_on[J_ph_on < threshold / 255.0] = 0  # 阈值归一化比例
                post_nonzero_count += np.count_nonzero(J_ph_on)

                # 保持模型输入格式
                sample_diffs.append(np.expand_dims(J_ph_on, axis=-1))

            prev_frame = frame

        if len(sample_diffs) == num_frames - 1:
            all_samples.append(sample_diffs)

        print(f"视频 {video_path}, 起始帧 {start_frame}: 阈值前非零像素 = {pre_nonzero_count}, 阈值后非零像素 = {post_nonzero_count}")

        total_pre_nonzero += pre_nonzero_count
        total_post_nonzero += post_nonzero_count

    cap.release()

    if not all_samples:
        return None, total_pre_nonzero, total_post_nonzero

    return all_samples, total_pre_nonzero, total_post_nonzero

def process_dataset_with_diff(dataset_path, output_file_train, output_file_test, num_frames=10, test_size=0.2, threshold=25):
    """
    对数据集进行预处理，生成时间驱动帧差数据，添加阈值处理，并划分为训练集和测试集。
    
    Args:
        dataset_path (str): 数据集路径（组织为每个动作一个文件夹）。
        output_file_train (str): 训练集保存路径。
        output_file_test (str): 测试集保存路径。
        num_frames (int): 每组样本的帧数。
        test_size (float): 测试集比例。
        threshold (int): 帧差阈值，小于该值的像素设置为0。
        
    Returns:
        None
    """
    print(threshold)
    data = []
    labels = []
    class_names = sorted(os.listdir(dataset_path))  # 假设每个动作是一个子文件夹
    label_map = {action: idx for idx, action in enumerate(class_names)}
    
    # 总的非零像素统计
    total_pre_nonzero = 0
    total_post_nonzero = 0
    
    for action in tqdm(class_names, desc="Processing actions"):
        action_dir = os.path.join(dataset_path, action)
        for video_file in os.listdir(action_dir):
            video_path = os.path.join(action_dir, video_file)
            all_samples = extract_frames_with_diff(video_path, num_frames, threshold=threshold, V=V)
            if all_samples is not None:
                data.extend(all_samples)
                labels.extend([label_map[action]] * len(all_samples))
                
                # 更新非零像素总数
                for sample in all_samples:
                    for frame_diff in sample:
                        total_pre_nonzero += np.count_nonzero(frame_diff >= threshold)  # 阈值前
                        total_post_nonzero += np.count_nonzero(frame_diff)  # 阈值后
    
    # total_pre_nonzero = np.count_nonzero(frame_diff >= threshold)
    # data[data < threshold] = 0 
    # total_post_nonzero = 
    # data = np.array(data).astype(np.float32) / 255.0  # 转换为 NumPy 数组并归一化

    labels = np.array(labels)
    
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
dataset_path = "/home/chen/oect_conv/weizmann"  # 数据集路径
output_file_train = "/home/chen/oect_conv/response/weizmann_train_diff.npz"  # 训练集输出文件
output_file_test = "/home/chen/oect_conv/response/weizmann_test_diff.npz"  # 测试集输出文件

# 处理数据集
process_dataset_with_diff(dataset_path, output_file_train, output_file_test, num_frames=10, test_size=0.2, threshold = threshold)