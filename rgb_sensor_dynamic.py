import cv2
import os
import numpy as np
from tqdm import tqdm


def extract_frames(video_path, num_frames=10, start_frames=[1, 6, 11, 16]):
    """
    从视频中提取固定帧范围的原始帧样本。

    Args:
        video_path (str): 视频文件路径
        num_frames (int): 每组样本的帧数
        start_frames (list): 每组样本的起始帧

    Returns:
        List[List[np.array]]: 每组样本包含 num_frames 个原始帧
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 检查帧数是否足够
    if total_frames < max([s + num_frames for s in start_frames]):
        print(f"警告: 视频 {video_path} 帧数不足，跳过")
        cap.release()
        return None

    all_samples = []

    for start_frame in start_frames:
        sample_diffs = []
        prev_frame = None
        
        for idx in range(start_frame, start_frame + num_frames + 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                print(f"警告: 无法读取视频 {video_path} 的帧 {idx}，跳过")
                cap.release()
                return None
            
            frame = cv2.resize(frame, (128, 128))  # 统一帧大小
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # 转为灰度图
            
            if prev_frame is not None:
                diff_frame = cv2.absdiff(frame, prev_frame)
                sample_diffs.append(np.expand_dims(diff_frame, axis=-1))
            
            prev_frame = frame  # 更新上一帧
        
        if len(sample_diffs) == num_frames - 1:
            all_samples.append(sample_diffs)

    cap.release()

    if len(all_samples) > 0:
        return all_samples
    else:
        print(f"警告: 视频 {video_path} 无法生成有效样本")
        return None


def process_dataset(
        dataset_path,
        output_file_train,
        output_file_test,
        num_frames=10,
        test_size=0.2):
    """
    对 Weizmann 数据集进行预处理，生成原始帧序列数据，
    并划分为训练集和测试集。
    """

    data = []
    labels = []

    # class_names = sorted(os.listdir(dataset_path))
    class_names = sorted([
                        d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))
                        ])
    label_map = {action: idx for idx, action in enumerate(class_names)}

    print("类别映射:", label_map)

    for action in tqdm(class_names, desc="Processing actions"):
        action_dir = os.path.join(dataset_path, action)

        for video_file in os.listdir(action_dir):
            video_path = os.path.join(action_dir, video_file)

            all_samples = extract_frames(video_path, num_frames)

            if all_samples is not None:
                data.extend(all_samples)
                labels.extend([label_map[action]] * len(all_samples))

    # 转为 numpy
    data = np.array(data).astype(np.float32) / 255.0
    labels = np.array(labels)

    print(f"数据形状: {data.shape}")
    print(f"标签形状: {labels.shape}")

    # ======================
    # ✅ 正确划分训练测试集
    # ======================
    indices = np.arange(len(data))
    np.random.seed(42)
    np.random.shuffle(indices)

    split_idx = int(len(data) * test_size)

    test_indices = indices[:split_idx]
    #train_indices = indices[split_idx:]
    train_indices = indices[:]

    X_train = data[train_indices]
    y_train = labels[train_indices]
    X_test = data[test_indices]
    y_test = labels[test_indices]

    print(f"训练集样本数: {len(y_train)}")
    print(f"测试集样本数: {len(y_test)}")

    # 保存
    np.savez_compressed(output_file_train, data=X_train, labels=y_train)
    np.savez_compressed(output_file_test, data=X_test, labels=y_test)

    print(f"训练集保存到: {output_file_train}")
    print(f"测试集保存到: {output_file_test}")


# ======================
# 主程序
# ======================

dataset_path = "/home/chen/oect_conv/weizmann"
output_file_train = "/home/chen/oect_conv/response/weizmann_train_dynamic.npz"
output_file_test = "/home/chen/oect_conv/response/weizmann_test_dynamic.npz"

process_dataset(
    dataset_path,
    output_file_train,
    output_file_test,
    num_frames=10,
    test_size=0.2
)
