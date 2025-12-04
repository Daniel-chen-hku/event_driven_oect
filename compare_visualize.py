import matplotlib.pyplot as plt
import cv2
import os
import numpy as np
from main import load_data
import os
# 绘制样本的十帧图像（预处理前和预处理后）
def visualize_sample_with_original(data_loader, video_path, num_frames=10):
    """
    从数据加载器中挑选一个样本，绘制它的十帧预处理图片和原始图片。
    
    Args:
        data_loader (DataLoader): 数据加载器。
        video_path (str): 样本视频的路径（预处理前的原始视频）。
        num_frames (int): 绘制的帧数量。
    """
    # 从数据加载器中获取一个样本
    samples, labels = next(iter(data_loader))
    sample = samples[0]  # 获取第一个样本
    label = labels[0].item()  # 获取样本的标签

    # 提取样本的十帧预处理图片
    processed_frames = sample.numpy()[:, :, :, 0]  # (T, H, W, C=1)，取出灰度帧 (T, H, W)

    # 提取原始视频帧
    original_frames = extract_frames(video_path, num_frames=num_frames)  # 调用之前的帧提取函数
    original_frames = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in original_frames]  # 转换为灰度图

    # 创建可视化
    plt.figure(figsize=(20, 8))

    # 绘制预处理后的十帧图片
    for i in range(num_frames):
        plt.subplot(2, num_frames, i + 1)
        plt.imshow(processed_frames[i], cmap="gray")
        plt.title(f"Processed Frame {i+1}")
        plt.axis("off")

    # 绘制原始十帧图片
    for i in range(num_frames):
        plt.subplot(2, num_frames, num_frames + i + 1)
        plt.imshow(original_frames[i], cmap="gray")
        plt.title(f"Original Frame {i+1}")
        plt.axis("off")

    plt.suptitle(f"Label: {label}", fontsize=16)
    plt.tight_layout()
    plt.savefig('datapreprocess.png')
    plt.show()


# 从视频中提取帧（预处理前使用的函数）
def extract_frames(video_path, num_frames=10):
    """
    从视频中均匀抽取指定数量的帧。
    
    Args:
        video_path (str): 视频文件路径。
        num_frames (int): 需要抽取的帧数量。
        
    Returns:
        List[np.array]: 抽取的帧图像列表。
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frame_indices =range(num_frames)
    frames = []
    
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (128, 128))  # 统一帧大小为 128x128
            frames.append(frame)
        else:
            print(f"警告: 无法读取视频 {video_path} 的帧 {idx}")
    
    cap.release()
    return frames


# 主程序中调用
if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    train_file = "./weizmann_train_diff.npz"
    test_file = "./weizmann_test_diff.npz"
    selected_classes = [0, 1, 2, 3]  # 选择的类别标签
    batch_size = 16
    video_path = "./weizmann/sample/daria_run_startframe0.avi"  # 替换为实际视频路径

    # 加载数据
    train_loader, _ = load_data(train_file, test_file, selected_classes, batch_size)

    # 可视化一个样本的十帧（预处理前后）
    visualize_sample_with_original(train_loader, video_path, num_frames=4)