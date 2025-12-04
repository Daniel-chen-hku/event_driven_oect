import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def process_video_with_diff(video_path, num_frames=10):
    """
    对视频进行帧差预处理，抽取前 num_frames 帧。
    
    Args:
        video_path (str): 视频文件路径。
        num_frames (int): 需要抽取的帧数量。
        
    Returns:
        Tuple[List[np.array], List[np.array]]: 
            - 原始帧列表 (num_frames 张)。
            - 帧差图像列表 (num_frames - 1 张)。
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 确保视频帧数足够
    if total_frames < num_frames + 5:
        print(f"警告: 视频 {video_path} 帧数不足 {num_frames}，仅有 {total_frames} 帧。")
        num_frames = total_frames  # 使用实际帧数

    original_frames = []
    prev_frame = None
    frame_diffs = []
    # cap.set(cv2.CAP_PROP_POS_FRAMES, 4)
    for frame_idx in range(num_frames+5):
        if frame_idx < 4:
            continue
        ret, frame = cap.read()
        if not ret:
            print(f"警告: 无法读取视频 {video_path} 的帧 {frame_idx}")
            break

        # 预处理帧：调整大小为 128x128，并转换为灰度图
        frame = cv2.resize(frame, (128, 128))
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        original_frames.append(gray_frame)  # 保存原始帧

        # 如果有上一帧，则计算帧差
        if prev_frame is not None:
            diff_frame = cv2.absdiff(gray_frame, prev_frame)
            frame_diffs.append(diff_frame)

        prev_frame = gray_frame  # 更新上一帧

    cap.release()

    # 确保帧差数量为 num_frames - 1
    if len(frame_diffs) == len(original_frames) - 1:
        return original_frames, frame_diffs
    else:
        print(f"警告: 视频 {video_path} 的帧差数量不足 {num_frames - 1}")
        return original_frames, None


def visualize_video_processing(original_frames, frame_diffs, num_frames_to_show=4):
    """
    可视化视频预处理前后的帧。
    
    Args:
        original_frames (List[np.array]): 原始帧列表。
        frame_diffs (List[np.array]): 帧差图像列表。
        num_frames_to_show (int): 要绘制的帧数量。
    """
    plt.figure(figsize=(12, 6))

    # 绘制原始帧
    for i in range(num_frames_to_show):
        plt.subplot(2, num_frames_to_show, i + 1)
        plt.imshow(original_frames[i], cmap="gray")
        plt.title(f"Original Frame {i+1}")
        plt.axis("off")

    # 绘制帧差图像
    for i in range(num_frames_to_show):  # 帧差比原始帧少 1
        plt.subplot(2, num_frames_to_show, num_frames_to_show + i + 1)
        plt.imshow(frame_diffs[i], cmap="gray")
        plt.title(f"Frame Diff {i+1}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig('sample.png')
    plt.show()


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    video_path = "./weizmann/sample/daria_run_startframe0.avi"  # 替换为实际视频路径
    # 对视频进行预处理（抽取前 10 帧并生成帧差）
    original_frames, frame_diffs = process_video_with_diff(video_path, num_frames=10)
    if frame_diffs:
        # 可视化原始帧和帧差图像（前四帧）
        visualize_video_processing(original_frames, frame_diffs, num_frames_to_show=10)