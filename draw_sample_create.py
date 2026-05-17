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
        List[List[np.array]]: 每组样本包含 num_frames - 1 个差分帧 (128,128,1)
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
        
        for idx in range(start_frame, start_frame + num_frames):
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
        
        # 理论上应该是 num_frames - 1 张差分帧
        if len(sample_diffs) == num_frames - 1:
            all_samples.append(sample_diffs)

    cap.release()

    if len(all_samples) > 0:
        return all_samples
    else:
        print(f"警告: 视频 {video_path} 无法生成有效样本")
        return None


def process_first_video_in_run(
        run_folder,
        output_file,
        num_frames=10,
        start_frames=[1, 6, 11, 16]):
    """
    读取 run 文件夹下“第一个”视频文件，将其转换成绘图样本数据集并保存。
    不做训练/测试划分，只输出一个 npz，里面只有 data。

    Args:
        run_folder (str): run 文件夹路径
        output_file (str): 输出 npz 文件路径
        num_frames (int): 每组样本的帧数
        start_frames (list): 每组样本的起始帧
    """

    # 1. 取 run 文件夹下的第一个视频文件
    all_files = sorted(os.listdir(run_folder))
    # 过滤掉非文件或隐藏文件
    all_files = [
        f for f in all_files
        if not f.startswith(".") and os.path.isfile(os.path.join(run_folder, f))
    ]

    if len(all_files) == 0:
        print(f"错误: 目录 {run_folder} 中没有找到可用视频文件")
        return

    first_video = all_files[0]
    video_path = os.path.join(run_folder, first_video)
    print(f"将处理的第一个视频文件: {video_path}")

    # 2. 提取该视频的样本
    all_samples = extract_frames(
        video_path,
        num_frames=num_frames,
        start_frames=start_frames
    )

    if all_samples is None:
        print("未能从该视频生成有效样本，程序结束。")
        return

    # all_samples: List[num_samples][num_frames-1, 128, 128, 1]
    data = np.array(all_samples).astype(np.float32) / 255.0

    print(f"绘图数据形状: {data.shape}  # (样本数, {num_frames-1}, 128, 128, 1)")

    # 3. 保存为 npz，方便后续绘图或加载
    np.savez_compressed(output_file, data=data, labels = [1])
    print(f"绘图样本数据集保存到: {output_file}")


# ======================
# 主程序
# ======================

if __name__ == "__main__":
    run_folder = "/home/chen/oect_conv/weizmann/run"
    output_file = "/home/chen/oect_conv/response/weizmann_draw_samples_dynamic.npz"

    process_first_video_in_run(
        run_folder,
        output_file,
        num_frames=5,
        start_frames=[1, 6, 11, 16]
    )