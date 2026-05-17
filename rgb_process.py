import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import os
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import seaborn as sns
from sklearn.metrics import confusion_matrix

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# =========================
# Dataset
# =========================
class WeizmannDataset(Dataset):
    def __init__(self, data_file, selected_classes=None,
                 encoding="none", max_pulses=10, bin_threshold=None):

        data = np.load(data_file)
        samples = data["data"]      # (N, T, H, W, C)
        labels = data["labels"]

        if selected_classes is not None:
            mask = np.isin(labels, selected_classes)
            samples = samples[mask]
            labels = labels[mask]

        min_v, max_v = samples.min(), samples.max()
        if max_v > min_v:
            samples = (samples - min_v) / (max_v - min_v)
        else:
            samples = np.zeros_like(samples, dtype=np.float32)

        if encoding == "none":
            encoded_samples = samples.astype(np.float32)

        elif encoding == "bin":
            if bin_threshold is None:
                bin_threshold = np.median(samples)
            encoded_samples = (samples >= bin_threshold).astype(np.float32)

        elif encoding == "freq":
            N, T, H, W, C = samples.shape
            encoded_samples = np.zeros_like(samples, dtype=np.float32)
            for t in range(T):
                threshold = (t + 1) / T
                encoded_samples[:, t] = (samples[:, t] >= threshold).astype(np.float32)

        else:
            raise ValueError("Unknown encoding type")

        label_encoder = LabelEncoder()
        labels = label_encoder.fit_transform(labels)

        self.samples = torch.from_numpy(encoded_samples).float()
        self.labels = torch.from_numpy(labels).long()
        self.label_encoder = label_encoder

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]

# =========================
# Conv Layer
# =========================
class ThreeTerminalConvolution(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, groups=1, bias=True):
        super().__init__()

        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels // groups,
                         kernel_size, kernel_size)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

        nn.init.kaiming_uniform_(self.weight, mode='fan_in', nonlinearity='relu')

        self.stride = stride
        self.padding = padding
        self.groups = groups

    def forward(self, x):
        return F.conv2d(x, self.weight, self.bias,
                        self.stride, self.padding,
                        groups=self.groups)

# =========================
# Network
# =========================
class ClassificationNetworkWithLSTM(nn.Module):
    def __init__(self, num_classes, in_channels,
                 input_size, T,
                 conv_out_channels=16,
                 lstm_hidden_dim=128):

        super().__init__()

        self.conv = ThreeTerminalConvolution(
            in_channels, conv_out_channels,
            kernel_size=3, padding=1
        )

        self.pool = nn.MaxPool2d(2)

        H, W = input_size
        dummy = torch.zeros(1 * T, in_channels, H, W)
        with torch.no_grad():
            dummy = self.pool(torch.relu(self.conv(dummy)))

        self.lstm_input_dim = dummy.numel() // T

        self.lstm = nn.LSTM(
            input_size=self.lstm_input_dim,
            hidden_size=lstm_hidden_dim,
            batch_first=True
        )

        self.fc = nn.Linear(lstm_hidden_dim, num_classes)

    def forward(self, x):
        B, T, H, W, C = x.shape
        x = x.view(B * T, C, H, W)

        x = self.pool(torch.relu(self.conv(x)))
        x = x.view(B, T, -1)

        lstm_out, _ = self.lstm(x)
        x = lstm_out[:, -1, :]
        return self.fc(x)

# =========================
# t-SNE Conv Features
# =========================
def visualize_tsne_conv_features(model, data_loader, save_path):
    model.eval()
    feats, labels_all = [], []

    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device)
            B, T, H, W, C = inputs.shape
            x = inputs.view(B*T, C, H, W)
            conv_out = model.conv(x)
            conv_out = conv_out.view(B, T, -1)
            features = conv_out.mean(dim=1)
            feats.append(features.cpu().numpy())
            labels_all.extend(labels.numpy())

    feats = np.concatenate(feats, axis=0)
    labels_all = np.array(labels_all)

    tsne = TSNE(n_components=2, random_state=42)
    result = tsne.fit_transform(feats)

    plt.figure(figsize=(8,6))
    plt.scatter(result[:,0], result[:,1],
                c=labels_all, cmap='viridis', alpha=0.7)
    plt.colorbar()
    plt.title("t-SNE of Conv Features (Train)")
    plt.savefig(save_path, dpi=300)
    plt.close()

# =========================
# PCA Conv Features
# =========================
def visualize_pca_conv_features(model, data_loader, save_path):
    model.eval()
    feats, labels_all = [], []

    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device)
            B, T, H, W, C = inputs.shape
            x = inputs.view(B*T, C, H, W)
            conv_out = model.conv(x)
            conv_out = conv_out.view(B, T, -1)
            features = conv_out.mean(dim=1)
            feats.append(features.cpu().numpy())
            labels_all.extend(labels.numpy())

    feats = np.concatenate(feats, axis=0)

    pca = PCA(n_components=2)
    result = pca.fit_transform(feats)

    plt.figure(figsize=(8,6))
    plt.scatter(result[:,0], result[:,1],
                c=labels_all, cmap='viridis', alpha=0.7)
    plt.colorbar()
    plt.title("PCA of Conv Features (Train)")
    plt.savefig(save_path, dpi=300)
    plt.close()

# =========================
# Export Run Feature Maps (Draw File Version)
# =========================
def export_run_class_feature_maps(model,
                                   draw_file_path,
                                   run_label=0,
                                   encoding="freq",
                                   max_samples=3):

    base_dir = "rgb_feature_maps_static"
    img_dir = os.path.join(base_dir, "images")
    txt_dir = os.path.join(base_dir, "txt")

    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(txt_dir, exist_ok=True)

    # =========================
    # 1️⃣ 加载 draw 样本文件
    # =========================
    data = np.load(draw_file_path)
    samples = data["data"]      # (N, T, H, W, C)
    labels = data["labels"]

    # 归一化
    min_v, max_v = samples.min(), samples.max()
    if max_v > min_v:
        samples = (samples - min_v) / (max_v - min_v)
    else:
        samples = np.zeros_like(samples, dtype=np.float32)

    # =========================
    # 2️⃣ 编码方式（保持和训练一致）
    # =========================
    if encoding == "none":
        encoded_samples = samples.astype(np.float32)

    elif encoding == "bin":
        threshold = np.median(samples)
        encoded_samples = (samples >= threshold).astype(np.float32)

    elif encoding == "freq":
        N, T, H, W, C = samples.shape
        encoded_samples = np.zeros_like(samples, dtype=np.float32)
        for t in range(T):
            threshold = (t + 1) / T
            encoded_samples[:, t] = (samples[:, t] >= threshold).astype(np.float32)

    else:
        raise ValueError("Unknown encoding type")

    encoded_samples = torch.from_numpy(encoded_samples).float()

    model.eval()
    count = 0

    # =========================
    # 3️⃣ 遍历样本并绘图
    # =========================
    with torch.no_grad():
        for i in range(len(labels)):

            if labels[i] == run_label:

                sample = encoded_samples[i].unsqueeze(0).to(device)
                B, T, H, W, C = sample.shape
                sample = sample.view(B*T, C, H, W)

                conv_out = model.conv(sample).cpu().numpy()
                # shape: (T, C_out, H', W')

                for t in range(conv_out.shape[0]):
                    for c in range(conv_out.shape[1]):

                        feature_map = conv_out[t, c]

                        # ========================
                        # 保存 PNG 图像
                        # ========================
                        plt.figure()
                        plt.imshow(feature_map, cmap="viridis")
                        plt.colorbar()
                        plt.title(f"Run {count+1} T{t+1} C{c+1}")
                        plt.axis("off")

                        img_path = os.path.join(
                            img_dir,
                            f"run_{count+1}_t{t+1}_c{c+1}.png"
                        )
                        plt.savefig(img_path, bbox_inches="tight")
                        plt.close()

                        # ========================
                        # 保存 TXT 数据
                        # ========================
                        txt_path = os.path.join(
                            txt_dir,
                            f"run_{count+1}_t{t+1}_c{c+1}.txt"
                        )

                        np.savetxt(
                            txt_path,
                            feature_map,
                            fmt="%.6f"
                        )

                count += 1

                if count >= max_samples:
                    print("Saved draw file feature maps (PNG + TXT).")
                    return

    print("Finished processing draw file.")


# =========================
# Train
# =========================
def train_model(model, train_loader, test_loader,
                criterion, optimizer, epochs):

    for epoch in range(epochs):
        model.train()
        correct, total = 0, 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

        acc = 100 * correct / total
        print(f"Epoch {epoch+1}/{epochs}, Train Acc: {acc:.2f}%")

# =========================
# Main
# =========================
if __name__ == "__main__":

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    train_file = "/home/chen/oect_conv/response/weizmann_train_raw.npz"
    test_file = "/home/chen/oect_conv/response/weizmann_test_raw.npz"

    selected_classes = [0,1,2,3]
    batch_size = 16
    epochs = 200
    lr = 1e-4

    train_dataset = WeizmannDataset(
        train_file, selected_classes,
        encoding="none"
    )
    test_dataset = WeizmannDataset(
        test_file, selected_classes,
        encoding="none"
    )

    train_loader = DataLoader(train_dataset,
                              batch_size=batch_size,
                              shuffle=True)
    test_loader = DataLoader(test_dataset,
                             batch_size=batch_size)

    sample, _ = next(iter(train_loader))
    _, T, H, W, C = sample.shape

    model = ClassificationNetworkWithLSTM(
        num_classes=len(selected_classes),
        in_channels=C,
        input_size=(H,W),
        T=T
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_model(model, train_loader, test_loader,
                criterion, optimizer, epochs)

    # =========================
    # freq 模式下额外分析
    # =========================
    visualize_tsne_conv_features(
        model, train_loader,
        "rgb_feature_maps_static/tsne_conv_freq_train.png"
    )

    visualize_pca_conv_features(
        model, train_loader,
        "rgb_feature_maps_static/pca_conv_freq_train.png"
    )

    export_run_class_feature_maps(
        model,
        "/home/chen/oect_conv/response/weizmann_draw_samples_static.npz",
        run_label=1,
        encoding="none",
        max_samples=4
    )

    print("All analysis complete.")