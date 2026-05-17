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

# ===============================
# Device
# ===============================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ===============================
# Dataset
# ===============================
class WeizmannDataset(Dataset):
    def __init__(self, data_file, selected_classes=None,
                 encoding="none",
                 max_pulses=10,
                 bin_threshold=None):

        data = np.load(data_file)
        samples = data["data"]      # (N, T, H, W, C)
        labels = data["labels"]

        if selected_classes is not None:
            mask = np.isin(labels, selected_classes)
            samples = samples[mask]
            labels = labels[mask]

        # normalize
        min_v = samples.min()
        max_v = samples.max()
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
            pulses = np.rint(samples * max_pulses).astype(int)
            encoded_samples = np.zeros_like(samples, dtype=np.float32)
            for t in range(T):
                encoded_samples[:, t] = (pulses[:, t] > t).astype(np.float32)
        else:
            raise ValueError("Unknown encoding")

        label_encoder = LabelEncoder()
        labels = label_encoder.fit_transform(labels)

        self.samples = torch.from_numpy(encoded_samples).float()
        self.labels = torch.from_numpy(labels).long()
        self.label_encoder = label_encoder

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]


# ===============================
# Model
# ===============================
class ThreeTerminalConvolution(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels, 3, 3)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.kaiming_uniform_(self.weight, nonlinearity='relu')

    def forward(self, x):
        return F.conv2d(x, self.weight, self.bias, padding=1)


class ClassificationNetworkWithLSTM(nn.Module):
    def __init__(self, num_classes, in_channels,
                 input_size, T):

        super().__init__()

        self.conv = ThreeTerminalConvolution(in_channels, 16)
        self.pool = nn.MaxPool2d(2)

        H, W = input_size
        dummy = torch.zeros(T, in_channels, H, W)
        dummy = self.pool(torch.relu(self.conv(dummy)))
        self.feature_dim = dummy.numel() // T

        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=128,
            batch_first=True
        )

        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        B, T, H, W, C = x.shape
        x = x.view(B*T, C, H, W)
        x = self.pool(torch.relu(self.conv(x)))
        x = x.view(B, T, -1)
        lstm_out, _ = self.lstm(x)
        x = lstm_out[:, -1, :]
        return self.fc(x)


# ===============================
# Training
# ===============================
def train_model(model, train_loader, test_loader,
                epochs, lr):

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            _, pred = torch.max(outputs, 1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)

        train_acc = 100 * correct / total
        print(f"Epoch {epoch+1}/{epochs} "
              f"Train Acc: {train_acc:.2f}%")

        test_model(model, test_loader)


def test_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, pred = torch.max(outputs, 1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)

    acc = 100 * correct / total
    print(f"Test Acc: {acc:.2f}%")
    return acc


# ===============================
# Visualization
# ===============================
def visualize_tsne(model, loader, save_dir):

    model.eval()
    feats = []
    labels = []

    with torch.no_grad():
        for inputs, lbls in loader:
            inputs = inputs.to(device)
            B, T, H, W, C = inputs.shape
            x = inputs.view(B*T, C, H, W)
            conv_out = model.pool(torch.relu(model.conv(x)))
            conv_out = conv_out.view(B, T, -1)
            conv_feat = conv_out.mean(dim=1)

            feats.append(conv_feat.cpu().numpy())
            labels.extend(lbls.numpy())

    feats = np.concatenate(feats)
    labels = np.array(labels)

    tsne = TSNE(n_components=2, random_state=42)
    feats_2d = tsne.fit_transform(feats)

    plt.figure()
    scatter = plt.scatter(feats_2d[:,0],
                          feats_2d[:,1],
                          c=labels,
                          cmap='viridis')
    plt.colorbar(scatter)
    plt.title("Conv Feature t-SNE")
    plt.savefig(os.path.join(save_dir, "tsne.png"))
    plt.close()


def visualize_pca(model, loader, save_dir):

    model.eval()
    feats = []
    labels = []

    with torch.no_grad():
        for inputs, lbls in loader:
            inputs = inputs.to(device)
            B, T, H, W, C = inputs.shape
            x = inputs.view(B*T, C, H, W)
            conv_out = model.pool(torch.relu(model.conv(x)))
            conv_out = conv_out.view(B, T, -1)
            conv_feat = conv_out.mean(dim=1)

            feats.append(conv_feat.cpu().numpy())
            labels.extend(lbls.numpy())

    feats = np.concatenate(feats)
    labels = np.array(labels)

    pca = PCA(n_components=2)
    feats_2d = pca.fit_transform(feats)

    plt.figure()
    scatter = plt.scatter(feats_2d[:,0],
                          feats_2d[:,1],
                          c=labels,
                          cmap='viridis')
    plt.colorbar(scatter)
    plt.title("Conv Feature PCA")
    plt.savefig(os.path.join(save_dir, "pca.png"))
    plt.close()


# ===============================
# Run feature map export
# ===============================
def export_run_feature_maps(model,
                            draw_file_path,
                            run_label=0,
                            encoding="freq",
                            max_samples=3,
                            base_dir="results/encoding"):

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

# ===============================
# Main
# ===============================
if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    train_file = "/home/chen/oect_conv/response/weizmann_train_diff.npz"
    test_file  = "/home/chen/oect_conv/response/weizmann_test_diff.npz"

    selected_classes = [0,1,2,3]
    batch_size = 16
    epochs = 200
    lr = 1e-4

    encodings = [
        ("none", {"encoding":"none"}),
        ("freq", {"encoding":"freq", "max_pulses":10}),
        ("bin",  {"encoding":"bin",  "bin_threshold":0.5})
    ]

    # get input shape
    tmp_dataset = WeizmannDataset(train_file,
                                  selected_classes,
                                  encoding="none")
    tmp_loader = DataLoader(tmp_dataset,
                            batch_size=1)
    sample,_ = next(iter(tmp_loader))
    _, T, H, W, C = sample.shape

    for enc_name, enc_kwargs in encodings:

        print(f"\n===== Encoding: {enc_name} =====")

        save_dir = os.path.join("results",
                                enc_name)
        os.makedirs(save_dir,
                    exist_ok=True)

        train_dataset = WeizmannDataset(
            train_file,
            selected_classes,
            **enc_kwargs
        )

        test_dataset = WeizmannDataset(
            test_file,
            selected_classes,
            **enc_kwargs
        )

        train_loader = DataLoader(train_dataset,
                                  batch_size=batch_size,
                                  shuffle=True)

        test_loader = DataLoader(test_dataset,
                                 batch_size=batch_size)

        model = ClassificationNetworkWithLSTM(
            num_classes=len(selected_classes),
            in_channels=C,
            input_size=(H,W),
            T=T
        ).to(device)

        train_model(model,
                    train_loader,
                    test_loader,
                    epochs,
                    lr)

        visualize_tsne(model,
                       train_loader,
                       save_dir)

        visualize_pca(model,
                      train_loader,
                      save_dir)

        # export_run_feature_maps(
        #     model,
        #     train_loader,
        #     class_id=1,
        #     save_dir=os.path.join(save_dir,
        #                           "run_feature_maps")
        # )

        export_run_feature_maps(
            model,
            "/home/chen/oect_conv/response/weizmann_draw_samples_dynamic.npz",
            run_label=1,
            encoding=enc_name,
            max_samples=4,
            base_dir=save_dir
        )

    print("\n✅ 所有 encoding 训练和可视化完成")