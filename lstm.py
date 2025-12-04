import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt  # 用于绘制图像
import os
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
# 设置设备
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class WeizmannDataset(Dataset):
    def __init__(self, data_file, selected_classes):
        """
        初始化数据集，从指定文件中加载数据并筛选类别。
        
        Args:
            data_file (str): 预处理好的 .npz 数据文件路径。
            selected_classes (List[int]): 要筛选的类别标签列表。
        """
        data = np.load(data_file)
        self.samples = data['data']  # 输入样本 (N, T, H, W, C)
        self.labels = data['labels']  # 样本标签 (N,)
        
        # 将标签映射到 [0, C-1]
        label_encoder = LabelEncoder()
        self.labels = label_encoder.fit_transform(self.labels)
        
        # 转换为 PyTorch 张量
        self.samples = torch.from_numpy(self.samples).float()  # 转为 float
        self.labels = torch.from_numpy(self.labels).long()  # 转为 long
        
    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]

class ThreeTerminalConvolution(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True):
        super(ThreeTerminalConvolution, self).__init__()
        
        # 定义卷积核权重
        self.weight = nn.Parameter(torch.Tensor(out_channels, in_channels // groups, kernel_size, kernel_size))
        
        # 定义偏置（可选）
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        
        # 初始化权重和偏置
        nn.init.kaiming_uniform_(self.weight, mode='fan_in', nonlinearity='relu')
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        
        # 定义卷积参数
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        
    def forward(self, x):
        output = nn.functional.conv2d(x, self.weight, stride=self.stride, padding=self.padding)
        # 获取输入和权重的形状
        # batch_size, in_channels, height, width = x.shape
        # out_channels, _, kernel_size, _ = self.weight.shape
        
        # # 计算输出形状
        # output_height = (height + 2 * self.padding - self.dilation * (kernel_size - 1) - 1) // self.stride + 1
        # output_width = (width + 2 * self.padding - self.dilation * (kernel_size - 1) - 1) // self.stride + 1
        
        # # 初始化输出张量
        # output = torch.zeros(batch_size, out_channels, output_height, output_width, device=x.device)
        
        # # 进行卷积操作
        # for i in range(output_height):
        #     for j in range(output_width):
        #         # 提取输入图像的局部区域
        #         h_start = i * self.stride
        #         h_end = h_start + kernel_size
        #         w_start = j * self.stride
        #         w_end = w_start + kernel_size
                
        #         x_local = x[:, :, h_start:h_end, w_start:w_end]
                
        #         # 使用三端器件函数计算输出
        #         drain = 1.8e-4 * torch.exp(-7.2 * self.weight) * (x_local ** (-0.72))
                
        #         # 对输出进行求和（相当于卷积操作）
        #         output[:, :, i, j] = torch.sum(drain, dim=(2, 3))
        
        # # 添加偏置
        # if self.bias is not None:
        #     output += self.bias.view(1, -1, 1, 1)
        
        return output

class ClassificationNetworkWithLSTM(nn.Module):
    def __init__(self, num_classes):
        """
        定义分类网络，包括三端器件卷积层、LSTM 和全连接层。
        
        Args:
            num_classes (int): 分类类别数。
        """
        super(ClassificationNetworkWithLSTM, self).__init__()
        
        # 卷积层
        self.conv = ThreeTerminalConvolution(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # LSTM 层
        self.lstm_input_dim = 16 * 64 * 64  # 卷积输出的特征维度 (H//2 * W//2 * out_channels)
        self.lstm_hidden_dim = 128  # LSTM 隐状态维度
        self.lstm_num_layers = 1  # LSTM 层数
        self.lstm = nn.LSTM(input_size=self.lstm_input_dim, hidden_size=self.lstm_hidden_dim, num_layers=self.lstm_num_layers, batch_first=True)
        
        # 全连接层
        self.fc = nn.Linear(self.lstm_hidden_dim, num_classes)

    def forward(self, x):
        """
        前向传播方法。
        
        输入形状: (N, T, H, W, C=1)
        输出形状: (N, num_classes)
        """
        batch_size, T, H, W, C = x.shape
        
        # 合并时间维度和批次维度
        x = x.view(batch_size * T, C, H, W)  # (N*T, C, H, W)
        
        # 卷积层
        x = self.conv(x)  # (N*T, out_channels, H, W)
        x = self.pool(torch.relu(x))  # (N*T, out_channels, H//2, W//2)
        
        # 展平空间维度并恢复时间维度
        x = x.view(batch_size, T, -1)  # (N, T, feature_dim)
        
        # LSTM 层
        lstm_out, (h_n, c_n) = self.lstm(x)  # lstm_out: (N, T, hidden_dim)
        
        # 取 LSTM 的最后一个时间步的输出
        x = lstm_out[:, -1, :]  # (N, hidden_dim)
        
        # 全连接层
        x = self.fc(x)  # (N, num_classes)
        
        return x

def visualize_tsne_features_full_dataset(model, data_loader, batch_size, device):
    """
    可视化训练数据中所有样本输入前和经过卷积层后的 t-SNE 降维特征。
    
    Args:
        model (nn.Module): 已训练的模型。
        data_loader (DataLoader): 数据加载器。
        layer_name (str): 要提取特征的层名称。
        device (torch.device): 设备 (CPU/GPU)。
    """
    # 提取样本输入前的原始数据
    original_features = []
    labels = []
    
    outputs_layer1 = []
    labels = []
    for images, lbls in data_loader:
        images = images.to(device)
        original_features.append(images.cpu().numpy())
        batch_size, T, H, W, C = images.shape
        images = images.view(batch_size * T, C, H, W) 
        output_layer1 = model.conv(images).detach().cpu().numpy()
        output_2d_layer1 = np.reshape(output_layer1, (output_layer1.shape[0], -1))
        outputs_layer1.append(output_2d_layer1)
        labels.extend(lbls.numpy())
    outputs_layer1 = np.concatenate(outputs_layer1)
    outputs_layer1 = outputs_layer1.reshape(72, 4, -1)
    outputs_layer1 = outputs_layer1.mean(axis=1)
    original_features = np.concatenate(original_features)
    # reshaped_feature = original_features.reshape(-1, original_features.shape[-1])
    # pca = PCA(n_components=2)
    # outputs_pca = pca.fit_transform(outputs)
    tsne = TSNE(n_components=2)
    # original_tsne = tsne.fit_transform(reshaped_feature)
    outputs_tsne_layer1 = tsne.fit_transform(outputs_layer1)
    
    plt.clf()
    # scatter = plt.scatter(outputs_pca[:, 0], outputs_pca[:, 1], c=labels, cmap='viridis')
    scatter = plt.scatter(outputs_tsne_layer1[:, 0], outputs_tsne_layer1[:, 1], c=labels, cmap='viridis')
    plt.legend(*scatter.legend_elements())
    plt.savefig('tsne_layer1.png')
    plt.savefig('tsne_layer1.svg', format='svg')
    plt.savefig("tsne_layer1.pdf", transparent=True)
    plt.clf()
    # scatter = plt.scatter(outputs_pca[:, 0], outputs_pca[:, 1], c=labels, cmap='viridis')
    # scatter = plt.scatter(original_tsne[:, 0], original_tsne[:, 1], c=labels, cmap='viridis')
    # plt.legend(*scatter.legend_elements())
    # plt.savefig('tsne_ori.png')
    # plt.savefig('tsne_ori.svg', format='svg')
    # plt.savefig("tsne_ori.pdf", transparent=True)
    return

def visualize_pca_features_full_dataset(model, data_loader, layer_name, device):
    """
    可视化训练数据中所有样本输入前和经过卷积层后的 PCA 降维特征。
    
    Args:
        model (nn.Module): 已训练的模型。
        data_loader (DataLoader): 数据加载器。
        layer_name (str): 要提取特征的层名称。
        device (torch.device): 设备 (CPU/GPU)。
    """
    # 提取样本输入前的原始数据
    original_features = []
    labels = []

    # 提取第一层卷积后的特征
    conv_features = []

    # 注册钩子以获取第一层卷积的输出
    def hook_fn(module, input, output):
        conv_features.append(output.detach().cpu().numpy())  # 使用 detach 避免梯度计算

    # 获取第一层卷积层
    conv_layer = dict(model.named_modules())[layer_name]
    hook = conv_layer.register_forward_hook(hook_fn)

    # 获取数据
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            # 提取原始输入特征
            original_features.append(inputs.cpu().numpy())
            labels.extend(targets.cpu().numpy())

            # 前向传播，触发钩子
            _ = model(inputs)

    # 取消钩子
    hook.remove()

    # 转换为 numpy 数组
    original_features = np.concatenate(original_features, axis=0)
    conv_features = np.concatenate(conv_features, axis=0)
    labels = np.array(labels)

    # 展平特征以便 PCA
    original_features_flat = original_features.reshape(original_features.shape[0], -1)
    conv_features_flat = conv_features.reshape(conv_features.shape[0], -1)

    # 应用 PCA
    pca = PCA(n_components=2)
    original_pca = pca.fit_transform(original_features_flat)
    conv_pca = pca.fit_transform(conv_features_flat)

    # 绘制 PCA 可视化
    plt.figure(figsize=(12, 6))

    # 原始特征的 PCA
    plt.subplot(1, 2, 1)
    scatter = plt.scatter(original_pca[:, 0], original_pca[:, 1], c=labels, cmap='viridis', alpha=0.7)
    plt.colorbar(scatter)
    plt.title("PCA of Original Features (Train Data)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    # 第一层卷积特征的 PCA
    plt.subplot(1, 2, 2)
    scatter = plt.scatter(conv_pca[:, 0], conv_pca[:, 1], c=labels, cmap='viridis', alpha=0.7)
    plt.colorbar(scatter)
    plt.title("PCA of Conv Layer Features (Train Data)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    plt.tight_layout()
    plt.savefig("pca_features_full_dataset.png")
    plt.show()

def plot_confusion_matrix(model, dataloader, class_names, normalize=False):
    """
    绘制混淆矩阵
    
    Args:
        model (nn.Module): 训练好的模型
        dataloader (DataLoader): 包含测试数据的 DataLoader
        class_names (list): 类别名称列表
        normalize (bool): 是否标准化混淆矩阵
    """
    model.eval()  # 切换到评估模式
    all_preds = []  # 存储所有预测
    all_labels = []  # 存储所有真实标签

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_preds, normalize="true" if normalize else None)

    # 使用 Seaborn 绘制混淆矩阵
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=".2f" if normalize else "d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.title("Confusion Matrix")
    plt.savefig('confusion_matrix.png')
    plt.savefig('confusion_matrix.svg', format='svg')
    plt.savefig("confusion_matrix.pdf", transparent=True)
    plt.show()

def save_weights_to_txt(model, save_path="weights.txt"):
    """
    导出模型的所有权重参数并保存到 .txt 文件中。
    
    Args:
        model (nn.Module): PyTorch 模型
        save_path (str): 保存权重的路径，默认为 "weights.txt"
    """
    with open(save_path, "w") as f:
        for name, param in model.named_parameters():
            if param.requires_grad:
                f.write(f"Layer: {name}\n")  # 写入层名称
                f.write(f"Weights:\n{param.data.cpu().numpy()}\n")  # 写入权重值
                f.write("\n")
    print(f"权重已成功保存到 {save_path}")

def save_weights_as_txt_and_images(weights, epoch, save_dir="weights"):
    """
    Save convolution layer weights as .txt files and visualize them as images.
    
    Args:
        weights (torch.Tensor): Convolution layer weights (out_channels, in_channels, kernel_size, kernel_size).
        epoch (int): Current epoch number.
        save_dir (str): Directory to save the weights and images.
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    # Convert weights to a NumPy array
    weights_np = weights.cpu().detach().numpy()

    # Save weights as a .txt file
    txt_path = os.path.join(save_dir, f"conv_weights_epoch_{epoch+1}.txt")
    with open(txt_path, "w") as f:
        f.write(f"Shape: {weights_np.shape}\n")
        f.write(np.array2string(weights_np, precision=6, separator=", "))
    print(f"Saved weights as .txt: {txt_path}")

    # Save each filter as an image
    out_channels, in_channels, kernel_h, kernel_w = weights_np.shape
    for out_channel in range(out_channels):
        for in_channel in range(in_channels):
            weight_image = weights_np[out_channel, in_channel]
            
            plt.figure()
            plt.imshow(weight_image, cmap="viridis")  # Visualize the kernel as a heatmap
            plt.colorbar()
            plt.title(f"Epoch {epoch+1} - Filter {out_channel+1}, Input {in_channel+1}")
            plt.axis("off")
            
            # Save the image
            image_path = os.path.join(save_dir, f"epoch_{epoch+1}_filter_{out_channel+1}_input_{in_channel+1}.png")
            plt.savefig(image_path, bbox_inches="tight")
            plt.close()
    print(f"Saved weight images for epoch {epoch+1} in {save_dir}")

def load_data(train_file, test_file, selected_classes, batch_size):
    train_dataset = WeizmannDataset(train_file, selected_classes)
    test_dataset = WeizmannDataset(test_file, selected_classes)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

def train_model(model, train_loader, criterion, optimizer, num_epochs, test_loader=None):
    """
    Train the model and record convolution layer weight changes during training.
    
    Args:
        model (nn.Module): The model to train.
        train_loader (DataLoader): DataLoader for training data.
        criterion (nn.Module): Loss function.
        optimizer (optim.Optimizer): Optimizer.
        num_epochs (int): Number of training epochs.
        test_loader (DataLoader, optional): DataLoader for test data.
    
    Returns:
        Tuple[List[float], List[float], List[float]]: Training losses, training accuracies, and test accuracies.
    """
    model.train()  # Ensure model is in training mode
    train_losses = []  # Record training losses
    train_accuracies = []  # Record training accuracies
    test_accuracies = []  # Record test accuracies

    for epoch in range(num_epochs):
        total_loss = 0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        # Compute epoch metrics
        train_loss = total_loss / len(train_loader)
        train_accuracy = 100 * correct / total
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {train_loss:.4f}, Accuracy: {train_accuracy:.2f}%")

        # Save convolution layer weights after each epoch
        # save_weights_as_txt_and_images(model.conv.weight, epoch, save_dir="conv_weights")

        # Evaluate on test data (if provided)
        if test_loader:
            model.eval()  # Switch to evaluation mode
            test_accuracy = test_model(model, test_loader)
            test_accuracies.append(test_accuracy)
            model.train()  # Switch back to training mode

    return train_losses, train_accuracies, test_accuracies

# def visualize_tsne_raw_full_dataset(train_loader, test_loader, save_path="tsne_full_raw.png"):
#     """
#     Visualize t-SNE of the entire dataset (train + test) without passing through the network.

#     Args:
#         train_loader (DataLoader): DataLoader for the training dataset.
#         test_loader (DataLoader): DataLoader for the testing dataset.
#         save_path (str): File path to save the t-SNE plot.
#     """
#     all_features = []
#     all_labels = []

#     # Extract raw data and labels for the training dataset
#     for inputs, labels in train_loader:
#         batch_size, T, H, W, C = inputs.shape
#         inputs_flat = inputs.view(batch_size, -1).numpy()  # Flatten the input
#         all_features.append(inputs_flat)
#         all_labels.extend(labels.numpy())

#     # Extract raw data and labels for the testing dataset
#     for inputs, labels in test_loader:
#         batch_size, T, H, W, C = inputs.shape
#         inputs_flat = inputs.view(batch_size, -1).numpy()  # Flatten the input
#         all_features.append(inputs_flat)
#         all_labels.extend(labels.numpy())

#     # Concatenate all batches
#     all_features = np.concatenate(all_features, axis=0)
#     all_labels = np.array(all_labels)

#     # Apply t-SNE
#     tsne = TSNE(n_components=2, random_state=42)
#     tsne_results = tsne.fit_transform(all_features)

#     # Plot t-SNE results
#     plt.figure(figsize=(10, 8))
#     scatter = plt.scatter(tsne_results[:, 0], tsne_results[:, 1], c=all_labels, cmap="viridis", alpha=0.7)
#     plt.colorbar(scatter, label="Class Labels")
#     plt.title("t-SNE Visualization of Raw Dataset (Train + Test)")
#     plt.xlabel("t-SNE Dimension 1")
#     plt.ylabel("t-SNE Dimension 2")
#     plt.savefig(save_path, format="png", dpi=300)
#     plt.savefig('tsne_full_raw.svg', format='svg')
#     plt.savefig("tsne_full_raw.pdf", transparent=True)
#     plt.show()

def visualize_and_save_tsne_raw_full_dataset(train_loader, test_loader, save_path="tsne_full_raw.png", save_txt="tsne_full_raw.txt"):
    """
    Visualize t-SNE of the entire dataset (train + test) without passing through the network
    and save the t-SNE results to a .txt file.

    Args:
        train_loader (DataLoader): DataLoader for the training dataset.
        test_loader (DataLoader): DataLoader for the testing dataset.
        save_path (str): File path to save the t-SNE plot.
        save_txt (str): File path to save the t-SNE results as a .txt file.
    """
    all_features = []
    all_labels = []

    # Extract raw data and labels for the training dataset
    for inputs, labels in train_loader:
        batch_size, T, H, W, C = inputs.shape
        inputs_flat = inputs.view(batch_size, -1).numpy()  # Flatten the input
        all_features.append(inputs_flat)
        all_labels.extend(labels.numpy())

    # Extract raw data and labels for the testing dataset
    for inputs, labels in test_loader:
        batch_size, T, H, W, C = inputs.shape
        inputs_flat = inputs.view(batch_size, -1).numpy()  # Flatten the input
        all_features.append(inputs_flat)
        all_labels.extend(labels.numpy())

    # Concatenate all batches
    all_features = np.concatenate(all_features, axis=0)
    all_labels = np.array(all_labels)

    # Apply t-SNE
    tsne = TSNE(n_components=2, random_state=42)
    tsne_results = tsne.fit_transform(all_features)

    # Save t-SNE results to a .txt file
    with open(save_txt, "w") as f:
        f.write("t-SNE Results (2D Coordinates and Labels):\n")
        f.write("X-Dimension\tY-Dimension\tLabel\n")
        for i in range(len(tsne_results)):
            f.write(f"{tsne_results[i, 0]:.6f}\t{tsne_results[i, 1]:.6f}\t{all_labels[i]}\n")
    print(f"t-SNE results saved to {save_txt}")

    # Plot t-SNE results
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(tsne_results[:, 0], tsne_results[:, 1], c=all_labels, cmap="viridis", alpha=0.7)
    plt.colorbar(scatter, label="Class Labels")
    plt.title("t-SNE Visualization of Raw Dataset (Train + Test)")
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.savefig(save_path, format="png", dpi=300)
    plt.show()

def test_model(model, test_loader):
    model.eval()  # 确保模型处于评估模式
    correct = 0
    total = 0
    with torch.no_grad():  # 禁用梯度计算，节省内存
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")
    return accuracy

def plot_metrics(train_losses, train_accuracies, test_accuracies):
    epochs = range(1, len(train_losses) + 1)

    # # 绘制损失曲线
    # plt.figure(figsize=(12, 6))
    # plt.subplot(1, 2, 1)
    # plt.plot(epochs, train_losses, label='Train Loss', marker='o')
    # plt.title('Loss Curve')
    # plt.xlabel('Epochs')
    # plt.ylabel('Loss')
    # plt.legend()

    # 绘制准确率曲线
    # plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accuracies, label='Train Accuracy')
    if test_accuracies:
        plt.plot(epochs, test_accuracies, label='Test Accuracy')
    plt.title('Accuracy Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.savefig('weizmamm.png')
    plt.tight_layout()
    plt.show()

def export_sample_conv_output_by_time_and_channel(model, sample, save_dir="conv_output"):
    """
    导出单个样本在卷积层后的输出结果，并按时间帧和通道分别保存为 .txt 文件。
    
    Args:
        model (nn.Module): PyTorch 模型
        sample (torch.Tensor): 单个输入样本，形状为 (T, H, W, C)
        save_dir (str): 保存文件的目录路径，默认为 "conv_output"
    """
    import os

    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)

    model.eval()  # 设置模型为评估模式

    with torch.no_grad():
        # 调整样本维度以适应模型输入 (1, T, H, W, C)
        sample = sample.unsqueeze(0).to(device)

        # 展开时间维度和通道维度 (N * T, C, H, W)
        batch_size, T, H, W, C = sample.shape
        sample = sample.view(batch_size * T, C, H, W)

        # 获取卷积层的输出
        conv_output = model.conv(sample)

        # 将输出转换为 NumPy 数组
        conv_output_np = conv_output.cpu().numpy()

        # 遍历时间帧 (T) 和通道 (C)
        for t in range(conv_output_np.shape[0]):  # 遍历时间帧
            for c in range(conv_output_np.shape[1]):  # 遍历通道
                # 提取每个时间帧、每个通道的特征图
                feature_map = conv_output_np[t, c]

                # 设置保存路径
                txt_file_path = os.path.join(save_dir, f"time_{t+1}_channel_{c+1}.txt")

                # 保存特征图为 .txt 文件
                np.set_printoptions(threshold=np.inf, linewidth=200)  # 确保完整输出，不省略
                with open(txt_file_path, "w") as f:
                    f.write(f"Shape: {feature_map.shape}\n")  # 写入特征图的形状
                    f.write("Data:\n")
                    f.write(np.array2string(feature_map, precision=6, separator=", "))  # 写入特征图数据
                print(f"保存特征图到文件: {txt_file_path}")

    print(f"所有特征图已保存到目录: {save_dir}")

def export_sample_conv_images(model, sample, save_dir="conv_images"):
    """
    导出单个样本在卷积层后的输出结果，并将每个通道的特征图保存为图片。
    
    Args:
        model (nn.Module): PyTorch 模型
        sample (torch.Tensor): 单个输入样本，形状为 (T, H, W, C)
        save_dir (str): 保存图片的文件夹路径，默认为 "conv_images"
    """
    import os
    os.makedirs(save_dir, exist_ok=True)  # 创建保存目录

    model.eval()  # 设置模型为评估模式

    with torch.no_grad():
        # 调整样本维度以适应模型输入 (1, T, H, W, C)
        sample = sample.unsqueeze(0).to(device)

        # 展开时间维度和通道维度 (N * T, C, H, W)
        batch_size, T, H, W, C = sample.shape
        sample = sample.view(batch_size * T, C, H, W)

        # 获取卷积层的输出
        conv_output = model.conv(sample)

        # 将输出转换为 NumPy 数组
        conv_output_np = conv_output.cpu().numpy()

        # 遍历时间帧 (T) 和通道 (C)
        for t in range(conv_output_np.shape[0]):  # 时间帧
            for c in range(conv_output_np.shape[1]):  # 通道
                # 提取单个通道的特征图
                feature_map = conv_output_np[t, c]

                # 绘制特征图并保存
                plt.figure()
                plt.imshow(feature_map, cmap="viridis")  # 使用 viridis 颜色图
                plt.colorbar()
                plt.title(f"Time {t+1} - Channel {c+1}")
                plt.axis("off")

                # 保存图片
                save_path = os.path.join(save_dir, f"conv_t{t+1}_c{c+1}.png")
                plt.savefig(save_path, bbox_inches="tight")
                plt.close()

    print(f"卷积层输出特征图已保存到目录: {save_dir}")

def compute_conv_flops(conv_layer, input_shape):
    """
    计算单个卷积层的 FLOPs。
    
    Args:
        conv_layer (ThreeTerminalConvolution): 自定义卷积层
        input_shape (tuple): 输入张量的形状 (N, C_in, H_in, W_in)
    
    Returns:
        flops (int): 卷积层的 FLOPs
    """
    N, Cin, H_in, W_in = input_shape
    Cout = conv_layer.weight.shape[0]
    K = conv_layer.weight.shape[2]  # 卷积核大小 (假设 K=K_h=K_w)
    
    # 从自定义卷积层中获取 stride 和 padding
    stride = conv_layer.stride if isinstance(conv_layer.stride, int) else conv_layer.stride[0]
    padding = conv_layer.padding if isinstance(conv_layer.padding, int) else conv_layer.padding[0]

    # 计算输出特征图的高度和宽度
    H_out = (H_in + 2 * padding - K) // stride + 1
    W_out = (W_in + 2 * padding - K) // stride + 1

    # 计算 FLOPs
    flops_per_sample = 2 * Cout * (Cin / conv_layer.groups) * H_out * W_out * (K * K)
    total_flops = flops_per_sample * N  # 总 FLOPs
    return total_flops

def compute_test_loader_flops(model, test_loader, device):
    """
    统计整个 test_loader 的卷积层 FLOPs。
    
    Args:
        model (nn.Module): 模型
        test_loader (DataLoader): 测试数据加载器
        device (torch.device): 设备 (CPU/GPU)
    
    Returns:
        total_flops (int): 测试数据上的总 FLOPs
    """
    model.eval()  # 评估模式
    total_flops = 0

    with torch.no_grad():
        for inputs, _ in test_loader:
            inputs = inputs.to(device)  # 将输入数据移动到设备上

            # 获取每个时间帧的卷积输入
            batch_size, T, H, W, C = inputs.shape
            conv_input = inputs.view(batch_size * T, C, H, W)  # (N*T, C, H, W)

            # 计算卷积 FLOPs
            conv_layer = model.conv  # 获取模型中的卷积层
            flops = compute_conv_flops(conv_layer, conv_input.shape)
            total_flops += flops

    print(f"Total FLOPs for test loader: {total_flops / 1e9:.2f} GFLOPs")
    return total_flops

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    train_file = "/home/chen/oect_conv/response/weizmann_train_diff.npz"
    test_file = "/home/chen/oect_conv/response/weizmann_test_diff.npz"
    selected_classes = [0, 1, 2, 3]
    batch_size = 16
    num_epochs = 100
    learning_rate = 0.0001
    num_classes = len(selected_classes)

    train_loader, test_loader = load_data(train_file, test_file, selected_classes, batch_size)

    # visualize_tsne_raw_full_dataset(train_loader, test_loader, save_path="tsne_full_raw.png")
    visualize_and_save_tsne_raw_full_dataset(train_loader, test_loader, save_path="tsne_full_raw.png", save_txt="tsne_full_raw.txt")

    model = ClassificationNetworkWithLSTM(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_losses, train_accuracies, test_accuracies = train_model(
        model, train_loader, criterion, optimizer, num_epochs, test_loader=test_loader
    )

    # 绘制学习曲线
    # plot_metrics(train_losses, train_accuracies, test_accuracies)
    
    # torch.save(model.state_dict(),  'oect_conv.pth')
    # save_weights_to_txt(model, save_path = "model_weights.txt")
    
    # 从数据加载器中选取一个样本
    sample, label = next(iter(test_loader))
    sample = sample[0]  # 选取第一个样本
    # compute_test_loader_flops(model, test_loader, device)
    # 导出该样本经过卷积层后的结果
    # export_sample_conv_output_by_time_and_channel(model, sample)
    # export_sample_conv_images(model, sample, save_dir="conv_images")
    # 可视化 PCA 特征 (使用完整数据集)
    # visualize_pca_features_full_dataset(model, train_loader, layer_name="conv", device=device)
    # visualize_tsne_features_full_dataset(model, train_loader,batch_size, device=device)
    # class_names = ["jack", "run", "skip", "walk"]  # 替换为实际类别名称
    # plot_confusion_matrix(model, test_loader, class_names, normalize=True)
    
    