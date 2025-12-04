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

class ClassificationNetwork(nn.Module):
    def __init__(self, num_classes):
        """
        定义分类网络，包括三端器件卷积层和两层全连接层。
        
        Args:
            num_classes (int): 分类类别数。
        """
        super(ClassificationNetwork, self).__init__()
        self.conv = ThreeTerminalConvolution(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(16 * 64 * 64, 128)  # 假设输入尺寸为 (128, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # 输入形状: (N, T, H, W, C=1)，先合并时间维度 T 和通道维度 C
        batch_size, T, H, W, C = x.shape
        x = x.view(batch_size * T, C, H, W)  # (N*T, C, H, W)
        
        # 三端卷积层
        x = self.conv(x)  # (N*T, out_channels, H, W)
        x = self.pool(torch.relu(x))  # (N*T, out_channels, H//2, W//2)
        
        # 展平并整合时间维度
        x = x.view(batch_size, T, -1)  # (N, T, feature_dim)
        x = torch.mean(x, dim=1)  # 对时间维度取平均 (N, feature_dim)
        
        # 全连接层
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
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

def load_data(train_file, test_file, selected_classes, batch_size):
    train_dataset = WeizmannDataset(train_file, selected_classes)
    test_dataset = WeizmannDataset(test_file, selected_classes)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

def train_model(model, train_loader, criterion, optimizer, num_epochs, test_loader=None):
    model.train()
    train_losses = []  # 记录训练损失
    train_accuracies = []  # 记录训练正确率
    test_accuracies = []  # 记录测试正确率

    for epoch in range(num_epochs):
        total_loss = 0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        # 计算训练损失和准确率
        train_loss = total_loss / len(train_loader)
        train_accuracy = 100 * correct / total
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {train_loss:.4f}, Accuracy: {train_accuracy:.2f}%")

        # 计算测试集准确率（如果提供了测试集）
        if test_loader:
            test_accuracy = test_model(model, test_loader)
            test_accuracies.append(test_accuracy)

    return train_losses, train_accuracies, test_accuracies

def test_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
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

def export_sample_conv_output(model, sample, save_path="conv_output.txt"):
    """
    导出单个样本在卷积层后的输出结果，并保存为 .txt 文件。
    
    Args:
        model (nn.Module): PyTorch 模型
        sample (torch.Tensor): 单个输入样本，形状为 (T, H, W, C)
        save_path (str): 保存文件路径，默认为 "conv_output.txt"
    """
    model.eval()  # 设置模型为评估模式

    with torch.no_grad():
        # 调整样本维度以适应模型输入 (1, T, H, W, C)
        sample = sample.unsqueeze(0).to(device)

        # 展开时间维度和通道维度 (N * T, C, H, W)
        batch_size, T, H, W, C = sample.shape
        sample = sample.view(batch_size * T, C, H, W)

        # 获取卷积层的输出
        conv_output = model.conv(sample)

        # 如果需要，还可以对卷积结果进行激活函数或池化层处理
        # conv_output = torch.relu(conv_output)
        # conv_output = model.pool(conv_output)

        # 将输出转换为 NumPy 数组并保存
        conv_output_np = conv_output.cpu().numpy()
        with open(save_path, "w") as f:
            f.write(f"Shape: {conv_output_np.shape}\n")  # 写入输出形状
            f.write("Data:\n")
            f.write(np.array2string(conv_output_np, precision=6, separator=", "))
        print(f"卷积层输出结果已保存到 {save_path}")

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

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    train_file = "/home/chen/oect_conv/response/weizmann_train_diff.npz"
    test_file = "/home/chen/oect_conv/response/weizmann_test_diff.npz"
    selected_classes = [0, 1, 2, 3]
    batch_size = 16
    num_epochs = 100
    learning_rate = 0.000001
    num_classes = len(selected_classes)

    train_loader, test_loader = load_data(train_file, test_file, selected_classes, batch_size)

    model = ClassificationNetwork(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_losses, train_accuracies, test_accuracies = train_model(
        model, train_loader, criterion, optimizer, num_epochs, test_loader=test_loader
    )

    # 绘制学习曲线
    # plot_metrics(train_losses, train_accuracies, test_accuracies)
    
    torch.save(model.state_dict(),  'oect_conv.pth')
    # save_weights_to_txt(model, save_path = "model_weights.txt")
    
    # 从数据加载器中选取一个样本
    sample, label = next(iter(test_loader))
    sample = sample[0]  # 选取第一个样本

    # 导出该样本经过卷积层后的结果
    # export_sample_conv_output(model, sample, save_path="sample_conv_output.txt")
    # export_sample_conv_images(model, sample, save_dir="conv_images")
    # 可视化 PCA 特征 (使用完整数据集)
    # visualize_pca_features_full_dataset(model, train_loader, layer_name="conv", device=device)
    # visualize_tsne_features_full_dataset(model, train_loader,batch_size, device=device)
    class_names = ["jack", "run", "skip", "walk"]  # 替换为实际类别名称
    # plot_confusion_matrix(model, test_loader, class_names, normalize=True)
    
    