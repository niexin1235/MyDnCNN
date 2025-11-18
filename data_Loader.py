import os
import glob
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
import urllib.request
import tarfile
import shutil
import random


class BSD300DataLoader:
    """
    BSD300数据集加载器，专门用于DnCNN图像去噪任务
    """

    def __init__(self, data_root="./data", img_size=128, noise_level=25, batch_size=16, num_workers=2):
        """
        初始化BSD300数据加载器

        参数:
            data_root: 数据根目录
            img_size: 图像尺寸
            noise_level: 噪声水平
            batch_size: 批大小
            num_workers: 数据加载工作进程数
        """
        self.data_root = data_root
        self.img_size = img_size
        self.noise_level = noise_level
        self.batch_size = batch_size
        self.num_workers = num_workers

        # 确保数据集存在
        self._ensure_dataset()

        # 创建数据变换
        self.train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(10),
        ])

        self.val_transform = None  # 验证集不需要数据增强

    def _ensure_dataset(self):
        """确保BSD300数据集已下载并准备就绪"""
        # 检查数据集是否存在
        train_dir = os.path.join(self.data_root, "train")
        val_dir = os.path.join(self.data_root, "val")
        test_dir = os.path.join(self.data_root, "test")

        # 如果数据集目录不存在或为空，则下载数据集
        if not os.path.exists(train_dir) or len(os.listdir(train_dir)) == 0:
            print("BSD300数据集不存在或为空，开始下载和准备...")
            self._download_and_prepare_bsd300()
        else:
            print("BSD300数据集已存在")

        # 打印数据集统计信息
        self._print_dataset_stats()

    def _download_and_prepare_bsd300(self):
        """下载并准备BSD300数据集"""
        # 创建目录结构
        os.makedirs(os.path.join(self.data_root, "train"), exist_ok=True)
        os.makedirs(os.path.join(self.data_root, "val"), exist_ok=True)
        os.makedirs(os.path.join(self.data_root, "test"), exist_ok=True)

        # BSD300数据集URL
        bsd300_url = "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/BSDS300-images.tgz"
        bsd300_tar_path = os.path.join(self.data_root, "BSDS300-images.tgz")

        # 下载数据集
        if not os.path.exists(bsd300_tar_path):
            print("下载BSD300数据集...")
            try:
                urllib.request.urlretrieve(bsd300_url, bsd300_tar_path)
                print("下载完成!")
            except Exception as e:
                print(f"下载失败: {e}")
                print("请手动下载数据集并放置在 data/ 目录下")
                return False

        # 解压文件
        print("解压数据集...")
        try:
            with tarfile.open(bsd300_tar_path, 'r:gz') as tar:
                tar.extractall(self.data_root)
            print("解压完成!")
        except Exception as e:
            print(f"解压失败: {e}")
            return False

        # 组织数据
        bsd300_dir = os.path.join(self.data_root, "BSDS300")
        images_dir = os.path.join(bsd300_dir, "images")

        # 训练集和测试集目录
        train_source_dir = os.path.join(images_dir, "train")
        test_source_dir = os.path.join(images_dir, "test")

        # 目标目录
        train_target_dir = os.path.join(self.data_root, "train")
        val_target_dir = os.path.join(self.data_root, "val")
        test_target_dir = os.path.join(self.data_root, "test")

        # 复制训练图像
        print("准备训练数据...")
        train_images = glob.glob(os.path.join(train_source_dir, "*.jpg"))
        for img_path in train_images:
            shutil.copy2(img_path, train_target_dir)

        # 复制测试图像
        print("准备测试数据...")
        test_images = glob.glob(os.path.join(test_source_dir, "*.jpg"))
        for img_path in test_images:
            shutil.copy2(img_path, test_target_dir)

        # 从训练集中划分一部分作为验证集
        print("准备验证数据...")
        all_train_images = glob.glob(os.path.join(train_target_dir, "*.jpg"))
        num_val = int(len(all_train_images) * 0.2)  # 20%作为验证集

        # 随机选择验证图像
        random.seed(42)
        val_indices = random.sample(range(len(all_train_images)), num_val)

        for idx in val_indices:
            img_path = all_train_images[idx]
            img_name = os.path.basename(img_path)
            shutil.move(img_path, os.path.join(val_target_dir, img_name))

        print(f"数据集准备完成!")
        print(f"训练集: {len(glob.glob(os.path.join(train_target_dir, '*.jpg')))} 张图像")
        print(f"验证集: {len(glob.glob(os.path.join(val_target_dir, '*.jpg')))} 张图像")
        print(f"测试集: {len(glob.glob(os.path.join(test_target_dir, '*.jpg')))} 张图像")

        return True

    def _print_dataset_stats(self):
        """打印数据集统计信息"""
        print("\n数据集统计信息:")

        for split in ["train", "val", "test"]:
            split_dir = os.path.join(self.data_root, split)
            images = glob.glob(os.path.join(split_dir, "*.jpg"))

            if not images:
                print(f"{split} 目录中没有找到图像")
                continue

            # 计算图像尺寸统计
            widths = []
            heights = []

            for img_path in images[:5]:  # 只检查前5张图像以节省时间
                with Image.open(img_path) as img:
                    width, height = img.size
                    widths.append(width)
                    heights.append(height)

            print(f"\n{split} 集:")
            print(f"  图像数量: {len(images)}")
            if widths:
                print(f"  宽度范围: {min(widths)} - {max(widths)}")
                print(f"  高度范围: {min(heights)} - {max(heights)}")
                print(f"  平均尺寸: {np.mean(widths):.1f} x {np.mean(heights):.1f}")

    def get_data_loaders(self):
        """
        获取训练、验证和测试数据加载器

        返回:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            test_loader: 测试数据加载器
        """
        # 创建数据集
        train_dataset = BSD300Dataset(
            data_dir=os.path.join(self.data_root, "train"),
            img_size=self.img_size,
            noise_level=self.noise_level,
            transform=self.train_transform,
            train=True
        )

        val_dataset = BSD300Dataset(
            data_dir=os.path.join(self.data_root, "val"),
            img_size=self.img_size,
            noise_level=self.noise_level,
            transform=self.val_transform,
            train=False
        )

        test_dataset = BSD300Dataset(
            data_dir=os.path.join(self.data_root, "test"),
            img_size=self.img_size,
            noise_level=self.noise_level,
            transform=self.val_transform,
            train=False
        )

        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=1,  # 测试时通常使用批大小为1
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )

        return train_loader, val_loader, test_loader


class BSD300Dataset(Dataset):
    """
    BSD300数据集类
    """

    def __init__(self, data_dir, img_size=128, noise_level=25, transform=None, train=True):
        """
        初始化BSD300数据集

        参数:
            data_dir: 数据目录
            img_size: 图像尺寸
            noise_level: 噪声水平
            transform: 数据变换
            train: 是否为训练模式
        """
        self.data_dir = data_dir
        self.img_size = img_size
        self.noise_level = noise_level
        self.transform = transform
        self.train = train

        # 获取所有图像路径
        self.image_paths = glob.glob(os.path.join(data_dir, "*.jpg")) + \
                           glob.glob(os.path.join(data_dir, "*.png")) + \
                           glob.glob(os.path.join(data_dir, "*.bmp"))

        if not self.image_paths:
            raise ValueError(f"在 {data_dir} 中没有找到图像文件")

        print(f"在 {data_dir} 中找到 {len(self.image_paths)} 张图像")

    def __len__(self):
        return len(self.image_paths)

    # def __getitem__(self, idx):
    #     # 读取干净图像
    #     img_path = self.image_paths[idx]
    #     clean_img = Image.open(img_path).convert('L')  # 转换为灰度图
    #
    #     # 调整图像大小
    #     if self.img_size:
    #         clean_img = clean_img.resize((self.img_size, self.img_size), Image.BICUBIC)
    #
    #     # 应用数据增强（仅在训练时）
    #     if self.transform and self.train:
    #         clean_img = self.transform(clean_img)
    #
    #     # 转换为numpy数组并归一化到 [0, 1]
    #     clean_img = np.array(clean_img, dtype=np.float32) / 255.0
    #
    #     # 添加高斯噪声
    #     noise = np.random.normal(0, self.noise_level / 255.0, clean_img.shape)
    #     noisy_img = clean_img + noise
    #
    #     # 确保数值在合理范围内
    #     noisy_img = np.clip(noisy_img, 0, 1)
    #
    #     # 转换为PyTorch张量并添加通道维度
    #     clean_tensor = torch.from_numpy(clean_img).unsqueeze(0)  # [1, H, W]
    #     noisy_tensor = torch.from_numpy(noisy_img).unsqueeze(0)  # [1, H, W]
    #
    #     # DnCNN训练：输入 noisy 图像，目标是 clean 图像（残差学习）
    #     return noisy_tensor, clean_tensor

def __getitem__(self, idx):
    # 读取干净图像
    img_path = self.image_paths[idx]
    clean_img = Image.open(img_path).convert('L')  # 转换为灰度图

    # 调整图像大小
    if self.img_size:
        clean_img = clean_img.resize((self.img_size, self.img_size), Image.BICUBIC)

    # 应用数据增强（仅在训练时）
    if self.transform and self.train:
        clean_img = self.transform(clean_img)

    # 转换为numpy数组并归一化到 [0, 1]
    clean_img = np.array(clean_img, dtype=np.float32) / 255.0

    # 添加高斯噪声
    noise = np.random.normal(0, self.noise_level / 255.0, clean_img.shape)
    noisy_img = clean_img + noise

    # 确保数值在合理范围内
    noisy_img = np.clip(noisy_img, 0, 1)

    # 转换为PyTorch张量并添加通道维度
    clean_tensor = torch.from_numpy(clean_img).unsqueeze(0)  # [1, H, W]
    noisy_tensor = torch.from_numpy(noisy_img).unsqueeze(0)  # [1, H, W]
    noise_tensor = torch.from_numpy(noise).unsqueeze(0)      # [1, H, W]

    # DnCNN训练：输入 noisy 图像，目标是 noise（残差学习）
    return noisy_tensor, noise_tensor

# 使用示例
if __name__ == "__main__":
    # 创建数据加载器
    data_loader = BSD300DataLoader(
        data_root="./data",
        img_size=128,
        noise_level=25,
        batch_size=16,
        num_workers=2
    )

    # 获取数据加载器
    train_loader, val_loader, test_loader = data_loader.get_data_loaders()

    # 测试数据加载器
    print(f"训练集批次数: {len(train_loader)}")
    print(f"验证集批次数: {len(val_loader)}")
    print(f"测试集批次数: {len(test_loader)}")

    # 获取一个批次的数据
    for noisy_imgs, noise_imgs in train_loader:
        print(f"噪声图像形状: {noisy_imgs.shape}")
        print(f"噪声目标形状: {noise_imgs.shape}")
        print(f"噪声图像范围: [{noisy_imgs.min():.3f}, {noisy_imgs.max():.3f}]")
        print(f"噪声目标范围: [{noise_imgs.min():.3f}, {noise_imgs.max():.3f}]")
        break

    # 可视化一些样本
    import matplotlib.pyplot as plt

    # 获取一个样本
    noisy_imgs, noise_imgs = next(iter(train_loader))

    # 计算去噪图像
    denoised_imgs = noisy_imgs - noise_imgs

    # 可视化
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))

    for i in range(4):
        # 噪声图像
        axes[0, i].imshow(noisy_imgs[i].squeeze(), cmap='gray')
        axes[0, i].set_title('Noisy Image')
        axes[0, i].axis('off')

        # 噪声
        axes[1, i].imshow(noise_imgs[i].squeeze(), cmap='gray')
        axes[1, i].set_title('Noise (Target)')
        axes[1, i].axis('off')

        # 去噪图像
        axes[2, i].imshow(denoised_imgs[i].squeeze(), cmap='gray')
        axes[2, i].set_title('Denoised Image')
        axes[2, i].axis('off')

    plt.tight_layout()
    plt.savefig('data_loader_sample.png', dpi=150, bbox_inches='tight')
    plt.show()