# -*- coding: utf-8 -*-

# PyTorch 0.4.1, https://pytorch.org/docs/stable/index.html

# =============================================================================
#  @article{zhang2017beyond,
#    title={Beyond a {Gaussian} denoiser: Residual learning of deep {CNN} for image denoising},
#    author={Zhang, Kai and Zuo, Wangmeng and Chen, Yunjin and Meng, Deyu and Zhang, Lei},
#    journal={IEEE Transactions on Image Processing},
#    year={2017},
#    volume={26}, 
#    number={7}, 
#    pages={3142-3155}, 
#  }
# by Kai Zhang (08/2018)
# cskaizhang@gmail.com
# https://github.com/cszn
# modified on the code from https://github.com/SaoYan/DnCNN-PyTorch
# =============================================================================

# run this to train the model

# =============================================================================
# For batch normalization layer, momentum should be a value from [0.1, 1] rather than the default 0.1. 
# The Gaussian noise output helps to stablize the batch normalization, thus a large momentum (e.g., 0.95) is preferred.
# =============================================================================

import argparse
import re
import os, glob, datetime, time
import numpy as np
import torch
import torch.nn as nn
from torch.nn.modules.loss import _Loss
import torch.nn.init as init
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR
import data_generator as dg
from data_Loader import BSD300DataLoader
from data_generator import DenoisingDataset

# Params
parser = argparse.ArgumentParser(description='PyTorch DnCNN')
parser.add_argument('--model', default='DnCNN', type=str, help='choose a type of model')
parser.add_argument('--batch_size', default=128, type=int, help='batch size')
parser.add_argument('--train_data', default='data/Train400', type=str, help='path of train data')
parser.add_argument('--sigma', default=25, type=int, help='noise level')
parser.add_argument('--epoch', default=180, type=int, help='number of train epoches')
parser.add_argument('--lr', default=1e-3, type=float, help='initial learning rate for Adam')
args = parser.parse_args()

batch_size = args.batch_size
cuda = torch.cuda.is_available()
n_epoch = args.epoch
sigma = args.sigma

save_dir = os.path.join('models', args.model+'_' + 'sigma' + str(sigma))

if not os.path.exists(save_dir):
    os.mkdir(save_dir)


class DnCNN(nn.Module):
    def __init__(self, depth=17, n_channels=64, image_channels=1, use_bnorm=True, kernel_size=3):
        super(DnCNN, self).__init__()
        kernel_size = 3
        padding = 1
        layers = []

        layers.append(nn.Conv2d(in_channels=image_channels, out_channels=n_channels, kernel_size=kernel_size, padding=padding, bias=True))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(depth-2):
            layers.append(nn.Conv2d(in_channels=n_channels, out_channels=n_channels, kernel_size=kernel_size, padding=padding, bias=False))
            layers.append(nn.BatchNorm2d(n_channels, eps=0.0001, momentum = 0.95))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(in_channels=n_channels, out_channels=image_channels, kernel_size=kernel_size, padding=padding, bias=False))
        self.dncnn = nn.Sequential(*layers)
        self._initialize_weights()

    def forward(self, x):
        y = x
        out = self.dncnn(x)
        return y-out

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.orthogonal_(m.weight)
                print('init weight')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)


class sum_squared_error(_Loss):  # PyTorch 0.4.1
    """
    Definition: sum_squared_error = 1/2 * nn.MSELoss(reduction = 'sum')
    The backward is defined as: input-target
    """
    def __init__(self, size_average=None, reduce=None, reduction='sum'):
        super(sum_squared_error, self).__init__(size_average, reduce, reduction)

    def forward(self, input, target):
        # return torch.sum(torch.pow(input-target,2), (0,1,2,3)).div_(2)
        return torch.nn.functional.mse_loss(input, target, size_average=None, reduce=None, reduction='sum').div_(2)


def findLastCheckpoint(save_dir):
    file_list = glob.glob(os.path.join(save_dir, 'model_*.pth'))
    if file_list:
        epochs_exist = []
        for file_ in file_list:
            result = re.findall(".*model_(.*).pth.*", file_)
            epochs_exist.append(int(result[0]))
        initial_epoch = max(epochs_exist)
    else:
        initial_epoch = 0
    return initial_epoch


def log(*args, **kwargs):
     print(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S:"), *args, **kwargs)


# if __name__ == '__main__':
#
#     # 创建数据加载器
#     data_loader = BSD300DataLoader(
#         data_root="./data",
#         img_size=128,
#         noise_level=25,
#         batch_size=16
#     )
#     train_loader, val_loader, test_loader = data_loader.get_data_loaders()
#
#     # model selection
#     print('===> Building model')
#     model = DnCNN()
#
#     initial_epoch = findLastCheckpoint(save_dir=save_dir)  # load the last model in matconvnet style
#     if initial_epoch > 0:
#         print('resuming by loading epoch %03d' % initial_epoch)
#         # model.load_state_dict(torch.load(os.path.join(save_dir, 'model_%03d.pth' % initial_epoch)))
#         model = torch.load(os.path.join(save_dir, 'model_%03d.pth' % initial_epoch))
#     model.train()
#     # criterion = nn.MSELoss(reduction = 'sum')  # PyTorch 0.4.1
#     criterion = sum_squared_error()
#     if cuda:
#         model = model.cuda()
#          # device_ids = [0]
#          # model = nn.DataParallel(model, device_ids=device_ids).cuda()
#          # criterion = criterion.cuda()
#     optimizer = optim.Adam(model.parameters(), lr=args.lr)
#     scheduler = MultiStepLR(optimizer, milestones=[30, 60, 90], gamma=0.2)  # learning rates
#     for epoch in range(initial_epoch, n_epoch):
#
#         scheduler.step(epoch)  # step to the learning rate in this epcoh
#         # xs = dg.datagenerator(data_dir=args.train_data)
#         # xs = xs.astype('float32')/255.0
#         # xs = torch.from_numpy(xs.transpose((0, 3, 1, 2)))  # tensor of the clean patches, NXCXHXW
#         xs = dg.datagenerator(data_dir=args.train_data)
#         print(f"Data shape after datagenerator: {xs.shape}")  # 调试信息
#
#         # 确保数据不为空
#         if xs.size == 0:
#             raise ValueError("No training data loaded. Please check your data directory and files.")
#
#         xs = xs.astype('float32') / 255.0
#
#         # 根据实际维度进行转置
#         if xs.ndim == 4:
#             # NHWC to NCHW (适用于彩色图像或带通道的灰度图像)
#             xs = torch.from_numpy(xs.transpose((0, 3, 1, 2)))
#         elif xs.ndim == 3:
#             # 如果是3维数据，添加通道维度后再转置
#             xs = torch.from_numpy(xs[:, np.newaxis, :, :])  # NHW -> NCHW
#         else:
#             raise ValueError(f"Unsupported data dimensions: {xs.ndim}, shape: {xs.shape}")
#
#         DDataset = DenoisingDataset(xs, sigma)
#         DLoader = DataLoader(dataset=DDataset, num_workers=4, drop_last=True, batch_size=batch_size, shuffle=True)
#         epoch_loss = 0
#         start_time = time.time()
#
#         for n_count, batch_yx in enumerate(DLoader):
#                 optimizer.zero_grad()
#                 if cuda:
#                     batch_x, batch_y = batch_yx[1].cuda(), batch_yx[0].cuda()
#                 loss = criterion(model(batch_y), batch_x)
#                 epoch_loss += loss.item()
#                 loss.backward()
#                 optimizer.step()
#                 if n_count % 10 == 0:
#                     print('%4d %4d / %4d loss = %2.4f' % (epoch+1, n_count, xs.size(0)//batch_size, loss.item()/batch_size))
#         elapsed_time = time.time() - start_time
#
#         log('epcoh = %4d , loss = %4.4f , time = %4.2f s' % (epoch+1, epoch_loss/n_count, elapsed_time))
#         np.savetxt('train_result.txt', np.hstack((epoch+1, epoch_loss/n_count, elapsed_time)), fmt='%2.4f')
#         # torch.save(model.state_dict(), os.path.join(save_dir, 'model_%03d.pth' % (epoch+1)))
#         torch.save(model, os.path.join(save_dir, 'model_%03d.pth' % (epoch+1)))
# 替换 main_train.py 中的训练循环部分（约第 115 行开始）

if __name__ == '__main__':
    # 创建数据加载器
    data_loader = BSD300DataLoader(
        data_root="./data",
        img_size=40,  # 与 patch_size 保持一致
        noise_level=sigma,
        batch_size=batch_size,
        num_workers=4
    )
    train_loader, val_loader, test_loader = data_loader.get_data_loaders()

    # model selection
    print('===> Building model')
    model = DnCNN()

    initial_epoch = findLastCheckpoint(save_dir=save_dir)  # load the last model in matconvnet style
    if initial_epoch > 0:
        print('resuming by loading epoch %03d' % initial_epoch)
        model = torch.load(os.path.join(save_dir, 'model_%03d.pth' % initial_epoch))
    model.train()

    criterion = sum_squared_error()
    if cuda:
        model = model.cuda()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = MultiStepLR(optimizer, milestones=[30, 60, 90], gamma=0.2)  # learning rates

    for epoch in range(initial_epoch, n_epoch):
        scheduler.step()  # 移除了 epoch 参数
        epoch_loss = 0
        start_time = time.time()
        n_count = 0

        # 使用新的数据加载器
        for n_count, (batch_y, batch_x) in enumerate(train_loader):  # 注意：DnCNN需要 noisy 作为输入，noise 作为目标
            optimizer.zero_grad()
            if cuda:
                batch_y, batch_x = batch_y.cuda(), batch_x.cuda()

            # 修复位置：在此处添加数据类型转换
            batch_y = batch_y.float()  # 将输入数据转换为float32类型
            batch_x = batch_x.float()  # 将目标数据转换为float32类型

            # DnCNN的残差学习：输入 noisy 图像，学习 noise
            output = model(batch_y)  # 模型应该学习噪声
            loss = criterion(output, batch_x)  # batch_x 是噪声

            epoch_loss += loss.item()
            loss.backward()
            optimizer.step()

            if n_count % 10 == 0:
                print('%4d %4d / %4d loss = %2.4f' % (epoch + 1, n_count, len(train_loader), loss.item() / batch_size))

        elapsed_time = time.time() - start_time
        if n_count > 0:  # 防止除零错误
            log('epoch = %4d , loss = %4.4f , time = %4.2f s' % (epoch + 1, epoch_loss / n_count, elapsed_time))
            np.savetxt('train_result.txt', np.hstack((epoch + 1, epoch_loss / n_count, elapsed_time)), fmt='%2.4f')
        torch.save(model, os.path.join(save_dir, 'model_%03d.pth' % (epoch + 1)))






