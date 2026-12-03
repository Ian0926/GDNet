import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, norm=False, active=True, transpose=False):
        super(BasicConv, self).__init__()
        if bias and norm:
            bias = False

        padding = kernel_size // 2
        layers = list()
        if transpose:
            padding = kernel_size // 2 -1
            layers.append(nn.ConvTranspose2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        else:
            layers.append(
                nn.Conv2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        if norm:
            layers.append(nn.BatchNorm2d(out_channel))
        if active:
            layers.append(nn.GELU())
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)

class SobleConv(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(SobleConv, self).__init__()

        # 定义 Sobel 滤波器
        sobel_kernel_x = torch.tensor([[[[-1., 0., 1.],
                                        [-2., 0., 2.],
                                        [-1., 0., 1.]]]])

        sobel_kernel_y = torch.tensor([[[[-1., -2., -1.],
                                        [ 0.,  0.,  0.],
                                        [ 1.,  2.,  1.]]]])

        # 扩展到适用于多通道的滤波器
        sobel_kernel_x = sobel_kernel_x.expand(1, 1, 3, 3)  # (out_channel, in_channels, kernel_height, kernel_width)
        sobel_kernel_y = sobel_kernel_y.expand(1, 1, 3, 3)

        # 深度卷积层 (使用 Sobel 滤波器)
        self.sobel_conv_x = nn.Conv2d(in_channel, in_channel, kernel_size=3, padding=1, groups=in_channel, bias=False)
        self.sobel_conv_y = nn.Conv2d(in_channel, in_channel, kernel_size=3, padding=1, groups=in_channel, bias=False)

        # 初始化 Sobel 卷积核
        self.sobel_conv_x.weight.data = sobel_kernel_x.repeat(in_channel, 1, 1, 1)
        self.sobel_conv_y.weight.data = sobel_kernel_y.repeat(in_channel, 1, 1, 1)

        # 逐点卷积，用于融合特征
        self.pointwise_conv = nn.Conv2d(in_channel, out_channel, kernel_size=1, bias=False)

    def forward(self, x):
        # 使用 Sobel 滤波器提取水平和垂直边缘
        edge_x = self.sobel_conv_x(x)
        edge_y = self.sobel_conv_y(x)

        # 计算梯度幅值（可以简单相加或者取平方和开方）
        edge_magnitude = torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-6)  # 防止出现0

        # 使用逐点卷积融合特征
        output = self.pointwise_conv(edge_magnitude)
        return output

class ResBlock(nn.Module):
    def __init__(self, out_channel):
        super(ResBlock, self).__init__()
        self.main = nn.Sequential(
            BasicConv(out_channel, out_channel, kernel_size=3, stride=1, active=True),
            BasicConv(out_channel, out_channel, kernel_size=3, stride=1, active=False)
        )

    def forward(self, x):
        return self.main(x) + x

class SobleBlock(nn.Module):
    def __init__(self, out_channel, reduction=8):
        super(SobleBlock, self).__init__()
        self.main = nn.Sequential(
            BasicConv(out_channel, out_channel, kernel_size=3, stride=1, active=True),
            BasicConv(out_channel, out_channel, kernel_size=3, stride=1, active=False)
        )
        self.soble = SobleConv(out_channel, out_channel)

        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)  # Global Average Pooling
        self.soble_fc1 = BasicConv(out_channel, out_channel // reduction, kernel_size=1, stride=1, active=False)
        self.feat_fc1 = BasicConv(out_channel, out_channel // reduction, kernel_size=1, stride=1, active=False)
        self.soble_fc2 = BasicConv(out_channel // reduction, out_channel, kernel_size=1, stride=1, active=True)
        self.feat_fc2 = BasicConv(out_channel // reduction, out_channel, kernel_size=1, stride=1, active=True)

        self.soble_conv = nn.Conv2d(out_channel*2, out_channel, kernel_size=3, padding=1, groups=out_channel, bias=False)
        self.soble_w = BasicConv(out_channel, out_channel, kernel_size=1, stride=1, active=False)
        self.feat_w = BasicConv(out_channel, out_channel, kernel_size=1, stride=1, active=False)

    def forward(self, x):
        soble_x = self.soble(x)
        feat_x = self.main(x)

        # bi-directional interaction module
        # channel domain
        soble_x = self.soble_fc1(soble_x)
        soble_att = torch.sigmoid(self.global_avg_pool(soble_x))

        feat_x = self.feat_fc1(feat_x)
        feat_att = torch.sigmoid(self.global_avg_pool(feat_x))

        soble_x = soble_x + feat_att * soble_x
        feat_x = feat_x + soble_att * feat_x

        soble_x = self.soble_fc2(soble_x)
        feat_x = self.feat_fc2(feat_x)

        # spatial domain
        fuse_feat = self.soble_conv(torch.cat([soble_x, feat_x], 1))
        soble_weights = torch.sigmoid(self.soble_w(fuse_feat))
        feat_weights = torch.sigmoid(self.feat_w(fuse_feat))

        fuse_feat = soble_weights * soble_x + feat_weights * feat_x

        return x + fuse_feat

class GlobalPerception(nn.Module):
    def __init__(self, dim, dim_query=8):
        super(GlobalPerception, self).__init__()
        self.conv_q = BasicConv(dim, dim, kernel_size=3, stride=1, active=True)
        self.conv_k = BasicConv(dim, dim, kernel_size=3, stride=1, active=True)
        self.conv_v = BasicConv(dim, dim, kernel_size=3, stride=1, active=True)

        self.pooling = adaptive_avg_pool = nn.AdaptiveAvgPool2d((dim_query, dim_query))
        self.softmax  = nn.Softmax(dim=-1)
        self.post_conv = BasicConv(dim, dim, kernel_size=3, stride=1, active=True)

    def forward(self, x):
        b, c, h, w = x.shape

        q = self.conv_q(x)
        x_pool = self.pooling(x)
        k = self.conv_k(x_pool)
        v = self.conv_v(x_pool)

        q = q.reshape(b, c, -1).permute(0,2,1)
        k = k.reshape(b, c, -1)
        v = v.reshape(b, c, -1)

        att = self.softmax(torch.bmm(q ,k))
        out = torch.bmm(v,att.permute(0,2,1)).reshape(b, c, h, w)

        out = self.post_conv(out) + x

        return out

class LocalPerception(nn.Module):
    def __init__(self, dim, dim_query=8):
        super(LocalPerception, self).__init__()
        self.conv_1 = BasicConv(dim, dim//2, kernel_size=3, stride=1, active=True)
        self.conv_sig = BasicConv(dim//2, dim//2, kernel_size=3, stride=1, active=False)
        self.conv_2 = BasicConv(dim//2, dim, kernel_size=3, stride=1, active=True)


    def forward(self, x):
        y = self.conv_1(x)
        y = torch.sigmoid(self.conv_sig(y))*y
        y = self.conv_2(y)
        return x + y

class DepthPerceptionModule(nn.Module):
    def __init__(self, dim, dim_query=8):
        super(DepthPerceptionModule, self).__init__()
        self.ga = GlobalPerception(dim, dim_query=dim_query)
        self.la = LocalPerception(dim)
        self.fuse = BasicConv(dim * 2, dim, kernel_size=3, stride=1, active=True)

    def forward(self, x):
        x_ga = self.ga(x)
        x_la = self.la(x)
        out = self.fuse(torch.cat([x_ga, x_la], 1)) + x
        return out

class CrossAttention(nn.Module):
    def __init__(self, dim):
        super(CrossAttention, self).__init__()
        self.conv_q = BasicConv(dim, dim, kernel_size=3, stride=1, active=True)
        self.conv_k = BasicConv(dim, dim, kernel_size=3, stride=1, active=True)
        self.conv_v = BasicConv(dim, dim, kernel_size=3, stride=1, active=True)

        self.softmax  = nn.Softmax(dim=-1)

    def forward(self, x, y):
        b, c, h, w = x.shape

        q = self.conv_q(x)
        k = self.conv_k(y)
        v = self.conv_v(y)

        q = q.reshape(b, c, -1).permute(0,2,1)
        k = k.reshape(b, c, -1)
        v = v.reshape(b, c, -1)

        att = self.softmax(torch.bmm(q ,k))
        out = torch.bmm(v,att.permute(0,2,1)).reshape(b, c, h, w) + x

        return out

class DPA(nn.Module):
    def __init__(self, dim_x, dim_y):
        super(DPA, self).__init__()
        self.sa = CrossAttention(dim_y)
        self.mlp = BasicConv(dim_y, dim_x, kernel_size=1, stride=1, active=True)
        self.ca = CrossAttention(dim_x)

    def forward(self, x, y):
        # x hihg-resolution features
        # y low-resolution features
        y = self.sa(y, y)
        y = self.mlp(y)
        out = self.ca(x, y)
        return out

class RINS(nn.Module):
    def __init__(self, dim, rank=32):
        super(RINS, self).__init__()
        # self.ca = CrossAttention(dim)
        self.mlp = BasicConv(dim, rank, kernel_size=1, stride=1, active=True)
        self.rank = rank
        self.conv =  BasicConv(dim, dim, kernel_size=1, stride=1, active=True)

    def forward(self, x):
        # low-rank basis learning
        bs, c, h, w = x.shape
        # b = torch.randn_like(x)
        # b = self.ca(b, x)
        # b = self.mlp(b).reshape(bs,self.rank,h*w).permute(0,2,1) # n*r

        b = self.mlp(x).reshape(bs,self.rank,h*w).permute(0,2,1) # n*r

        # 归一化
        # mean = b.mean(dim=(0, 1), keepdim=True)
        # std = b.std(dim=(0, 1), keepdim=True)
        # b = (b - mean) / (std + 1e-6)

        # QR to obtain full-rank matrix
        b = self.QR(b)

        # low rank projection
        b_t = b.permute(0,2,1)
        reg = 1e-6*torch.eye(b.shape[2])
        reg = torch.tile(reg, (b.shape[0], 1, 1)).cuda()

        p = b @ self.Inv_ATA(b) @ b_t

        out = p @ x.reshape(bs,c,-1).permute(0,2,1)
        out = out.permute(0,2,1).reshape(bs,c,h,w)

        out = self.conv(out) + x
        return out

    def Inv_ATA(self, A, num_terms=10):
        # 计算 A^T A 的最大特征值
        ATA = A.permute(0,2,1) @ A
        max_eigenvalue, _ = torch.linalg.eigvals(ATA).abs().max(dim=1)

        # 计算缩放因子 alpha，使得 ||I - alpha^2 * A^T A|| < 1
        alpha = torch.sqrt(2.0 / (max_eigenvalue + 1e-6))

        # 缩放矩阵 A
        A_scaled = alpha[:, None, None] * A
        ATA_scaled = A_scaled.permute(0,2,1) @ A_scaled

        # 使用 Neumann 级数逼近 (A^T A) 的逆
        I = torch.eye(A.shape[2])
        I = torch.tile(I, (A.shape[0], 1, 1)).to(A.device)
        ATA_inv_approx = I  # 初始项为 I
        term = I  # 级数中的当前项

        for _ in range(1, num_terms):
            term = term @ (I - ATA_scaled)  # 计算 (I - A^T A)^k
            ATA_inv_approx = ATA_inv_approx + term

        # 由于我们逼近的是 (alpha^2 * A^T A)^-1，需要调整比例
        ATA_inv_approx = (alpha[:, None, None] ** 2) * ATA_inv_approx

        return ATA_inv_approx

    def QR(self, A):
        # 归一化
        # A = A / torch.max(torch.abs(A))

        # 进行 QR 分解，默认为 reduced mode
        Q, R = torch.linalg.qr(A)

        # 检查 R 的对角线元素,确定 R 的秩
        ranks = torch.linalg.matrix_rank(R)

        # 构建满秩矩阵
        A_full_rank_list = []

        for i in range(A.shape[0]):
            rank = ranks[i].item()  # 当前子矩阵的秩
            Q_rank = Q[i, :, :rank]  # 选择 Q 矩阵的前 rank 列
            R_rank = R[i, :rank, :]  # 选择 R 矩阵的前 rank 行
            A_full_rank = Q_rank @ R_rank
            A_full_rank_list.append(A_full_rank)

        # 转换列表为张量
        A_full_rank = torch.stack(A_full_rank_list)

        return A_full_rank

    def SVD(self, A):
        # Normalize if needed
        # A = A / torch.max(torch.abs(A))

        # Perform SVD decomposition on each matrix
        U, S, Vh = torch.linalg.svd(A)

        # Check the rank by counting non-zero singular values
        ranks = torch.linalg.matrix_rank(A)

        # Construct a full-rank matrix
        A_full_rank_list = []

        for i in range(A.shape[0]):
            rank = ranks[i].item()  # Current submatrix rank
            rank = min(rank, 8)
            U_rank = U[i, :, :rank]  # Take the first 'rank' columns of U
            S_rank = S[i, :rank]  # Take the first 'rank' singular values
            Vh_rank = Vh[i, :rank, :]  # Take the first 'rank' rows of Vh

            # Reconstruct the full-rank matrix using the truncated SVD components
            A_full_rank = U_rank @ torch.diag(S_rank) @ Vh_rank
            A_full_rank_list.append(A_full_rank)

        # Stack the list into a tensor
        A_full_rank = torch.stack(A_full_rank_list)

        return A_full_rank
