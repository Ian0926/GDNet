import torch
import torch.nn as nn
import torch.nn.functional as F

from .swin_transformer import SwinTransformer
from .SAM import SAM
from .soble import BasicConv, DPA, RINS
########################################################################################################################

class BCP(nn.Module):
    """ Multilayer perceptron."""

    def __init__(self, max_depth, min_depth, in_features=512, hidden_features=512*4, out_features=256, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        self.min_depth = min_depth
        self.max_depth = max_depth

    def forward(self, x):
        x = torch.mean(x.flatten(start_dim=2), dim = 2)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        bins = torch.softmax(x, dim=1)
        bins = bins / bins.sum(dim=1, keepdim=True)
        bin_widths = (self.max_depth - self.min_depth) * bins
        bin_widths = nn.functional.pad(bin_widths, (1, 0), mode='constant', value=self.min_depth)
        bin_edges = torch.cumsum(bin_widths, dim=1)
        centers = 0.5 * (bin_edges[:, :-1] + bin_edges[:, 1:])
        n, dout = centers.size()
        centers = centers.contiguous().view(n, dout, 1, 1)
        return centers

class DispHead(nn.Module):
    def __init__(self, input_dim=100):
        super(DispHead, self).__init__()
        self.conv1 = nn.Conv2d(input_dim, 256, 3, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, centers, scale):
        x = self.conv1(x)
        x = x.softmax(dim=1)
        x = torch.sum(x * centers, dim=1, keepdim=True)
        if scale > 1:
            x = upsample(x, scale_factor=scale)
        return x


def upsample(x, scale_factor=2, mode="bilinear", align_corners=False):
    """Upsample input tensor by a factor of 2
    """
    return F.interpolate(x, scale_factor=scale_factor, mode=mode, align_corners=align_corners)

class RWNet(nn.Module):

    def __init__(self, version=None, inv_depth=False, pretrained=None, scale=8,
                    frozen_stages=-1, min_depth=0.001, max_depth=10.0, **kwargs):
        super().__init__()

        self.inv_depth = inv_depth
        self.with_auxiliary_head = False
        self.with_neck = False
        self.scale = scale

        norm_cfg = dict(type='BN', requires_grad=True)
        # norm_cfg = dict(type='GN', requires_grad=True, num_groups=8)

        window_size = int(version[-2:])

        if version[:-2] == 'base':
            embed_dim = 128
            depths = [2, 2, 18, 2]
            num_heads = [4, 8, 16, 32]
            in_channels = [128, 256, 512, 1024]
        elif version[:-2] == 'large':
            embed_dim = 192
            depths = [2, 2, 18, 2]
            num_heads = [6, 12, 24, 48]
            in_channels = [192, 384, 768, 1536]
        elif version[:-2] == 'tiny':
            embed_dim = 96
            depths = [2, 2, 6, 2]
            num_heads = [3, 6, 12, 24]
            in_channels = [96, 192, 384, 768]

        backbone_cfg = dict(
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            ape=False,
            drop_path_rate=0.3,
            patch_norm=True,
            use_checkpoint=False,
            frozen_stages=frozen_stages
        )

        self.backbone = SwinTransformer(**backbone_cfg)

        # channel mapping
        num_dim = 64
        embed_dims = [num_dim, num_dim*2, num_dim*4, num_dim*8]
        self.channel_mlps = nn.ModuleList()
        for i in range(len(embed_dims)):
            channel_mlp = nn.Sequential(
                    nn.Conv2d(in_channels[i], embed_dims[i], 1, 1, padding=0, bias=True),
                    nn.GELU(),
            )
            self.channel_mlps.append(channel_mlp)

        # rgb decoder
        self.dpas = nn.ModuleList()
        for i in range(len(embed_dims)):
            dpa = DPA(num_dim, embed_dims[i])
            self.dpas.append(dpa)
        for i in range(len(embed_dims)):
            dpa = DPA(num_dim, embed_dims[len(embed_dims)-1-i])
            self.dpas.append(dpa)

        # upsampling and fuse
        win = 7
        self.fuse_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        for i in range(len(embed_dims)):
            fuse_block = SAM(input_dim=embed_dims[i], embed_dim=embed_dims[i], window_size=win, v_dim=embed_dims[i], num_heads=2**(i+2))
            self.fuse_blocks.append(fuse_block)
            if i != 0:
                up_block = BasicConv(embed_dims[i], embed_dims[i] // 2, kernel_size=4, active=True, stride=2, transpose=True)
                self.up_blocks.append(up_block)

        # depth encoder
        self.de_conv = BasicConv(1, embed_dims[0] // 2, kernel_size=3, active=True, stride=2)
        self.depth_encoders = nn.ModuleList()
        for i in range(len(embed_dims)):
            depth_conv = BasicConv(embed_dims[i] // 2, embed_dims[i], kernel_size=3, active=True, stride=2)
            self.depth_encoders.append(depth_conv)

        # depth decoder
        self.depth_blocks = nn.ModuleList()
        for i in range(len(embed_dims)):
            depth_block = RINS(embed_dims[i])
            self.depth_blocks.append(depth_block)

        # upsampling and fuse
        win = 7
        self.depth_fuse_blocks = nn.ModuleList()
        self.depth_up_blocks = nn.ModuleList()
        for i in range(len(embed_dims)):
            fuse_block = SAM(input_dim=embed_dims[i], embed_dim=embed_dims[i], window_size=win, v_dim=embed_dims[i], num_heads=2**(i+2))
            self.depth_fuse_blocks.append(fuse_block)
            if i != 0:
                up_block = BasicConv(embed_dims[i], embed_dims[i] // 2, kernel_size=4, active=True, stride=2, transpose=True)
                self.depth_up_blocks.append(up_block)

        # fuse img and depth
        self.fuse_conv_maxs = BasicConv(embed_dims[0]*2, embed_dims[0], kernel_size=3, active=True, stride=1)
        self.fuse_conv_mins = BasicConv(embed_dims[-1]*2, embed_dims[-1], kernel_size=3, active=True, stride=1)


        # depth head
        self.disp_head1 = DispHead(input_dim=embed_dims[0])
        self.bcp = BCP(max_depth=max_depth, min_depth=min_depth, in_features=embed_dims[-1])
        self.conv_rgb_1 = BasicConv(3, embed_dims[0], kernel_size=3, active=True, stride=1)
        self.conv_rgb_2 = BasicConv(embed_dims[0], embed_dims[0], kernel_size=3, active=True, stride=2)
        self.conv_fuse_rgb_1 = BasicConv(embed_dims[0]*2, embed_dims[0], kernel_size=3, active=True, stride=1)
        self.conv_fuse_rgb_2 = BasicConv(embed_dims[0]*2, embed_dims[0], kernel_size=3, active=True, stride=1)

        self.init_weights(pretrained=pretrained)

    def init_weights(self, pretrained=None):
        """Initialize the weights in backbone and heads.

        Args:
            pretrained (str, optional): Path to pre-trained weights.
                Defaults to None.
        """
        print(f'== Load encoder backbone from: {pretrained}')
        self.backbone.init_weights(pretrained=pretrained)

    def forward(self, imgs, depth_lrs):


        # Image encoder
        # enc_feats
        enc_feats = self.backbone(imgs)
        if self.with_neck:
            # self.with_neck = False
            enc_feats = self.neck(enc_feats)
        enc_feats = list(enc_feats)

        # channel mapping
        # enc_feats
        for i in range(len(self.channel_mlps)):
            enc_feats[i] = self.channel_mlps[i](enc_feats[i])

        # upsamping and fuse
        # dec_feats
        dec_feats = enc_feats
        num = len(self.fuse_blocks)
        feat = dec_feats[-1]
        for i in range(num):
            idx = num - i - 1
            feat = self.fuse_blocks[idx](feat, dec_feats[idx])
            dec_feats[idx] = feat
            if idx != 0:
                feat = self.up_blocks[idx - 1](dec_feats[idx])

        # detail preserved attention
        detail_feat = enc_feats[0]
        for i in range(len(enc_feats)):
            detail_feat = self.dpas[i](detail_feat, enc_feats[i])
        for i in range(len(dec_feats)):
            detail_feat = self.dpas[len(enc_feats)+i](detail_feat, dec_feats[len(dec_feats)-1-i])

        dec_feats[0] = detail_feat

        # upsampling lr depth
        depth_lrs = upsample(depth_lrs, self.scale)

        # Depth encoder
        # depth_enc_feats
        depth_enc_feats = []
        feat = self.de_conv(depth_lrs)
        for i in range(len(self.depth_encoders)):
            feat = self.depth_encoders[i](feat)
            depth_enc_feats.append(feat)

        # Depth decoder
        # depth_dec_feats
        depth_dec_feats = []
        for i in range(len(self.depth_blocks)):
            depth_dec_feats.append(self.depth_blocks[i](depth_enc_feats[i]))
        # depth_dec_feats = depth_enc_feats


        # upsamping and fuse
        # depth_dec_feats
        num = len(self.depth_fuse_blocks)
        feat = depth_dec_feats[-1]
        for i in range(num):
            idx = num - i - 1
            feat = self.depth_fuse_blocks[idx](feat, depth_dec_feats[idx])
            depth_dec_feats[idx] = feat
            if idx != 0:
                feat = self.depth_up_blocks[idx - 1](depth_dec_feats[idx])

        # fuse img and depth
        feat_maxs = self.fuse_conv_maxs(torch.cat([depth_dec_feats[0], dec_feats[0]], 1))
        feat_mins = self.fuse_conv_mins(torch.cat([depth_dec_feats[-1], dec_feats[-1]], 1))

        # depth head
        # encode rgb image
        rgb_feat_1 = self.conv_rgb_1(imgs)
        rgb_feat_2 = self.conv_rgb_2(rgb_feat_1)

        # # upsample q0
        feat_maxs = upsample(feat_maxs, 2)
        feat_maxs = self.conv_fuse_rgb_2(torch.cat([feat_maxs, rgb_feat_2], 1))

        feat_maxs = upsample(feat_maxs, 2)
        feat_maxs = self.conv_fuse_rgb_2(torch.cat([feat_maxs, rgb_feat_1], 1))

        bin_centers = self.bcp(feat_mins)
        f = self.disp_head1(feat_maxs, bin_centers, 1)

        return f
