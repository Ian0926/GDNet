#!/usr/bin/env python
import argparse
from pathlib import Path
import sys


def convert_arg_line_to_args(line):
    line = line.strip()
    if not line or line.startswith('#'):
        return []
    return line.split(maxsplit=1)


def build_parser():
    parser = argparse.ArgumentParser(
        description='Evaluate GD-Net on the NYUv2 test split.',
        fromfile_prefix_chars='@',
        epilog='Pass @configs/eval_8.txt from the release directory to use the x8 configuration.',
    )
    parser.convert_arg_line_to_args = convert_arg_line_to_args
    parser.add_argument('--dataset', choices=('nyu',), default='nyu', help='evaluation dataset')
    parser.add_argument('--encoder', default='large07', help='GD-Net encoder variant')
    parser.add_argument('--scale', type=int, default=8, help='depth upsampling factor')
    parser.add_argument('--max_depth', type=float, default=10, help='maximum model depth in meters')
    parser.add_argument('--min_depth_eval', type=float, default=1e-3, help='minimum evaluation depth in meters')
    parser.add_argument('--max_depth_eval', type=float, default=10, help='maximum evaluation depth in meters')
    parser.add_argument('--num_threads', type=int, default=0, help='number of data loader workers')
    parser.add_argument(
        '--data_path', default='data/NYUv2/official_splits',
        help='NYUv2 official_splits directory containing the test split',
    )
    parser.add_argument(
        '--checkpoint_path', default='trained_models/gdnet_nyu_x8.pth',
        help='path to the trained GD-Net checkpoint',
    )
    parser.add_argument(
        '--output_dir', default='vis_results', help='directory for predicted depth maps (.npy)',
    )
    return parser


def evaluate(model, dataloader, args):
    import numpy as np
    import torch
    from tqdm import tqdm

    from utils import compute_errors, eval_metrics, flip_lr, post_process_depth

    output_dir = Path(args.output_dir)
    metric_totals = torch.zeros(len(eval_metrics), device='cuda')
    rmse_total = 0.0
    mae_total = 0.0

    with torch.no_grad():
        for sample in tqdm(dataloader.data):
            image = sample['guidance'].cuda()
            depth_lr = sample['lr'].cuda()
            gt_depth = sample['gt'].numpy().squeeze()

            pred_depth = model(image, depth_lr)
            pred_flipped = model(flip_lr(image), flip_lr(depth_lr))
            pred_depth = post_process_depth(pred_depth, pred_flipped).cpu().numpy().squeeze()

            image_path = Path(sample['name'][0])
            save_path = output_dir / image_path.parent.name / image_path.with_suffix('.npy').name
            save_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(save_path, pred_depth)

            pred_depth[pred_depth < args.min_depth_eval] = args.min_depth_eval
            pred_depth[pred_depth > args.max_depth_eval] = args.max_depth_eval
            pred_depth[np.isinf(pred_depth)] = args.max_depth_eval
            pred_depth[np.isnan(pred_depth)] = args.min_depth_eval
            valid_mask = (gt_depth > args.min_depth_eval) & (gt_depth < args.max_depth_eval)

            measures = compute_errors(gt_depth[valid_mask], pred_depth[valid_mask])
            rmse_total += measures[3]
            mae_total += measures[5]
            metric_totals += torch.tensor(measures, device='cuda')

    sample_count = len(dataloader.data)
    print('mean rmse:', rmse_total / sample_count)
    print('mean mae:', mae_total / sample_count)
    print(f'Computing errors for {sample_count} eval samples, post_process: True')
    print(', '.join(f'{metric:>7}' for metric in eval_metrics))
    print(', '.join(f'{value:7.4f}' for value in (metric_totals.cpu() / sample_count)))


def main():
    parser = build_parser()
    argv = sys.argv[1:]
    if argv and not argv[0].startswith(('-', '@')):
        argv[0] = '@' + argv[0]
    args = parser.parse_args(argv)

    checkpoint_path = Path(args.checkpoint_path)
    if not checkpoint_path.is_file():
        parser.error(f'checkpoint file not found: {checkpoint_path}. Set --checkpoint_path to a trained checkpoint.')
    test_dir = Path(args.data_path) / 'test'
    if not test_dir.is_dir():
        parser.error(f'NYUv2 test split not found: {test_dir}. Set --data_path to the official_splits directory.')
    if args.num_threads < 0:
        parser.error('--num_threads must be non-negative')

    import torch
    from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

    if torch.cuda.device_count() != 1:
        parser.error('evaluation requires one visible CUDA device. Set CUDA_VISIBLE_DEVICES to one GPU index.')

    from dataloaders.dataloader_nyu import DataLoader_nyu
    from networks.RWNet import RWNet

    args.distributed = False
    dataloader = DataLoader_nyu(args, 'online_eval')
    if len(dataloader.data) == 0:
        parser.error(f'no NYUv2 evaluation samples found in {test_dir}')

    model = RWNet(version=args.encoder, inv_depth=False, max_depth=args.max_depth, pretrained=None, scale=args.scale)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    state_dict = checkpoint.get('model', checkpoint)
    consume_prefix_in_state_dict_if_present(state_dict, 'module.')
    model.load_state_dict(state_dict)
    print(f"== Loaded checkpoint '{args.checkpoint_path}'")

    torch.backends.cudnn.benchmark = True
    model.cuda().eval()
    evaluate(model, dataloader, args)


if __name__ == '__main__':
    main()
