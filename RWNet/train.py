import argparse
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tqdm import tqdm

from dataloaders.dataloader_nyu import DataLoader_nyu
from networks.RWNet import RWNet
from utils import compute_errors, eval_metrics, flip_lr, post_process_depth, silog_loss


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train GD-Net on NYUv2.", fromfile_prefix_chars="@"
    )
    parser.convert_arg_line_to_args = lambda line: (
        [] if line.lstrip().startswith("#") else line.split()
    )
    parser.add_argument("--mode", default="train", choices=("train",))
    parser.add_argument("--model_name", default="gdnet_x8")
    parser.add_argument("--encoder", default="large07", choices=("tiny07", "base07", "large07"))
    parser.add_argument("--dataset", default="nyu", choices=("nyu",))
    parser.add_argument("--data_path", default="data/NYUv2/official_splits")
    parser.add_argument("--pretrain", help="Swin backbone weights.")
    parser.add_argument("--checkpoint_path", help="GD-Net checkpoint to initialize model weights.")
    parser.add_argument("--scale", type=int, default=8)
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size per GPU.")
    parser.add_argument("--num_epochs", type=int, default=400)
    parser.add_argument("--num_threads", type=int, default=0)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--end_learning_rate", type=float, default=5e-6)
    parser.add_argument("--variance_focus", type=float, default=0.85)
    parser.add_argument("--max_depth", type=float, default=10)
    parser.add_argument("--min_depth_eval", type=float, default=1e-3)
    parser.add_argument("--max_depth_eval", type=float, default=10)
    parser.add_argument("--log_directory", type=Path, default=Path("logs"))
    parser.add_argument("--log_freq", type=int, default=200)
    parser.add_argument("--do_online_eval", action="store_true")
    parser.add_argument("--eval_freq", type=int, default=200)
    parser.add_argument("--gpu", type=int, default=0, help="Visible CUDA index in single-GPU mode.")
    parser.add_argument("--multiprocessing_distributed", action="store_true", help="Use all visible GPUs on this host.")
    parser.add_argument("--dist_url", default="tcp://127.0.0.1:2349")
    parser.add_argument("--dist_backend", default="nccl")

    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 1 and not argv[0].startswith(("-", "@")):
        argv[0] = "@" + argv[0]
    args = parser.parse_args(argv)
    if min(args.batch_size, args.num_epochs, args.log_freq, args.eval_freq) < 1:
        parser.error("batch_size, num_epochs, log_freq and eval_freq must be positive.")
    if args.num_threads < 0:
        parser.error("num_threads must be nonnegative.")
    args.distributed = args.multiprocessing_distributed
    return args


@torch.no_grad()
def online_eval(model, dataloader, device, args, primary):
    totals = torch.zeros(len(eval_metrics) + 1, device=device)
    for sample in tqdm(dataloader.data, disable=not primary):
        rgb = sample["guidance"].to(device, non_blocking=True)
        lr = sample["lr"].to(device, non_blocking=True)
        prediction = model(rgb, lr)
        flipped_prediction = model(flip_lr(rgb), flip_lr(lr))
        prediction = post_process_depth(prediction, flipped_prediction).cpu().numpy().squeeze()
        target = sample["gt"].numpy().squeeze()

        prediction[prediction < args.min_depth_eval] = args.min_depth_eval
        prediction[prediction > args.max_depth_eval] = args.max_depth_eval
        prediction[np.isinf(prediction)] = args.max_depth_eval
        prediction[np.isnan(prediction)] = args.min_depth_eval
        valid = (target > args.min_depth_eval) & (target < args.max_depth_eval)
        totals[:-1] += torch.as_tensor(compute_errors(target[valid], prediction[valid]), device=device)
        totals[-1] += 1

    if args.distributed:
        dist.all_reduce(totals)
    if not primary:
        return None

    totals = totals.cpu()
    count = int(totals[-1].item())
    if count == 0:
        raise RuntimeError("The online evaluation split is empty.")
    means = totals[:-1] / count
    print(f"Computing errors for {count} eval samples, post_process: True")
    print(", ".join(f"{name}: {value:.4f}" for name, value in zip(eval_metrics, means)))
    return means[eval_metrics.index("rms")].item()


def save_checkpoint(model, path):
    temporary = NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            torch.save({"model": model.state_dict()}, temporary)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def train(gpu, args):
    primary = not args.distributed or dist.get_rank() == 0
    device = torch.device("cuda", gpu)
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = True

    network = RWNet(
        version=args.encoder,
        inv_depth=False,
        max_depth=args.max_depth,
        pretrained=args.pretrain,
        scale=args.scale,
    ).to(device)
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            network, device_ids=[gpu], find_unused_parameters=True
        )
    else:
        model = torch.nn.DataParallel(network, device_ids=[gpu])
    if args.checkpoint_path:
        checkpoint = torch.load(args.checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        del checkpoint

    optimizer = torch.optim.Adam(network.parameters(), lr=args.learning_rate)
    criterion = silog_loss(variance_focus=args.variance_focus)
    dataloader = DataLoader_nyu(args, "train")
    eval_loader = DataLoader_nyu(args, "online_eval") if args.do_online_eval else None
    output_dir = args.log_directory / args.model_name
    steps_per_epoch = len(dataloader.data)
    if steps_per_epoch == 0:
        raise RuntimeError("The training split is empty.")
    total_steps = args.num_epochs * steps_per_epoch
    end_lr = args.end_learning_rate if args.end_learning_rate != -1 else 0.1 * args.learning_rate

    global_step = 0
    best_rms = float("inf")
    best_path = None
    model.train()
    for epoch in range(args.num_epochs):
        if args.distributed:
            dataloader.train_sampler.set_epoch(epoch)
        for step, sample in enumerate(dataloader.data):
            optimizer.zero_grad()
            rgb = sample["guidance"].to(device, non_blocking=True)
            lr = sample["lr"].to(device, non_blocking=True)
            target = sample["gt"].to(device, non_blocking=True)
            prediction = model(rgb, lr)
            valid = (target > args.min_depth_eval) & (target < args.max_depth_eval)
            loss = criterion(prediction, target, valid)
            finite = torch.isfinite(loss.detach()).to(torch.int32)
            if args.distributed:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise RuntimeError(f"Non-finite training loss at step {global_step}.")

            loss.backward()
            current_lr = (args.learning_rate - end_lr) * (1 - global_step / total_steps) ** 0.9 + end_lr
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            optimizer.step()

            if primary and (global_step % args.log_freq == 0 or step + 1 == steps_per_epoch):
                print(
                    f"[epoch][s/s_per_e/gs]: [{epoch}][{step}/{steps_per_epoch}/{global_step}], "
                    f"lr: {current_lr:.12f}, loss: {loss.item():.12f}"
                )
            if eval_loader is not None and global_step and global_step % args.eval_freq == 0:
                model.eval()
                # Evaluation shards can have different lengths; call the model without DDP.
                rms = online_eval(network, eval_loader, device, args, primary)
                model.train()
                if primary and rms < best_rms:
                    path = output_dir / f"model-{global_step}-best_rms_{rms:.5f}"
                    save_checkpoint(model, path)
                    if best_path is not None and best_path != path:
                        best_path.unlink(missing_ok=True)
                    best_rms, best_path = rms, path
                    print(f"New best for rms. Saving model: /{path.name}")
            global_step += 1

        if primary and (epoch + 1) % 100 == 0:
            save_checkpoint(model, output_dir / f"epoch_{epoch + 1}")


def distributed_worker(gpu, gpu_count, args):
    torch.cuda.set_device(gpu)
    dist.init_process_group(
        backend=args.dist_backend, init_method=args.dist_url, world_size=gpu_count, rank=gpu
    )
    try:
        train(gpu, args)
    finally:
        dist.destroy_process_group()


def main():
    args = parse_args()
    for label, filename in (("Swin weights", args.pretrain), ("GD-Net checkpoint", args.checkpoint_path)):
        if filename and not Path(filename).is_file():
            raise FileNotFoundError(f"{label} not found: {filename}")
    gpu_count = torch.cuda.device_count()
    if gpu_count == 0:
        raise RuntimeError("Training requires a visible CUDA GPU.")

    (args.log_directory / args.model_name).mkdir(parents=True, exist_ok=True)
    if args.distributed:
        if args.dist_backend == "nccl" and not dist.is_nccl_available():
            raise RuntimeError("This PyTorch build does not support the NCCL backend.")
        mp.spawn(distributed_worker, nprocs=gpu_count, args=(gpu_count, args))
    else:
        if not 0 <= args.gpu < gpu_count:
            raise ValueError(f"--gpu must be between 0 and {gpu_count - 1}.")
        train(args.gpu, args)


if __name__ == "__main__":
    main()
