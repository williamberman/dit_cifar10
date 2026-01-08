import os

rank = int(os.environ["RANK"])
local_rank = int(os.environ["LOCAL_RANK"])
world_size = int(os.environ["WORLD_SIZE"])

def main():
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.optim import AdamW
    from torch.nn.utils import clip_grad_norm_
    import time
    import argparse
    import wandb
    from dit import DiT
    from datasets import load_dataset
    from torchvision.utils import make_grid
    import numpy as np
    import torchvision.transforms.v2.functional as TF

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--experiment", type=str, default="cifar10_dit")
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--eval_every", type=int, default=10_000)
    parser.add_argument("--save_every", type=int, default=10_000)
    parser.add_argument("--ema_weight", type=float, default=0.9996)
    parser.add_argument("--ema_start_step", type=int, default=3_000)

    # dit small patch size 8
    # parser.add_argument("--patch_size", type=int, default=8)
    # parser.add_argument("--hidden_size", type=int, default=384)
    # parser.add_argument("--num_heads", type=int, default=6)
    # parser.add_argument("--depth", type=int, default=12)

    # dit XL patch size 2
    parser.add_argument("--patch_size", type=int, default=2)
    parser.add_argument("--hidden_size", type=int, default=1152)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--depth", type=int, default=28)

    args = parser.parse_args()

    # Calculate number of patches
    assert args.image_size % args.patch_size == 0
    num_patches = (args.image_size // args.patch_size) ** 2

    # Setup distributed
    dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    torch.cuda.empty_cache()

    # Load CIFAR-10 dataset from HuggingFace
    dataset = load_dataset("cifar10", split="train")

    # Create distributed sampler and data loader
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=4,
        collate_fn=lambda x: x,
        pin_memory=True,
        drop_last=True
    )
    dl = iter(dataloader)

    # Calculate steps per epoch for metrics
    steps_per_epoch = len(dataset) // (args.batch_size * world_size * args.grad_accum_steps)

    if local_rank == 0:
        print(f"steps_per_epoch: {steps_per_epoch}")

    # Initialize model
    model = DiT(
        patch_size=args.patch_size,
        num_patches=num_patches,
        hidden_size=args.hidden_size,
        num_heads=args.num_heads,
        depth=args.depth,
        in_channels=3,
        out_channels=3
    ).train().cuda()
    model = DDP(model, device_ids=[local_rank])

    # Optimizer
    optim = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )

    if args.ema_start_step is None or args.ema_start_step <= 0:
        ema_params = {k: v.clone() for k, v in model.module.state_dict().items()}
    else:
        ema_params = None

    # Initialize wandb
    if rank == 0:
        wandb.init(project="dit_cifar10", name=args.experiment, config=vars(args))

    step = 1
    num_t_buckets = 10
    epoch = 1

    while args.max_steps is None or step <= args.max_steps:
        t0 = time.perf_counter()
        total_loss = 0.0
        loss_by_t = torch.zeros(num_t_buckets, device='cuda')
        count_by_t = torch.zeros(num_t_buckets, device='cuda')

        for _ in range(args.grad_accum_steps):
            with torch.no_grad():
                try:
                    batch = next(dl)
                except StopIteration:
                    epoch += 1
                    sampler.set_epoch(epoch)
                    dl = iter(dataloader)
                    batch = next(dl)

                x = torch.stack([torch.from_numpy(np.array(it['img'])).cuda() for it in batch]).permute(0, 3, 1, 2).float()
                x = TF.resize(x, (args.image_size, args.image_size))
                x = x / 255.0 * 2.0 - 1.0
                batch_size = x.shape[0]

                # Sample timesteps (flow matching style)
                t = torch.sigmoid(torch.randn(batch_size, device='cuda') * 0.8 - 0.8)
                # 10% of the time use max noise (t=0)
                t = torch.where(torch.rand(batch_size, device='cuda') < 0.1, torch.zeros_like(t), t)

                # Add noise
                noise = torch.randn_like(x)
                x_noised = t[:, None, None, None] * x + (1 - t[:, None, None, None]) * noise
                target = x - noise  # Flow matching target

            # Forward pass
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x_noised, t)

            # Loss calculation
            pred = pred.float()
            v_pred = (pred - x_noised) / (1 - t + 1e-6)[:, None, None, None]
            loss = F.mse_loss(v_pred, target, reduction="none")
            loss = loss.mean(dim=(1, 2, 3)) / args.grad_accum_steps

            # Track loss by timestep bucket
            t_bucket = (t * num_t_buckets).long().clamp(0, num_t_buckets - 1)
            loss_by_t.scatter_add_(0, t_bucket, loss.detach())
            count_by_t.scatter_add_(0, t_bucket, torch.ones_like(loss))

            loss.mean().backward()
            total_loss += loss.mean().detach()

        # Gradient clipping and optimization
        grad_norm = clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optim.step()
        optim.zero_grad()

        # Update EMA params
        if ema_params is not None:
            with torch.no_grad():
                for k, v in model.module.state_dict().items():
                    ema_params[k].lerp_(v, 1 - args.ema_weight)
        elif step >= args.ema_start_step:
            ema_params = {k: v.clone() for k, v in model.module.state_dict().items()}

        # Aggregate losses across ranks
        dist.all_reduce(total_loss, op=dist.ReduceOp.AVG)
        dist.all_reduce(loss_by_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(count_by_t, op=dist.ReduceOp.SUM)
        avg_loss_by_t = loss_by_t / count_by_t.clamp(min=1)

        dist.barrier()

        step_time = time.perf_counter() - t0
        steps_per_sec = 1.0 / step_time
        steps_per_hour = steps_per_sec * 3600
        epochs_per_hour = steps_per_hour / steps_per_epoch

        # Logging
        if local_rank == 0:
            print(f"step {step:07d} | loss {total_loss.item():07.4f} | grad_norm {grad_norm.item():07.4f} | step_time {step_time:04.3f}s | steps/sec {steps_per_sec:05.2f} | steps/hr {steps_per_hour:07.1f} | epochs/hr {epochs_per_hour:05.2f}")

        if rank == 0 and step % args.log_every == 0:
            log_dict = {
                "loss": total_loss.item(),
                "grad_norm": grad_norm.item(),
                "step_time": step_time,
                "steps_per_sec": steps_per_sec,
                "steps_per_hour": steps_per_hour,
                "epochs_per_hour": epochs_per_hour,
            }

            # Log loss by timestep bucket
            for i in range(num_t_buckets):
                log_dict[f"loss_t_{i/num_t_buckets:.1f}_{(i+1)/num_t_buckets:.1f}"] = avg_loss_by_t[i].item()

            wandb.log(log_dict, step=step)

        # Save checkpoints
        if rank == 0 and args.experiment is not None and args.save_every is not None and step % args.save_every == 0:
            save_dir = args.experiment
            os.makedirs(save_dir, exist_ok=True)
            print("Saving checkpoint")
            torch.save(model.module.state_dict(), os.path.join(save_dir, f"model_{step}.pt"))
            if ema_params is not None:
                print("Saving EMA checkpoint")
                torch.save(ema_params, os.path.join(save_dir, f"model_ema_{step}.pt"))
            print("Saving optimizer checkpoint")
            torch.save(optim.state_dict(), os.path.join(save_dir, f"optim_{step}.pt"))
            print(f"Saved checkpoint at step {step}")

        # Evaluation
        if rank == 0 and args.eval_every is not None and step % args.eval_every == 0:
            for params in ['no_ema', 'ema']:
                with torch.no_grad():
                    eval_model = DiT(
                        patch_size=args.patch_size,
                        num_patches=num_patches,
                        hidden_size=args.hidden_size,
                        num_heads=args.num_heads,
                        depth=args.depth,
                        in_channels=3,
                        out_channels=3
                    ).eval().cuda()
                    if params == 'ema':
                        if ema_params is None:
                            continue
                        eval_model.load_state_dict(ema_params)
                    else:
                        eval_model.load_state_dict(model.module.state_dict())
                    
                    # Generate 25 samples
                    n_samples = 25
                    x = torch.randn(n_samples, 3, args.image_size, args.image_size, device='cuda')
                    
                    # Flow matching sampling with 50 steps
                    ts = torch.linspace(0.0, 1.0, 51, device='cuda')
                    for i in range(len(ts) - 1):
                        t = ts[i].expand(n_samples)
                        dt = ts[i + 1] - ts[i]
                        
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            pred = eval_model(x, t)
                        
                        pred = pred.float()
                        v = (pred - x) / (1 - t + 1e-6)[:, None, None, None]
                        x = x + dt * v
                    
                    x = x.clamp(-1, 1)
                    grid = make_grid(x, nrow=5, padding=2, normalize=True, value_range=(-1.0, 1.0))
                    
                    # Log to wandb
                    wandb.log({f"eval/samples_{params}": wandb.Image(grid)}, step=step)

        dist.barrier()

        step += 1

    print("Training completed!")


if __name__ == "__main__":
    main()
