import torch
import torch.distributed as dist
import os, subprocess
import numpy as np
from datetime import timedelta


class DistributedSetup:
    def __init__(self, defaultgpu=0):
        # Whether a launcher (SLURM / torchrun / JSM) put us in a multi-rank
        # job. Decided before the try block so the except below can tell a
        # genuine distributed failure apart from a plain single-GPU run.
        launched = any(
            os.environ.get(v) is not None
            for v in ("SLURM_NTASKS", "WORLD_SIZE", "JSM_NAMESPACE_SIZE")
        )
        try:
            # os.environ["MASTER_ADDR"] = "localhost"
            # os.environ["MASTER_PORT"] = "12355"
            if os.environ.get("SLURM_NTASKS") is not None:
                self.world_size = int(os.environ["SLURM_NTASKS"])
                self.rank = int(os.environ["SLURM_PROCID"])
                self.gpu = int(os.environ["SLURM_LOCALID"])
                os.environ["RANK"] = os.environ["SLURM_PROCID"]
            if os.environ.get("WORLD_SIZE") is not None:
                # these defined by torchrun
                self.world_size = int(os.environ["WORLD_SIZE"])
                self.rank = int(os.environ["RANK"])
                self.gpu = int(os.environ["LOCAL_RANK"])
            if os.environ.get("JSM_NAMESPACE_SIZE") is not None:
                self.world_size = int(os.environ["JSM_NAMESPACE_SIZE"])
                self.rank = int(os.environ["JSM_NAMESPACE_RANK"])
                self.gpu = int(os.environ["JSM_NAMESPACE_LOCAL_RANK"])
                os.environ["RANK"] = os.environ["JSM_NAMESPACE_RANK"]
            # timeout: 60 min, not the 10-min NCCL default. At startup only
            # local-main copies the dataset from `inputdir` to `mmapdir`
            # (see input_data.py); every other rank blocks in the following
            # all_reduce meanwhile, so the timeout must exceed the slowest
            # copy. Worst case observed on Polaris is 1814 s, which a 30-min
            # ceiling does not clear. Raising a watchdog is free when healthy
            # — it only bounds how long a stalled collective waits.
            #
            # device_id: binds this rank's device to the process group.
            # Without it dist.barrier() falls through to
            # torch._C._get_accelerator() and may put every rank on a node
            # onto device 0 ("all processes creating context on device 0",
            # per torch's own warning) — the likely reason barrier() alone
            # was unreliable after that copy. Binding here fixes every
            # barrier call site at once, including barrier(device), which
            # passes a torch.device where torch requires a list and is
            # silently ignored. Use self.gpu (an int) — torch.device("cpu")
            # has index None. Side effect: NCCL init becomes eager, so
            # communicator errors surface here, not at the first collective.
            dist.init_process_group(
                backend="nccl", world_size=self.world_size, rank=self.rank,
                timeout=timedelta(minutes=60),
                device_id=torch.device(f"cuda:{self.gpu}"),
            )
        except Exception:
            # Under a real launcher, failing to init must be fatal. Falling
            # back to world_size=1 would give every rank an independent
            # full-dataset run, all writing the same outdir, with no error.
            if launched:
                raise
            self.world_size = 1
            self.rank = 0
            self.gpu = defaultgpu

        self.device = torch.device(
            "cuda:{}".format(self.gpu) if torch.cuda.is_available() else "cpu"
        )
        # torch.cuda.set_device(self.device) #global, so cuda() correct
        self.isdistributed = self.world_size > 1

    def __del__(self):
        if dist.is_initialized():
            dist.destroy_process_group()


def all_reduce_list(data, device, op=dist.ReduceOp.SUM, average=False):
    data_tensor = torch.as_tensor(data, device=device)
    dist.all_reduce(data_tensor, op=op)
    if op == dist.ReduceOp.SUM and average:
        data_tensor = data_tensor / dist.get_world_size()
    data = data_tensor.tolist()
    return data


def all_reduce_scalar(s, device, op=dist.ReduceOp.MAX):
    if not dist.is_initialized():
        return s
    s_tensor = torch.as_tensor(s, device=device)
    dist.all_reduce(s_tensor, op=op)
    return s_tensor.item()


def reduce_scalar(s, device, rank=0, op=dist.ReduceOp.MAX):
    s_tensor = torch.as_tensor(s, device=device)
    dist.reduce(s_tensor, rank, op=op)
    return s_tensor.item()


def ismain():
    try:
        return int(os.environ["RANK"]) == 0
    except:
        return True

def islocalmain():
    try:
        return int(os.environ["LOCAL_RANK"]) == 0
    except:
        return True

def barrier(device_ids=None):
    if not dist.is_initialized():
        return
    dist.barrier(device_ids=device_ids)

def all_gather_varlen(s, device):
    s_tensor = torch.as_tensor(s, device=device)
    # tensor shape: [N_local, ...]
    assert s_tensor.dim() >= 1
    world_size = dist.get_world_size()

    # 1) Collect local lengths
    n_local = torch.tensor([s_tensor.size(0)], device=device, dtype=torch.int64)
    n_list = [torch.zeros_like(n_local) for _ in range(world_size)]
    dist.all_gather(n_list, n_local)
    lengths = [int(n.item()) for n in n_list]
    max_n = max(lengths)

    # 2) Pad to max_n along dim 0
    if s.size(0) < max_n:
        pad_shape = (max_n, *s_tensor.shape[1:])
        padded = torch.zeros(pad_shape, dtype=s_tensor.dtype, device=device)
        padded[:s_tensor.size(0)] = s_tensor
    else:
        padded = s_tensor

    # 3) Gather padded tensors
    gather_list = [torch.empty_like(padded) for _ in range(world_size)]
    dist.all_gather(gather_list, padded)

    # 4) Trim padding per rank and return list of pieces
    s_all = [g[:lengths[i]] for i, g in enumerate(gather_list)]
    return s_all  # list of tensors, one per rank
