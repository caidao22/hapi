import torch
import torch.distributed as dist
import os, subprocess
import numpy as np


class DistributedSetup:
    def __init__(self, defaultgpu=0):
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
            dist.init_process_group(
                backend="nccl", world_size=self.world_size, rank=self.rank
            )
        except:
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
    try:
        s_tensor = torch.as_tensor(s, device=device)
        dist.all_reduce(s_tensor, op=op)
        return s_tensor.item()
    except:
        return s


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
    try:
        dist.barrier(device_ids=device_ids)
    except:
        pass
