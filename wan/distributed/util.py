# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import torch
import torch.distributed as dist
from typing import List, Any, Optional


def init_distributed_group() -> None:
    """
    Initializes the default distributed process group if it's not already initialized.
    This is typically used for setting up communication between processes in distributed training.
    """
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl')


def get_rank() -> int:
    """
    Returns the rank of the current process in the default distributed process group.
    Returns 0 if distributed training is not initialized.

    Returns:
        int: The rank of the current process.
    """
    if not dist.is_initialized():
        return 0
    return dist.get_rank()


def get_world_size() -> int:
    """
    Returns the total number of processes in the default distributed process group.
    Returns 1 if distributed training is not initialized.

    Returns:
        int: The total number of processes.
    """
    if not dist.is_initialized():
        return 1
    return dist.get_world_size()


def all_to_all(x: torch.Tensor, scatter_dim: int, gather_dim: int, group: Optional[Any] = None, **kwargs: Any) -> torch.Tensor:
    """
    Performs an all-to-all communication operation.
    It scatters the input tensor `x` along `scatter_dim` across all processes
    and gathers the results along `gather_dim`.

    Args:
        x (torch.Tensor): The input tensor to be scattered and gathered.
        scatter_dim (int): The dimension along which to scatter the tensor.
        gather_dim (int): The dimension along which to gather the results.
        group (Optional[Any]): The process group to work on. Defaults to the default group.
        **kwargs (Any): Additional keyword arguments passed to `dist.all_to_all`.

    Returns:
        torch.Tensor: The output tensor after the all-to-all operation.
    """
    world_size = get_world_size()
    if world_size > 1:
        inputs = [u.contiguous() for u in x.chunk(world_size, dim=scatter_dim)]
        outputs = [torch.empty_like(u) for u in inputs]
        dist.all_to_all(outputs, inputs, group=group, **kwargs)
        x = torch.cat(outputs, dim=gather_dim).contiguous()
    return x


def all_gather(tensor: torch.Tensor) -> List[torch.Tensor]:
    """
    Gathers tensors from all participating processes into a list.

    Args:
        tensor (torch.Tensor): The tensor to be gathered from the current process.

    Returns:
        List[torch.Tensor]: A list containing the gathered tensors from all processes.
    """
    world_size = get_world_size()
    if world_size == 1:
        return [tensor]
    tensor_list = [torch.empty_like(tensor) for _ in range(world_size)]
    torch.distributed.all_gather(tensor_list, tensor)
    return tensor_list


def gather_forward(input: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Gathers input tensors from all processes along a specified dimension.
    This is typically used in sequence parallel setups to combine parts of a sequence.

    Args:
        input (torch.Tensor): The input tensor from the current process.
        dim (int): The dimension along which to concatenate the gathered tensors.

    Returns:
        torch.Tensor: The concatenated tensor after gathering from all processes.
    """
    world_size = get_world_size()
    if world_size == 1:
        return input

    output = all_gather(input)
    return torch.cat(output, dim=dim).contiguous()