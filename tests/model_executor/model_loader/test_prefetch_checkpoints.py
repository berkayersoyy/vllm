# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for splitting checkpoint prefetch among the ranks of each node."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.model_loader import weight_utils

FILES = [f"model-{i:05d}-of-00011.safetensors" for i in range(11)]


class _InlineThread:
    def __init__(self, target, daemon):
        self.target = target

    def start(self):
        self.target()


def _prefetched_files(monkeypatch, files):
    prefetched = []
    monkeypatch.setattr(
        weight_utils, "threading", SimpleNamespace(Thread=_InlineThread)
    )
    monkeypatch.setattr(
        weight_utils, "_prefetch_checkpoint", lambda p, _: prefetched.append(p)
    )
    weight_utils._prefetch_all_checkpoints(files, num_prefetch_threads=1)
    return prefetched


@pytest.mark.parametrize("num_nodes,ranks_per_node", [(1, 1), (1, 4), (2, 4), (4, 2)])
def test_each_node_prefetches_all_files(monkeypatch, num_nodes, ranks_per_node):
    world_size = num_nodes * ranks_per_node
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: world_size > 1)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)
    monkeypatch.setattr(
        weight_utils, "get_node_count", lambda: num_nodes, raising=False
    )
    for node in range(num_nodes):
        node_files = []
        for local_rank in range(ranks_per_node):
            rank = node * ranks_per_node + local_rank
            world = SimpleNamespace(
                world_size=world_size, rank=rank, local_rank=local_rank
            )
            monkeypatch.setattr(torch.distributed, "get_rank", lambda r=rank: r)
            monkeypatch.setattr(weight_utils, "get_world_group", lambda w=world: w)
            node_files += _prefetched_files(monkeypatch, FILES)
        # The page cache is per node: each node must read the whole checkpoint.
        assert sorted(node_files) == FILES, f"node {node}"


@pytest.mark.parametrize(
    ("fs_type", "expected_prefetch"),
    [
        ("nfs", True),
        ("nfs4", True),
        ("lustre", True),
        ("ceph", True),
        ("ceph-fuse", True),
        ("fuse.ceph", True),
        ("ext4", False),
    ],
)
def test_safetensors_weights_iterator_prefetches_network_filesystems(
    monkeypatch, tmp_path, fs_type: str, expected_prefetch: bool
):
    from safetensors.torch import save_file

    st_path = tmp_path / "model-00001-of-00001.safetensors"
    save_file({"weight": torch.ones(4)}, str(st_path))

    prefetched: list[str] = []
    monkeypatch.setattr(weight_utils, "_get_fs_type", lambda _: fs_type)
    monkeypatch.setattr(weight_utils, "get_available_memory", lambda: 16 * 1024**3)
    monkeypatch.setattr(
        weight_utils,
        "_prefetch_all_checkpoints",
        lambda files, **_: prefetched.extend(files),
    )

    loaded = dict(
        weight_utils.safetensors_weights_iterator(
            [str(st_path)], use_tqdm_on_load=False
        )
    )
    assert torch.equal(loaded["weight"], torch.ones(4))
    assert (prefetched == [str(st_path)]) is expected_prefetch
