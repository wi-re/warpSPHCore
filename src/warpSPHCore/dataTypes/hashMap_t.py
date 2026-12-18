"""Tensor descriptor for compact hash grids shared by both backends."""

from dataclasses import dataclass

import torch


@dataclass
class CompactHashMap:
    sortedPositions: torch.Tensor
    sortedSupports: torch.Tensor
    sortIndex: torch.Tensor

    hashTable: torch.Tensor
    sortedCellTable: torch.Tensor

    qMin: torch.Tensor
    qMax: torch.Tensor
    hCell: float
    numCells: torch.Tensor
    mode_uint: int
    D: int
    searchRadius: int
    numOffsets: int
    cellOffsets: torch.Tensor

