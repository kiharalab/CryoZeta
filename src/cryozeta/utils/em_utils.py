# Copyright (C) 2026 KiharaLab, Purdue University
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import torch


def sample_support_points(
    points: torch.Tensor, count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Thin support points by randomly dropping one point from each closest pair.

    Return the selected points and a Boolean mask aligned with the input.
    """
    distances = torch.cdist(points, points, p=2)
    distances.fill_diagonal_(float("inf"))
    pairs = torch.argsort(distances.flatten(), stable=True)
    size = points.size(0)
    mask = torch.ones(size, dtype=torch.bool)
    cursor = 0
    remaining = size
    while remaining > count:
        left, right = divmod(pairs[cursor].item(), size)
        cursor += 1
        if mask[left] and mask[right]:
            drop_left = torch.randint(0, 2, (1,)).item() == 0
            mask[left if drop_left else right] = False
            remaining -= 1

    return points[mask], mask
