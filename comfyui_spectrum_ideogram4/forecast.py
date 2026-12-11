from __future__ import annotations

from collections.abc import Sequence

import torch


class HistoryWeightForecaster:
    """Chebyshev ridge forecasting with model-dtype feature history.

    History snapshots are kept in one preallocated ring buffer so a forecast
    needs a single vectorized transfer/weighted sum instead of streaming every
    entry one by one. ``auto`` storage prefers the GPU when a bounded history
    budget fits comfortably in free VRAM, which removes host-to-device copies
    from selected steps entirely.
    """

    def __init__(
        self,
        degree: int = 4,
        ridge_lambda: float = 0.1,
        max_history: int = 8,
        chunk_bytes: int = 32 * 1024 * 1024,
        history_storage: str = "auto",
    ) -> None:
        self.degree = int(degree)
        self.ridge_lambda = float(ridge_lambda)
        self.max_history = int(max_history)
        self.chunk_bytes = int(chunk_bytes)
        self.history_storage = str(history_storage)
        if self.degree < 1:
            raise ValueError("degree must be >= 1")
        if self.ridge_lambda < 0.0:
            raise ValueError("ridge_lambda must be >= 0")
        if self.max_history < max(2, self.degree + 1):
            raise ValueError("max_history is too small for the requested polynomial degree")
        if self.chunk_bytes < 4096:
            raise ValueError("chunk_bytes must be >= 4096")
        if self.history_storage not in {"auto", "system_ram", "vram"}:
            raise ValueError("history_storage must be 'auto', 'system_ram' or 'vram'")
        self.reset()

    def reset(self) -> None:
        self._history_coordinates: list[float] = []
        self._history_slots: list[int] = []
        self._stack: torch.Tensor | None = None
        self._stack_capacity = 0
        self._stack_pinned = False
        self._resolved_storage: str | None = None
        self._feature_shape: tuple[int, ...] | None = None
        self._feature_dtype: torch.dtype | None = None
        self._history_device: torch.device | None = None
        self._generation = 0
        self._factor_generation = -1
        self._design: torch.Tensor | None = None
        self._cholesky: torch.Tensor | None = None
        self._factorization_count = 0
        self._jitter_attempts = 0
        self.last_prediction_chunk_count = 0
        self.last_prediction_max_fp32_elements = 0

    @property
    def history_length(self) -> int:
        return len(self._history_coordinates)

    @property
    def feature_shape(self) -> tuple[int, ...] | None:
        return self._feature_shape

    @property
    def feature_dtype(self) -> torch.dtype | None:
        return self._feature_dtype

    @property
    def history_device(self) -> torch.device | None:
        return self._history_device

    @property
    def storage_device(self) -> torch.device | None:
        return self._history_device

    @property
    def resolved_storage(self) -> str | None:
        return self._resolved_storage

    @property
    def factorization_count(self) -> int:
        return self._factorization_count

    @property
    def jitter_attempts(self) -> int:
        return self._jitter_attempts

    @property
    def persistent_tensor_bytes(self) -> int:
        tensors = [tensor for tensor in (self._design, self._cholesky) if tensor is not None]
        stack_bytes = 0
        if self._stack is not None:
            stack_bytes = self._stack.numel() * self._stack.element_size()
        return stack_bytes + sum(tensor.numel() * tensor.element_size() for tensor in tensors)

    @property
    def history_tensor_bytes(self) -> int:
        if self._stack is None:
            return 0
        return self.history_length * self._stack[0].numel() * self._stack.element_size()

    @property
    def capacity(self) -> int:
        return self._stack_capacity

    def ready(self, minimum: int | None = None) -> bool:
        required = max(2, self.degree + 1, int(minimum or 0))
        return len(self._history_coordinates) >= required

    @staticmethod
    def chebyshev_design(coordinates: torch.Tensor, degree: int) -> torch.Tensor:
        x = coordinates.reshape(-1, 1).to(device="cpu", dtype=torch.float32)
        columns = [torch.ones_like(x)]
        if degree >= 1:
            columns.append(x)
        for _ in range(2, degree + 1):
            columns.append(2.0 * x * columns[-1] - columns[-2])
        return torch.cat(columns[: degree + 1], dim=1)

    def _storage_choice(self, feature: torch.Tensor) -> tuple[str, torch.device, int]:
        entry_bytes = feature.numel() * feature.element_size()
        if self.history_storage == "vram":
            if torch.cuda.is_available():
                device = feature.device if feature.is_cuda else torch.device("cuda", torch.cuda.current_device())
                return "vram", device, self.max_history
            return "system_ram", torch.device("cpu"), self.max_history
        if self.history_storage == "system_ram":
            return "system_ram", torch.device("cpu"), self.max_history

        # auto: keep only as many entries as fit in free VRAM with a reserve.
        if feature.is_cuda and torch.cuda.is_available():
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(feature.device)
                reserve_bytes = max(1 << 30, int(total_bytes * 0.12))
                available = max(0, int(free_bytes) - reserve_bytes)
                capacity = min(self.max_history, available // max(entry_bytes, 1))
                if capacity >= max(2, self.degree + 1):
                    return "vram", feature.device, capacity
            except (RuntimeError, TypeError, ValueError):
                pass
        return "system_ram", torch.device("cpu"), self.max_history

    def _allocate_stack(self, feature: torch.Tensor) -> None:
        total_numel = 1
        for size in self._feature_shape:
            total_numel *= size
        resolved, device, capacity = self._storage_choice(feature)
        self._resolved_storage = resolved
        self._stack_device = device
        capacity = max(capacity, max(2, self.degree + 1))
        self._stack_capacity = min(capacity, self.max_history)

        if resolved == "system_ram":
            try:
                stack = torch.empty(
                    (self._stack_capacity, total_numel),
                    dtype=self._feature_dtype,
                    pin_memory=True,
                )
                self._stack_pinned = True
            except (RuntimeError, MemoryError):
                stack = torch.empty(
                    (self._stack_capacity, total_numel),
                    dtype=self._feature_dtype,
                    device=torch.device("cpu"),
                )
                self._stack_pinned = False
            self._history_device = torch.device("cpu")
        else:
            stack = torch.empty(
                (self._stack_capacity, total_numel),
                dtype=self._feature_dtype,
                device=device,
            )
            self._stack_pinned = False
            self._history_device = device
        self._stack = stack

    def update(self, coordinate: float, feature: torch.Tensor, *, take_ownership: bool = False) -> None:
        if not torch.is_tensor(feature) or not feature.dtype.is_floating_point:
            raise ValueError("Spectrum history features must be floating-point tensors")
        shape = tuple(int(value) for value in feature.shape)
        if len(shape) < 2:
            raise ValueError("Spectrum history features must have a branch dimension and feature dimensions")
        if self._feature_shape is None:
            self._feature_shape = shape
            self._feature_dtype = feature.dtype
        elif shape != self._feature_shape:
            raise ValueError(f"feature shape changed from {self._feature_shape} to {shape}")
        elif feature.dtype != self._feature_dtype:
            raise ValueError(f"feature dtype changed from {self._feature_dtype} to {feature.dtype}")

        if self._stack is None:
            self._allocate_stack(feature)

        if len(self._history_coordinates) < self._stack_capacity:
            slot = len(self._history_coordinates)
            self._history_slots.append(slot)
        else:
            slot = self._history_slots.pop(0)
            self._history_coordinates.pop(0)
            self._history_slots.append(slot)
        self._history_coordinates.append(float(coordinate))

        destination = self._stack[slot]
        source = feature.detach().reshape(-1)
        destination.copy_(source, non_blocking=False)
        self._generation += 1
        self._design = None
        self._cholesky = None

    def _ensure_factorization(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.ready():
            raise RuntimeError("Spectrum forecaster does not have enough actual history")
        if (
            self._factor_generation == self._generation
            and self._design is not None
            and self._cholesky is not None
        ):
            return self._design, self._cholesky

        coords = torch.tensor(self._history_coordinates, dtype=torch.float32)
        design = self.chebyshev_design(coords, self.degree)
        gram = design.transpose(0, 1) @ design
        eye = torch.eye(gram.shape[0], dtype=torch.float32)
        base = gram + self.ridge_lambda * eye
        diagonal_scale = max(float(gram.diag().abs().mean().item()), 1.0)
        jitters = (0.0, 1e-8, 1e-7, 1e-6, 1e-5)
        last_error: RuntimeError | None = None
        cholesky = None
        for attempt, multiplier in enumerate(jitters):
            try:
                cholesky = torch.linalg.cholesky(base + (diagonal_scale * multiplier) * eye)
                self._jitter_attempts += attempt
                break
            except RuntimeError as exc:
                last_error = exc
        if cholesky is None:
            raise RuntimeError("Spectrum ridge factorization failed after bounded jitter attempts") from last_error

        self._design = design
        self._cholesky = cholesky
        self._factor_generation = self._generation
        self._factorization_count += 1
        return design, cholesky

    def _spectral_weights(self, coordinate: float) -> torch.Tensor:
        design, cholesky = self._ensure_factorization()
        phi = self.chebyshev_design(torch.tensor([float(coordinate)]), self.degree)
        solved = torch.cholesky_solve(design.transpose(0, 1), cholesky)
        return (phi @ solved).reshape(-1)

    def _linear_weights(self, coordinate: float) -> torch.Tensor:
        weights = torch.zeros(len(self._history_coordinates), dtype=torch.float32)
        if len(self._history_coordinates) == 1:
            weights[-1] = 1.0
            return weights
        previous = self._history_coordinates[-2]
        latest = self._history_coordinates[-1]
        spacing = latest - previous
        if abs(spacing) <= 1e-12:
            weights[-1] = 1.0
            return weights
        ratio = (float(coordinate) - latest) / spacing
        weights[-2] = -ratio
        weights[-1] = 1.0 + ratio
        return weights

    def combined_weights(self, coordinate: float, blend_weight: float) -> torch.Tensor:
        blend = float(blend_weight)
        if not 0.0 <= blend <= 1.0:
            raise ValueError("blend_weight must be in [0, 1]")
        spectral = self._spectral_weights(coordinate)
        if blend >= 1.0 - 1e-12:
            return spectral
        return blend * spectral + (1.0 - blend) * self._linear_weights(coordinate)

    def _chunk_elements(self, device: torch.device) -> int:
        target_bytes = self.chunk_bytes
        if device.type == "cuda" and torch.cuda.is_available():
            try:
                free_bytes, _ = torch.cuda.mem_get_info(device)
                target_bytes = min(target_bytes, max(4 * 1024 * 1024, int(free_bytes) // 16))
            except (RuntimeError, TypeError):
                pass
        return max(1024, target_bytes // 4)

    def _normalize_rows(self, rows: Sequence[int] | None) -> tuple[int, ...]:
        if self._feature_shape is None:
            raise RuntimeError("Spectrum forecaster has no feature shape")
        branch_count = self._feature_shape[0]
        resolved = tuple(range(branch_count)) if rows is None else tuple(int(value) for value in rows)
        if not resolved:
            raise ValueError("row selection cannot be empty")
        if any(row < 0 or row >= branch_count for row in resolved):
            raise ValueError(f"row selection {resolved} is outside branch count {branch_count}")
        return resolved

    def predict(
        self,
        coordinate: float,
        blend_weight: float,
        *,
        rows: Sequence[int] | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if self._feature_shape is None or self._feature_dtype is None:
            raise RuntimeError("Spectrum forecaster has no actual history")
        return self._predict_with_weights(
            self.combined_weights(coordinate, blend_weight),
            rows=rows,
            device=device,
            dtype=dtype,
        )

    def predict_one_point_hold(
        self,
        *,
        rows: Sequence[int] | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if len(self._history_coordinates) != 1:
            raise RuntimeError("one-point hold requires exactly one actual history entry")
        return self._predict_with_weights(
            torch.ones(1, dtype=torch.float32),
            rows=rows,
            device=device,
            dtype=dtype,
        )

    def _history_length(self) -> int:
        return len(self._history_coordinates)

    def _slot_weights(
        self,
        weights: torch.Tensor,
        target_device: torch.device,
    ) -> tuple[torch.Tensor, int]:
        active = self._history_length()
        if active == 0 or self._stack is None:
            raise RuntimeError("Spectrum forecaster has no actual history")
        scalars = tuple(float(weight) for weight in weights.tolist())
        if active < self._stack_capacity:
            # Partially filled ring buffer: slots are 0..active-1 in history order.
            return torch.tensor(scalars, dtype=torch.float32).to(target_device), active
        # Full ring buffer: history slots are a rotated permutation; map weights
        # back into physical slot order so the stacked rows can be used directly.
        slot_weights = torch.zeros(self._stack_capacity, dtype=torch.float32)
        for scalar, slot in zip(scalars, self._history_slots, strict=True):
            slot_weights[slot] += scalar
        return slot_weights.to(target_device), self._stack_capacity

    def _predict_with_weights(
        self,
        weights: torch.Tensor,
        *,
        rows: Sequence[int] | None,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> torch.Tensor:
        if self._feature_shape is None or self._feature_dtype is None or self._stack is None:
            raise RuntimeError("Spectrum forecaster has no actual history")
        if weights.ndim != 1 or weights.numel() != len(self._history_coordinates):
            raise ValueError("prediction weights must match actual history length")
        resolved_rows = self._normalize_rows(rows)
        target_device = torch.device(device or "cpu")
        target_dtype = dtype or self._feature_dtype
        if not target_dtype.is_floating_point:
            raise ValueError("prediction dtype must be floating point")

        tail_shape = self._feature_shape[1:]
        tail_numel = 1
        for size in tail_shape:
            tail_numel *= size
        result = torch.empty((len(resolved_rows), *tail_shape), device=target_device, dtype=target_dtype)
        result_flat = result.reshape(-1)
        slot_weights, active = self._slot_weights(weights, target_device)
        chunk_elements = min(self._chunk_elements(target_device), tail_numel)
        self.last_prediction_chunk_count = 0
        self.last_prediction_max_fp32_elements = 0

        for target_row, source_row in enumerate(resolved_rows):
            source_base = source_row * tail_numel
            target_base = target_row * tail_numel
            for offset in range(0, tail_numel, chunk_elements):
                length = min(chunk_elements, tail_numel - offset)
                if active < self._stack_capacity:
                    history_chunk = self._stack[:active, source_base + offset : source_base + offset + length]
                else:
                    history_chunk = self._stack[:, source_base + offset : source_base + offset + length]

                if history_chunk.device.type == "cpu" and target_device.type == "cuda":
                    # Move in the stored dtype first, then cast on the GPU. Native
                    # dtype transfer halves host traffic and avoids CPU-side casts.
                    history_chunk = history_chunk.to(
                        device=target_device,
                        non_blocking=self._stack_pinned,
                    )
                    if history_chunk.dtype != torch.float32:
                        history_chunk = history_chunk.to(torch.float32)
                elif history_chunk.dtype != torch.float32:
                    history_chunk = history_chunk.to(torch.float32)
                weighted = torch.matmul(slot_weights.unsqueeze(0), history_chunk).reshape(-1)
                result_flat.narrow(0, target_base + offset, length).copy_(weighted.to(target_dtype))
                self.last_prediction_chunk_count += 1
                self.last_prediction_max_fp32_elements = max(
                    self.last_prediction_max_fp32_elements, history_chunk.numel()
                )
        return result
