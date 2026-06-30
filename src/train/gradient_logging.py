import json
import math
import os
from typing import Dict, Optional

import torch


def _to_dense(grad: torch.Tensor) -> torch.Tensor:
    if grad.is_sparse:
        grad = grad.coalesce().to_dense()
    return grad


class GradientStatsLogger:
    """Collect and persist gradient statistics for key flamingo modules."""

    def __init__(
        self,
        output_dir: str,
        log_every_n_steps: int = 1,
        include_child_modules: bool = True,
    ) -> None:
        self.log_every_n_steps = max(1, log_every_n_steps)
        self.include_child_modules = include_child_modules
        self.rank = self._detect_rank()
        self.enabled = self.rank in (-1, 0)

        self.output_dir = output_dir
        self.log_path = None
        self._warned_modules = set()
        if self.enabled:
            os.makedirs(self.output_dir, exist_ok=True)
            self.log_path = os.path.join(self.output_dir, f"gradient_stats_rank{self.rank}.jsonl")

    @staticmethod
    def _detect_rank() -> int:
        for env_key in ("LOCAL_RANK", "RANK"):
            value = os.environ.get(env_key)
            if value is not None:
                try:
                    return int(value)
                except ValueError:
                    continue

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            try:
                return torch.distributed.get_rank()
            except RuntimeError:
                pass

        return 0

    def close(self) -> None:
        """No-op for compatibility."""

    def log(
        self,
        model: torch.nn.Module,
        trainer_state,
        loss: Optional[torch.Tensor],
        backward_pass: int,
    ) -> None:
        if not self.enabled:
            return

        if backward_pass % self.log_every_n_steps != 0:
            return

        flamingo_processor = self._locate_flamingo_processor(model)
        if flamingo_processor is None:
            entry = {
                "backward_pass": backward_pass,
                "global_step": getattr(trainer_state, "global_step", None),
                "epoch": getattr(trainer_state, "epoch", None),
                "loss": self._safe_loss(loss),
                "status": "flamingo_processor_not_found",
            }
            self._write_entry(entry)
            return

        modules_stats = {}

        perceiver = getattr(flamingo_processor, "perceiver_resampler", None)
        if perceiver is not None:
            modules_stats.update(
                self._collect_module_with_layers(
                    perceiver,
                    base_name="perceiver_resampler",
                    layer_container=getattr(perceiver, "layers", None),
                )
            )

        dvp = getattr(flamingo_processor, "dvp", None)
        if dvp is not None:
            modules_stats.update(
                self._collect_dvp_stats(dvp)
            )

        gated_attention = getattr(flamingo_processor, "gated_attention", None)
        if gated_attention is not None:
            modules_stats.update(
                self._collect_module_with_layers(
                    gated_attention,
                    base_name="gated_attention",
                    layer_container=getattr(gated_attention, "layers", None),
                )
            )

        # Also monitor salience_head and decoder_adapter (attached to base model, not flamingo_processor)
        base_model = self._get_base_model(model)
        
        salience_head = getattr(base_model, "salience_head", None)
        if salience_head is not None:
            modules_stats["salience_head"] = self._collect_module_stats(salience_head)
            # Also collect projector children for detailed breakdown
            if hasattr(salience_head, "projector"):
                for idx, layer in enumerate(salience_head.projector):
                    if isinstance(layer, torch.nn.Linear):
                        modules_stats[f"salience_head.projector.{idx}"] = self._collect_module_stats(layer)
        
        decoder_adapter = getattr(base_model, "decoder_adapter", None)
        if decoder_adapter is not None:
            modules_stats["decoder_adapter"] = self._collect_module_stats(decoder_adapter)
            # Also collect MLP children for detailed breakdown
            if hasattr(decoder_adapter, "mlp"):
                for idx, layer in enumerate(decoder_adapter.mlp):
                    if isinstance(layer, torch.nn.Linear):
                        modules_stats[f"decoder_adapter.mlp.{idx}"] = self._collect_module_stats(layer)

        entry = {
            "backward_pass": backward_pass,
            "global_step": getattr(trainer_state, "global_step", None),
            "epoch": getattr(trainer_state, "epoch", None),
            "loss": self._safe_loss(loss),
            "modules": modules_stats,
        }

        self._write_entry(entry)
        self._maybe_console_alert(entry)

    def _safe_loss(self, loss: Optional[torch.Tensor]) -> Optional[float]:
        if loss is None:
            return None
        if isinstance(loss, torch.Tensor):
            try:
                return float(loss.detach().cpu())
            except Exception:
                return None
        try:
            return float(loss)
        except (TypeError, ValueError):
            return None

    def _collect_dvp_stats(self, module: torch.nn.Module) -> Dict[str, Dict[str, float]]:
        stats = {}
        stats.update(
            self._collect_module_with_layers(
                module,
                base_name="dvp",
                layer_container=getattr(module, "layers", None),
            )
        )

        # Include final norm if gradients available
        final_norm = getattr(module, "norm", None)
        if isinstance(final_norm, torch.nn.Module):
            stats["dvp.final_norm"] = self._collect_module_stats(final_norm)

        return stats

    def _collect_module_with_layers(
        self,
        module: torch.nn.Module,
        base_name: str,
        layer_container: Optional[torch.nn.Module] = None,
    ) -> Dict[str, Dict[str, float]]:
        stats = {base_name: self._collect_module_stats(module)}

        if layer_container is None:
            return stats

        if isinstance(layer_container, torch.nn.ModuleList):
            for idx, layer in enumerate(layer_container, 1):
                layer_name = f"{base_name}.layer_{idx:02d}"
                stats[layer_name] = self._collect_module_stats(layer)
                if self.include_child_modules:
                    stats.update(self._collect_direct_children(layer, layer_name))
        elif isinstance(layer_container, (tuple, list)):
            for idx, layer in enumerate(layer_container, 1):
                if not isinstance(layer, torch.nn.Module):
                    continue
                layer_name = f"{base_name}.layer_{idx:02d}"
                stats[layer_name] = self._collect_module_stats(layer)
                if self.include_child_modules:
                    stats.update(self._collect_direct_children(layer, layer_name))
        else:
            stats[f"{base_name}.layers"] = self._collect_module_stats(layer_container)

        return stats

    def _collect_direct_children(
        self,
        module: torch.nn.Module,
        base_name: str,
    ) -> Dict[str, Dict[str, float]]:
        stats = {}
        for child_name, child in module.named_children():
            if isinstance(child, (torch.nn.Parameter,)):
                continue
            child_stats = self._collect_module_stats(child)
            stats[f"{base_name}.{child_name}"] = child_stats
        return stats

    def _collect_module_stats(self, module: torch.nn.Module) -> Dict[str, float]:
        total_params = 0
        params_with_grad = 0
        total_elements = 0
        sum_grad = 0.0
        sum_abs_grad = 0.0
        sum_sq_grad = 0.0
        has_nan = False
        has_inf = False
        max_grad = -math.inf
        min_grad = math.inf

        for param in module.parameters(recurse=False):
            total_params += 1
            grad = param.grad
            if grad is None:
                continue

            params_with_grad += 1
            grad_tensor = _to_dense(grad.detach()).float()

            if torch.isnan(grad_tensor).any():
                has_nan = True
            if torch.isinf(grad_tensor).any():
                has_inf = True

            total_elements += grad_tensor.numel()
            sum_grad += grad_tensor.sum().item()
            sum_abs_grad += grad_tensor.abs().sum().item()
            sum_sq_grad += grad_tensor.pow(2).sum().item()
            max_grad = max(max_grad, grad_tensor.max().item())
            min_grad = min(min_grad, grad_tensor.min().item())

        if total_elements == 0:
            return {
                "total_parameters": total_params,
                "parameters_with_grad": params_with_grad,
                "num_elements": total_elements,
                "mean": None,
                "abs_mean": None,
                "l2_norm": None,
                "max": None if params_with_grad == 0 else max_grad,
                "min": None if params_with_grad == 0 else min_grad,
                "has_nan": has_nan,
                "has_inf": has_inf,
            }

        mean = sum_grad / total_elements
        abs_mean = sum_abs_grad / total_elements
        l2_norm = math.sqrt(sum_sq_grad)

        return {
            "total_parameters": total_params,
            "parameters_with_grad": params_with_grad,
            "num_elements": total_elements,
            "mean": mean,
            "abs_mean": abs_mean,
            "l2_norm": l2_norm,
            "max": max_grad,
            "min": min_grad,
            "has_nan": has_nan,
            "has_inf": has_inf,
        }

    def _locate_flamingo_processor(self, model: torch.nn.Module) -> Optional[torch.nn.Module]:
        visited = set()
        queue = [model]

        while queue:
            current = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)

            if hasattr(current, "flamingo_processor"):
                return getattr(current, "flamingo_processor")

            if hasattr(current, "get_base_model"):
                try:
                    base = current.get_base_model()
                    if base not in visited:
                        queue.append(base)
                except Exception:
                    pass

            for attr_name in ("model", "base_model", "module"):
                if hasattr(current, attr_name):
                    candidate = getattr(current, attr_name)
                    if isinstance(candidate, torch.nn.Module) and candidate not in visited:
                        queue.append(candidate)

        return None

    def _get_base_model(self, model: torch.nn.Module) -> torch.nn.Module:
        """
        Get the base model from a potentially wrapped model (LoRA, DDP, etc).
        Returns the innermost model that has salience_head/decoder_adapter attached.
        """
        visited = set()
        queue = [model]
        
        # First check the model itself
        if hasattr(model, "salience_head") or hasattr(model, "decoder_adapter"):
            return model

        while queue:
            current = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)

            # Check if this is the base model we're looking for
            if hasattr(current, "salience_head") or hasattr(current, "decoder_adapter"):
                return current

            if hasattr(current, "get_base_model"):
                try:
                    base = current.get_base_model()
                    if base not in visited:
                        queue.append(base)
                except Exception:
                    pass

            for attr_name in ("model", "base_model", "module"):
                if hasattr(current, attr_name):
                    candidate = getattr(current, attr_name)
                    if isinstance(candidate, torch.nn.Module) and candidate not in visited:
                        queue.append(candidate)

        return model  # Fallback to original model if not found

    def _write_entry(self, entry: Dict[str, object]) -> None:
        if not self.enabled or self.log_path is None:
            return

        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:
            # Swallow logging errors to avoid breaking training
            pass

    def _maybe_console_alert(self, entry: Dict[str, object]) -> None:
        modules = entry.get("modules") or {}
        for module_name, stats in modules.items():
            if not isinstance(stats, dict):
                continue
            if module_name in self._warned_modules:
                continue

            l2_norm = stats.get("l2_norm")
            has_nan = stats.get("has_nan")
            has_inf = stats.get("has_inf")

            if has_nan or has_inf:
                print(
                    f"[GradientStatsLogger] Detected {'NaN' if has_nan else ''}{' and ' if has_nan and has_inf else ''}{'Inf' if has_inf else ''} gradients in {module_name} at backward pass {entry.get('backward_pass')}"
                )
                self._warned_modules.add(module_name)
            elif l2_norm == 0 and stats.get("num_elements"):
                print(
                    f"[GradientStatsLogger] Zero L2 norm gradients in {module_name} at backward pass {entry.get('backward_pass')}"
                )
                self._warned_modules.add(module_name)

