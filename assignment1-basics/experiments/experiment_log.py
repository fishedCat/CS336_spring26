import os
import sys
import time
import importlib.util as util
import inspect
from cs336_basics.train.config import *
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Optional


class ExperimentLogger:
    def __init__(
        self,
        log_dir: str,
        cfg: "Config",
        # config_path: str = "config.py",
        log_filename: str = "baseline1.md"
    ):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_path = os.path.join(self.log_dir, log_filename)

        # self.config = self._load_config(config_path)
        self.config = cfg

    def _load_config(self, config_path: str) -> Any:
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"找不到: {config_path}")

        # 根据文件路径创建模块规格对象（包含如何加载模块的信息）
        spec = util.spec_from_file_location("config", config_path)
        # 根据规格创建一个空的模块对象（此时模块还未执行代码）
        module = util.module_from_spec(spec)
        # 执行模块代码。此时 config.py 中的所有定义（类、变量等）被加载到 module 对象中
        spec.loader.exec_module(module)
        
        return module.Config()

        raise ValueError("config.py 中未找到 Config dataclass")

    def _dataclass_to_dict(self, obj: Any) -> dict:
        """递归将 dataclass 转为字典"""
        if is_dataclass(obj):
            result = {}
            for field in fields(obj):
                value = getattr(obj, field.name)
                result[field.name] = self._dataclass_to_dict(value)
            return result
        elif isinstance(obj, (list, tuple)):
            return [self._dataclass_to_dict(item) for item in obj]
        elif isinstance(obj, dict):
            return {k: self._dataclass_to_dict(v) for k, v in obj.items()}
        else:
            return obj

    def _format_value(self, value: Any) -> str:
        """格式化配置值为 Markdown 表格友好的字符串"""
        if value is None:
            return "`None`"
        elif isinstance(value, bool):
            return str(value)
        elif isinstance(value, int):
            return f"{value:,}"
        elif isinstance(value, float):
            if value < 0.001:
                return f"{value:.2e}"
            return f"{value}"
        elif isinstance(value, str):
            return f"`{value}`"
        else:
            return str(value)

    def _generate_config_section(self, name: str, config_dict: dict, parent_key: str = "") -> str:
        """递归生成配置部分的 Markdown"""
        lines = []

        for key, value in config_dict.items():
            full_key = f"{parent_key}.{key}" if parent_key else key

            if isinstance(value, dict):
                # 嵌套的 dataclass，递归处理
                lines.append(f"### {full_key}")
                lines.append("| 参数 | 值 |")
                lines.append("|------|-----|")
                for sub_key, sub_value in value.items():
                    lines.append(f"| `{sub_key}` | {self._format_value(sub_value)} |")
            else:
                lines.append(f"| `{key}` | {self._format_value(value)} |")

        return "\n".join(lines)

    def _generate_full_config_md(self) -> str:
        """生成完整的配置 Markdown"""
        config_dict = self._dataclass_to_dict(self.config)

        sections = []

        for section_name, section_data in config_dict.items():
            if not isinstance(section_data, dict):
                continue

            title_map = {
                "data": "数据配置 (DataConfig)",
                "model": "模型配置 (ModelConfig)",
                "optim": "优化器配置 (OptimConfig)",
                "train": "训练配置 (TrainConfig)",
                "wandb": "Wandb 配置 (WandbConfig)",
            }
            title = title_map.get(section_name, section_name)

            sections.append(f"## {title}")
            sections.append("| 参数 | 值 |")
            sections.append("|------|-----|")

            for key, value in section_data.items():
                sections.append(f"| `{key}` | {self._format_value(value)} |")

        return "\n".join(sections)

    def _estimate_model_size(self) -> str:
        """估算模型参数量"""
        try:
            model = self.config.model
            if model.d_ff is not None:
                d_ff = model.d_ff
            else:
                raw_d_ff = (8.0 / 3.0) * model.d_model
                d_ff = int((raw_d_ff + 63) // 64) * 64

            # 1. Token Embedding (vocab_size × d_model)
            # 2. 每个 Transformer Layer:
            #    - Attention: 4 个线性投影 (Q, K, V, O)，每个 d_model × d_model
            #    - SwiGLU: 3 个线性层 (d_model × d_ff)
            #    - RMSNorm: 2 个，每个 d_model
            # 3. Final RMSNorm d_model
            # 4. LM Head (d_model, vocab_size)

            # Token Embedding
            token_embed = model.vocab_size * model.d_model
            
            # 每个 Transformer Layer 参数
            attn_params = 4 * model.d_model * model.d_model
            # SwiGLU
            swiglu_params = 3 * model.d_model * d_ff
            # RMSNorm
            rmsnorm_params = 2 * model.d_model
            
            layer_params = attn_params + swiglu_params + rmsnorm_params
            
            # 3. Final RMSNorm + Output Linear (LM Head)
            final_rmsnorm = model.d_model
            output_linear = model.d_model * model.vocab_size
            
            # 总计
            total = token_embed + model.num_layers * layer_params + final_rmsnorm + output_linear

            if total > 1e9:
                return f"{total / 1e9:.2f}B"
            elif total > 1e6:
                return f"{total / 1e6:.2f}M"
            else:
                return f"{total / 1e3:.2f}K"
        except:
            return "无法估算"

    def log_experiment(
        self,
        run_name: str,
        results: Optional[dict] = None,
        notes: str = "运行完成",
        append_to_master: bool = True,
        master_log_path: str = "experiments_log.md"
    ) -> str:
        """
        记录一次实验的配置和结果到 Markdown
        Args:
            append_to_master: 是否同时追加到总实验日志
            master_log_path: 总实验日志文件路径

        Returns:
            生成的日志文件路径
        """
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        results = results or {}

        # 生成配置
        config_md = self._generate_full_config_md()
        model_size = self._estimate_model_size()

        # 结果表格
        result_lines = []
        if results:
            result_lines.append("## 实验结果")
            result_lines.append("| 指标 | 值 |")
            result_lines.append("|------|-----|")
            for key, value in results.items():
                if isinstance(value, float):
                    if value < 0.01:
                        formatted = f"{value:.4e}"
                    else:
                        formatted = f"{value:.4f}"
                else:
                    formatted = str(value)
                # 美化键名
                name_map = {
                    "best_val_loss": "最佳验证损失",
                    "final_train_loss": "最终训练损失",
                    "total_wall_time": "总 Wall Time (s)",
                }
                display_name = name_map.get(key, key)
                result_lines.append(f"| {display_name} | {formatted} |")

        # 完整的Markdown，不能进行缩进
        md_content = f"""# 实验记录: {run_name}

> 生成时间: {timestamp}
> 模型规模估算: {model_size}

---

## 实验概览

| 字段 | 值 |
|------|-----|
| **实验名称** | {run_name} |
| **时间戳** | {timestamp} |
| **设备** | {self.config.device} |
| **数据类型** | {self.config.train.torch_dtype} |
| **备注** | {notes if notes else "无"} |

---
{config_md}
{chr(10).join(result_lines)}

---

*本日志由 experiment_logger.py 自动生成*
"""

        # 写入日志
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write(md_content)

        # 追加到总实验日志
        if append_to_master:
            master_path = os.path.join(os.path.dirname(self.log_dir), master_log_path)
            os.makedirs(os.path.dirname(master_path) if os.path.dirname(master_path) else ".", exist_ok=True)

            # 提取关键结果用于摘要
            best_val = results.get("best_valid_loss", "-")
            final_train = results.get("final_train_loss", "-")
            wall_time = results.get("total_wall_time", "-")

            summary_line = f"\n| {run_name} | {timestamp.split()[0]} | {best_val} | {final_train} | {wall_time} | {notes} |"

            # 如果总日志不存在，先写表头
            if not os.path.exists(master_path):
                header = """# 实验总览日志

| 实验名称 | 日期 | 最佳 Val Loss | 最终 Train Loss | Wall Time (s) | 备注 |
|---------|------|--------------|----------------|--------------|------|
"""
                with open(master_path, "w", encoding="utf-8") as f:
                    f.write(header)

            with open(master_path, "a", encoding="utf-8") as f:
                f.write(summary_line)

        return self.log_path


# ============ 便捷函数 ============

def auto_log_experiment(
    log_dir: str,
    cfg: "Config",
    # config_path: str = "config.py",
    experiment_name: Optional[str] = None,
    file_name: Optional[str] = None,
    results: Optional[dict] = None,
    notes: str = "运行完成"
    ) -> str:
    logger = ExperimentLogger(log_dir=log_dir, cfg=cfg, log_filename=file_name,
    # config_path=config_path
    )
    return logger.log_experiment(run_name=experiment_name, results=results, notes=notes)


if __name__ == "__main__":
    try:
        path = auto_log_experiment(
            log_dir="experiments/log",
            config_path="cs336_basics/train/config.py",
            experiment_name="test_baseline",
            results={
                "best_valid_loss": 3.4212,
                "final_train_loss": 3.2511,
                "total_wall_time": 3600.5,
            },
        )
        print(f"日志已生成: {path}")
    except FileNotFoundError as e:
        print(f"测试需要 config.py 文件: {e}")