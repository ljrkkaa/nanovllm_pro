"""
nano-vllm 模型注册表
本模块提供了一个集中的方式来注册和加载不同的模型架构。
"""

from typing import Dict, Type, Any
from transformers import PretrainedConfig

from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.models.cpm4 import Cpm4ForCausalLM


class ModelRegistry:
    """用于管理不同模型架构的注册表。"""
    
    def __init__(self):
        self._model_map: Dict[str, Type] = {}
        self._register_default_models()
    
    def _register_default_models(self):
        """注册默认支持的模型。"""
        # 按架构名称注册（来自 config.json）
        self.register("MiniCPMForCausalLM", Cpm4ForCausalLM)
        self.register("Qwen3ForCausalLM", Qwen3ForCausalLM)
        
        # 按模型类型注册（替代映射）
        self.register("minicpm", Cpm4ForCausalLM)
        self.register("qwen3", Qwen3ForCausalLM)
        self.register("cpm4", Cpm4ForCausalLM)
        
        # 附加别名
        self.register("MiniCPM", Cpm4ForCausalLM)
        self.register("Qwen3", Qwen3ForCausalLM)
    
    def register(self, model_name: str, model_class: Type):
        """
        注册一个模型类。
        
        参数：
            model_name: 模型名称（架构或类型）
            model_class: 要注册的模型类
        """
        self._model_map[model_name] = model_class
    
    def get_model_class(self, model_identifier: str) -> Type:
        """
        通过标识符获取模型类。
        
        参数：
            model_identifier: 模型架构名称或类型
            
        返回：
            模型类
            
        抛出异常：
            ValueError: 如果模型不支持
        """
        if model_identifier in self._model_map:
            return self._model_map[model_identifier]
        
        raise ValueError(
            f"不支持的模型: {model_identifier}. "
            f"支持的模型: {list(self._model_map.keys())}"
        )
    
    def create_model(self, hf_config: PretrainedConfig):
        """
        根据 HuggingFace 配置创建模型实例。
        
        参数：
            hf_config: HuggingFace 配置对象
            
        返回：
            模型实例
        """
        # 首先尝试从架构获取模型 HuggingFace 的配置对象通常有 architectures 字段
        if hasattr(hf_config, 'architectures') and hf_config.architectures:
            architecture = hf_config.architectures[0]
            try:
                model_class = self.get_model_class(architecture)
                return model_class(hf_config)
            except ValueError:
                pass
        
        # 尝试从 model_type 获取模型
        if hasattr(hf_config, 'model_type') and hf_config.model_type:
            try:
                model_class = self.get_model_class(hf_config.model_type)
                return model_class(hf_config)
            except ValueError:
                pass
        
        # 备选方案：从配置类名推断
        config_class_name = hf_config.__class__.__name__
        if "MiniCPM" in config_class_name or "Cpm" in config_class_name:
            return Cpm4ForCausalLM(hf_config)
        elif "Qwen" in config_class_name:
            return Qwen3ForCausalLM(hf_config)
        
        # 如果全部失败，抛出带有帮助信息的错误
        available_models = list(self._model_map.keys())
        raise ValueError(
            f"无法从配置确定模型类型。"
            f"配置架构: {getattr(hf_config, 'architectures', None)}, "
            f"model_type: {getattr(hf_config, 'model_type', None)}, "
            f"配置类: {config_class_name}. "
            f"可用模型: {available_models}"
        )
    
    def list_supported_models(self) -> Dict[str, Type]:
        """返回所有已注册模型的副本。"""
        return self._model_map.copy()


# 全局注册表实例
model_registry = ModelRegistry()

# 便利函数
def register_model(model_name: str, model_class: Type):
    """全局注册一个新模型。"""
    model_registry.register(model_name, model_class)

def get_model_class(model_identifier: str) -> Type:
    """通过标识符获取模型类。"""
    return model_registry.get_model_class(model_identifier)

def create_model(hf_config: PretrainedConfig):
    """根据 HuggingFace 配置创建模型实例。"""
    return model_registry.create_model(hf_config)

def list_supported_models() -> Dict[str, Type]:
    """列出所有支持的模型。"""
    return model_registry.list_supported_models()
