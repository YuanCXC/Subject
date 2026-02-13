"""
yaml
k: v
"""
import os
import yaml
from dotenv import load_dotenv
from utils.path_tool import get_abs_path


# rag
def load_rag_config(config_path: str = get_abs_path('config/rag.yml'), encoding='utf-8'):
    """
    加载 RAG 相关配置。
    
    :param config_path: 配置文件路径
    :param encoding: 文件编码
    :return: 配置字典
    """
    with open(config_path, 'r', encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)

# chroma：向量数据库
def load_chroma_config(config_path: str = get_abs_path('config/chroma.yml'), encoding='utf-8'):
    """
    加载 Chroma 向量数据库配置。
    
    :param config_path: 配置文件路径
    :param encoding: 文件编码
    :return: 配置字典
    """
    with open(config_path, 'r', encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)

# prompts
def load_prompts_config(config_path: str = get_abs_path('config/prompts.yml'), encoding='utf-8'):
    """
    加载提示词模板路径配置。
    
    :param config_path: 配置文件路径
    :param encoding: 文件编码
    :return: 配置字典
    """
    with open(config_path, 'r', encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)

# agent
def load_agent_config(config_path: str = get_abs_path('config/agent.yml'), encoding='utf-8'):
    """
    加载智能体相关配置。
    
    :param config_path: 配置文件路径
    :param encoding: 文件编码
    :return: 配置字典
    """
    with open(config_path, 'r', encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)

# .env
def load_env(key):
    """
    加载环境变量。
    如果未加载 .env 文件，则先加载之。
    
    :param key: 环境变量名
    :return: 环境变量值
    """
    load_dotenv()
    return os.getenv(key)


rag_conf = load_rag_config()
chroma_conf = load_chroma_config()
prompts_conf = load_prompts_config()
agent_conf = load_agent_config()


if __name__ == '__main__':
    print(load_rag_config())
    print(load_env("SILICONFLOW_API_KEY"))