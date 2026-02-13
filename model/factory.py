from abc import ABC, abstractmethod
from typing import Optional
import os

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

# Tongyi
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings

# OpenAI
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Ollama
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings

# Zhipu
from langchain_community.chat_models import ChatZhipuAI
from langchain_community.embeddings import ZhipuAIEmbeddings

from utils.config_handler import rag_conf, load_env
from utils.logger_handler import logger

class BaseModelFactory(ABC):
    @abstractmethod
    def generate(self) -> Optional[Embeddings | BaseChatModel]:
        """
        生成模型的抽象方法，子类必须实现。
        """
        pass


class ChatModelFactory(BaseModelFactory):
    def generate(self) -> Optional[Embeddings | BaseChatModel]:
        """
        根据配置文件生成对应的聊天模型实例。
        支持的提供商：tongyi, openai, siliconflow, ollama, zhipu。

        :return: 初始化的聊天模型实例
        :raises ValueError: 如果提供商不支持
        """
        config = rag_conf.get('chat_model',{})
        provider = config.get('provider', 'tongyi').lower()
        model_name = config.get('model_name')
        temperature = config.get('temperature', 0.1)
        base_url = config.get('openai_base_url')

        logger.info(f"初始化聊天模型：provider={provider}, Model={model_name}")

        try:
            if provider == 'tongyi':
                return ChatTongyi(
                    model=model_name,
                    api_key=load_env("DASHSCOPE_API_KEY"),
                    temperature=temperature
                )

            elif provider in ['openai', 'siliconflow']:
                api_key = load_env("SILICONFLOW_API_KEY") if provider == 'siliconflow' else load_env("OPENAI_API_KEY")
                default_base_url = "https://api.siliconflow.cn/v1" if provider == 'siliconflow' else None

                return ChatOpenAI(
                    model=model_name,
                    api_key=api_key,
                    base_url=base_url or default_base_url,
                    temperature=temperature
                )

            elif provider == 'ollama':
                return ChatOllama(
                    model=model_name,
                    base_url=base_url or "http://localhost:11434",
                    temperature=temperature
                )

            elif provider == 'zhipu':
                return ChatZhipuAI(
                    model=model_name,
                    api_key=load_env("ZHIPUAI_API_KEY"),
                    temperature=temperature
                )

            else:
                logger.error(f"不支持的聊天模型提供商: {provider}")
                raise ValueError(f"不支持的提供商: {provider}")

        except Exception as e:
            logger.error(f"初始化聊天模型失败: {str(e)}")
            raise e


class EmbeddingsFactory(BaseModelFactory):
    def generate(self) -> Optional[Embeddings]:
        """
        根据配置文件生成对应的嵌入模型实例。
        支持的提供商：tongyi, openai, siliconflow, ollama, zhipu。

        :return: 初始化的嵌入模型实例
        :raises ValueError: 如果提供商不支持
        """
        config = rag_conf.get('embedding_model', {})
        provider = config.get('provider', 'tongyi').lower()
        model_name = config.get('model_name')

        logger.info(f"初始化嵌入模型: Provider={provider}, Model={model_name}")

        try:
            if provider == 'tongyi':
                return DashScopeEmbeddings(
                    model=model_name,
                    dashscope_api_key=load_env("DASHSCOPE_API_KEY")
                )

            elif provider in ['openai', 'siliconflow']:
                api_key = load_env("SILICONFLOW_API_KEY") if provider == 'siliconflow' else load_env("OPENAI_API_KEY")
                default_base_url = "https://api.siliconflow.cn/v1" if provider == 'siliconflow' else rag_conf.get(
                    'chat_model', {}).get('openai_base_url')

                # BAAI/bge-m3 模型的 chunk_size 限制为 50
                # SiliconFlow的批量大小限制为64
                chunk_size = 50 if provider == 'siliconflow' else 1000

                return OpenAIEmbeddings(
                    model=model_name,
                    api_key=api_key,
                    base_url=default_base_url,
                    chunk_size=chunk_size
                )

            elif provider == 'ollama':
                return OllamaEmbeddings(
                    model=model_name,
                    base_url="http://localhost:11434"
                )

            elif provider == 'zhipu':
                return ZhipuAIEmbeddings(
                    model=model_name,
                    api_key=load_env("ZHIPUAI_API_KEY")
                )

            else:
                logger.error(f"不支持的嵌入提供商: {provider}")
                raise ValueError(f"不支持的提供商: {provider}")

        except Exception as e:
            logger.error(f"初始化嵌入模型失败: {str(e)}")
            raise e



chat_model = ChatModelFactory().generate()
embed_model = EmbeddingsFactory().generate()




if __name__ == '__main__':
    # 测试聊天模型
    test_prompt = "你好"
    response = chat_model.invoke(test_prompt)
    print(f"聊天模型响应: {response.content}")

    # 测试嵌入模型
    test_embedding = embed_model.embed_query(test_prompt)
    print(f"嵌入模型向量: {test_embedding[:5]}...")  # 打印前5个维度