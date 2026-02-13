"""
RAG分类判断服务类: 用户输入器械信息，搜索参考资料，将信息和参考资料提交给模型，让模型进行分类判断
"""
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from rag.vector_store import VectorStoreService
from utils.prompt_loader import load_rag_classification_prompts
from model.factory import chat_model


class RagClassificationService(object):
    """
    RAG（检索增强生成）分类判断服务类。
    负责接收用户输入的器械信息，从向量数据库检索相关资料（类似案例），
    构建提示词，并调用大模型生成分类建议。
    """

    def __init__(self):
        """
        初始化服务。
        加载向量数据库服务、检索器、提示词模板和大模型。
        """
        self.vector_store = VectorStoreService()
        self.retriever = self.vector_store.get_retriever()
        self.prompt_text = load_rag_classification_prompts()
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)
        self.model = chat_model
        self.chain = self._init_chain()

    def _init_chain(self):
        """
        初始化处理链。
        构建 PromptTemplate | ChatModel | OutputParser 的处理流。

        :return: LangChain 处理链对象
        """
        chain = self.prompt_template | self.model | StrOutputParser()
        return chain

    def retriever_docs(self, query: str) -> list[Document]:
        """
        根据查询语句检索相关文档。
        使用 VectorStoreService 的 search 方法（支持混合检索+重排序）

        :param query: 用户查询语句
        :return: 检索到的文档列表
        """
        return self.vector_store.search(query)

    def classify(self, query: str) -> str:
        """
        执行 RAG 分类判断流程。
        1. 检索相关文档。
        2. 格式化上下文。
        3. 调用模型生成分类建议。

        :param query: 用户输入的器械描述
        :return: 模型生成的分类建议字符串
        """
        context_docs = self.retriever_docs(query)
        context = ""
        counter = 0
        for doc in context_docs:
            counter += 1
            # 假设文档内容已经包含了足够的信息，这里简单格式化
            context += f"【参考案例{counter}】:\n内容：{doc.page_content}\n元数据：{doc.metadata}\n"

        return self.chain.invoke(
            {
                "input": query,
                "context": context
            }
        )


if __name__ == '__main__':
    # 简单测试
    service = RagClassificationService()
    # 注意：如果知识库为空，这里检索结果也会为空，模型将基于通用知识回答
    print(service.classify("一次性使用宫颈刷"))
