import jieba
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from utils.logger_handler import logger
from utils.config_handler import chroma_conf

class BM25Retriever:
    """
    BM25 检索器。
    基于 rank_bm25 实现，支持中文分词。
    """
    def __init__(self, documents: list[Document]):
        """
        初始化 BM25 检索器。
        
        :param documents: 文档列表
        """
        self.documents = documents
        self.corpus = [self._tokenize(doc.page_content) for doc in documents]
        self.bm25 = BM25Okapi(self.corpus)
        self.k = chroma_conf.get("bm25_k", 5)

    def _tokenize(self, text: str) -> list[str]:
        """
        中文分词。
        """
        return list(jieba.cut_for_search(text))

    def retrieve(self, query: str, k: int = None) -> list[Document]:
        """
        检索文档。
        
        :param query: 查询语句
        :param k: 返回文档数量
        :return: 文档列表
        """
        if k is None:
            k = self.k
            
        tokenized_query = self._tokenize(query)
        # 获取 top-k 文档
        top_n_docs = self.bm25.get_top_n(tokenized_query, self.documents, n=k)
        return top_n_docs
