import requests
from typing import List
from langchain_core.documents import Document
from utils.config_handler import rag_conf
from utils.logger_handler import logger

class RerankModel:
    """
    重排序模型基类
    """
    def rerank(self, query: str, documents: List[Document], top_n: int = None) -> List[Document]:
        raise NotImplementedError

class SiliconFlowRerank(RerankModel):
    """
    SiliconFlow 重排序服务
    """
    def __init__(self):
        self.api_key = rag_conf.get("rerank_model", {}).get("api_key") or \
                       rag_conf.get("chat_model", {}).get("api_key") or \
                       os.getenv("SILICONFLOW_API_KEY") # 尝试从不同位置获取
        self.model_name = rag_conf.get("rerank_model", {}).get("model_name", "BAAI/bge-reranker-v2-m3")
        self.base_url = rag_conf.get("rerank_model", {}).get("base_url", "https://api.siliconflow.cn/v1/rerank") # 假设的endpoint，需确认

    def rerank(self, query: str, documents: List[Document], top_n: int = None) -> List[Document]:
        if not documents:
            return []
            
        import os
        # 再次确认API Key，因为初始化时可能环境变量还没加载
        if not self.api_key:
             self.api_key = os.getenv("SILICONFLOW_API_KEY")
             
        if not self.api_key:
            logger.error("未找到 SiliconFlow API Key，无法使用重排序")
            return documents[:top_n]

        # 准备文档文本列表
        doc_texts = [doc.page_content for doc in documents]
        
        payload = {
            "model": self.model_name,
            "query": query,
            "documents": doc_texts,
            "top_n": top_n,
            "return_documents": False # 我们自己有Document对象，只需要索引和分数
        }
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        try:
            response = requests.post(self.base_url, json=payload, headers=headers)
            response.raise_for_status()
            results = response.json().get("results", [])
            
            # results 通常是 list of {index, relevance_score}
            reranked_docs = []
            for res in results:
                idx = res["index"]
                score = res["relevance_score"]
                # 过滤低分结果
                if score >= rag_conf.get("rerank_model", {}).get("score_threshold", 0):
                    doc = documents[idx]
                    doc.metadata["rerank_score"] = score
                    reranked_docs.append(doc)
            
            return reranked_docs
            
        except Exception as e:
            logger.error(f"重排序API调用失败: {e}")
            # 降级：返回原始列表的前N个
            return documents[:top_n]

import os
# 工厂模式
def get_rerank_model():
    provider = rag_conf.get("rerank_model", {}).get("provider", "siliconflow")
    if provider == "siliconflow":
        return SiliconFlowRerank()
    else:
        logger.warning(f"不支持的重排序提供商: {provider}，默认不使用重排序")
        return None

rerank_model = get_rerank_model()
