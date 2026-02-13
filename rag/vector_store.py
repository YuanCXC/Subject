import os

from langchain_chroma import Chroma
from langchain_core.documents import Document

from utils.config_handler import chroma_conf
from model.factory import embed_model
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.logger_handler import logger
from utils.path_tool import get_abs_path
from utils.file_handler import pdf_loader, txt_loader, csv_loader, list_with_allowed_type, get_file_md5_hex
from rag.bm25_retriever import BM25Retriever
from model.rerank import rerank_model
from utils.config_handler import rag_conf


class VectorStoreService:
    """
    向量数据库服务类。
    负责管理 Chroma 向量数据库，包括文档加载、切分、向量化存储和检索配置。
    支持 向量检索 + BM25 混合检索 + 重排序。
    """

    def __init__(self):
        """
        初始化向量数据库服务。
        连接 Chroma 数据库，配置文本切分器。
        """
        self.vectors_store = Chroma(
            collection_name=chroma_conf["collection_name"],  # 表名
            embedding_function=embed_model,  # 模型
            persist_directory=get_abs_path(chroma_conf["persist_directory"])  # 存储路径
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=chroma_conf["separators"],
            length_function=len
        )
        # BM25 索引将在 load_document 时或首次检索时构建（如果是持久化的，需要考虑如何加载）
        # 由于 BM25 是内存索引，每次启动服务可能需要重新构建（或者序列化保存）
        # 这里为了简化，假设每次服务启动，如果需要BM25，需要重新加载文档构建索引
        # 实际生产中建议使用 Elasticsearch 等支持混合检索的引擎，或者将 BM25 索引序列化
        self.bm25_retriever = None

    def _init_bm25(self):
        """
        初始化 BM25 检索器。
        注意：这需要遍历数据库中的所有文档，如果数据量大，启动会很慢。
        """
        if self.bm25_retriever:
            return

        logger.info("正在构建 BM25 索引...")
        # 从 Chroma 获取所有文档（这可能很慢，且不适合大数据量）
        # Chroma 的 get 方法可以获取文档
        try:
            # 获取所有文档内容
            result = self.vectors_store.get()
            documents = []
            if result and result['documents']:
                for i, text in enumerate(result['documents']):
                    metadata = result['metadatas'][i] if result['metadatas'] else {}
                    documents.append(Document(page_content=text, metadata=metadata))

            if documents:
                self.bm25_retriever = BM25Retriever(documents)
                logger.info(f"BM25 索引构建完成，共 {len(documents)} 条文档")
            else:
                logger.warning("向量库为空，跳过 BM25 索引构建")
        except Exception as e:
            logger.error(f"构建 BM25 索引失败: {e}")

    def search(self, query: str, k: int = None):
        """
        执行混合检索 + 重排序
        """
        if k is None:
            k = chroma_conf.get("k", 4)

        # 1. 向量检索
        vector_docs = self.vectors_store.similarity_search(query, k=k)

        # 2. BM25 检索 (如果启用)
        bm25_docs = []
        if chroma_conf.get("enable_hybrid_search", False):
            if not self.bm25_retriever:
                self._init_bm25()

            if self.bm25_retriever:
                bm25_k = chroma_conf.get("bm25_k", k)
                bm25_docs = self.bm25_retriever.retrieve(query, k=bm25_k)

        # 3. 合并去重
        # 使用 page_content 作为去重键（或者 metadata 中的 source + 索引）
        # 这里简单用 content
        unique_docs = {}
        for doc in vector_docs:
            unique_docs[doc.page_content] = doc
        for doc in bm25_docs:
            unique_docs[doc.page_content] = doc

        merged_docs = list(unique_docs.values())

        # 4. 重排序 (如果启用且有模型)
        if rerank_model:
            top_n = rag_conf.get("rerank_model", {}).get("top_n", k)
            logger.info(f"正在重排序 {len(merged_docs)} 条文档...")
            reranked_docs = rerank_model.rerank(query, merged_docs, top_n=top_n)
            return reranked_docs
        else:
            # 如果没有重排序，简单截断（或者根据权重混合分数，这里简化处理）
            return merged_docs[:k]

    def get_retriever(self):
        """
        获取检索器对象。
        由于我们实现了复杂的混合检索逻辑，这里返回一个自定义的 retriever 可能会更复杂。
        为了兼容 LangChain 接口，我们可以包装一下 self.search
        或者直接在 Service 层调用 search 方法。
        这里为了保持兼容性，还是返回向量检索器，但建议上层直接调用 search 方法。
        """
        return self.vectors_store.as_retriever(search_kwargs={"k": chroma_conf["k"]})

    def load_document(self):
        """
        加载并处理文档数据。
        从指定数据目录读取文件，计算 MD5 去重，切分文本，
        并将向量化后的数据存入 Chroma 数据库。
        """

        def check_md5_hex(md5_for_check: str):
            """
            检查当前文件的md5是否存在
            :param md5_for_check:md5值
            :return:
            """
            md5_store_path = get_abs_path(chroma_conf["md5_hex_store"])
            if not os.path.exists(md5_store_path):
                open(md5_store_path, "w", encoding="utf-8").close()
                return False
            with open(md5_store_path, "r", encoding="utf-8") as f:
                for line in f.readlines():
                    line = line.strip()  # 去除空格回车符
                    if line == md5_for_check:
                        return True
                return False

        def save_md5_hex(md5_for_check: str):
            """
            保存md5值
            :param md5_for_check:
            :return:
            """
            with open(get_abs_path(chroma_conf["md5_hex_store"]), "a", encoding="utf-8") as f:
                f.write(md5_for_check + "\n")

        def get_file_documents(read_path: str):
            """
            读取文件内容
            :param read_path:
            :return:
            """
            if read_path.endswith("txt"):
                return txt_loader(read_path)
            if read_path.endswith("pdf"):
                return pdf_loader(read_path)
            if read_path.endswith("csv"):
                return csv_loader(read_path)
            return []

        allowed_files_path: list[str] = list_with_allowed_type(
            get_abs_path(chroma_conf["data_path"]),
            tuple(chroma_conf["allow_knowledge_file_type"]),
        )

        for path in allowed_files_path:
            md5_hex = get_file_md5_hex(path)
            if not md5_hex:
                continue

            if check_md5_hex(md5_hex):
                logger.info(f"[加载知识库]{path}内容已经存在知识库内，跳过")
                continue

            try:
                documents: list[Document] = get_file_documents(path)

                if not documents:
                    logger.warning(f"[加载知识库]{path}内没有有效文本内容，跳过")
                    continue

                # 对于CSV文件，每行已经是一个独立的Document，不需要切分
                # 对于其他文件（PDF、TXT），需要进行切分
                if path.endswith('.csv'):
                    split_document = documents
                else:
                    split_document: list[Document] = self.splitter.split_documents(documents)

                if not split_document:
                    logger.warning(f"[加载知识库]{path}分片后没有有效文本内容，跳过")
                    continue

                # 将内容存入向量库（分批添加，避免批处理大小超限）
                batch_size = 500
                for i in range(0, len(split_document), batch_size):
                    batch = split_document[i:i + batch_size]
                    self.vectors_store.add_documents(batch)
                    logger.info(f"[加载知识库]{path}已添加 {i + batch_size}/{len(split_document)} 条记录")

                save_md5_hex(md5_hex)
                logger.info(f"[加载知识库]{path}内容加载成功，总计 {len(split_document)} 条记录")
            except Exception as e:
                # exc_info为True会记录详细的报错堆栈， False仅记录报错信息本身
                logger.error(f"[加载知识库]{path}内容加载失败: {str(e)}", exc_info=True)


if __name__ == '__main__':
    vs = VectorStoreService()
    vs.load_document()

    retriever = vs.get_retriever()

    res = retriever.invoke("用于组织切割")

    for r in res:
        print(r.page_content)
        print("-" * 20)
