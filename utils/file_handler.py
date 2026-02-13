import os, hashlib, csv
from utils.logger_handler import logger
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader


# 获取文件的md5的十六进制字符串
def get_file_md5_hex(filepath: str):
    """
    计算文件的 MD5 值（十六进制字符串）。
    采用分块读取方式，避免大文件内存溢出。

    :param filepath: 文件绝对路径
    :return: 32位十六进制 MD5 字符串，若失败返回 None
    """
    if not os.path.exists(filepath):
        logger.error(f"[md5计算]文件{filepath}不存在")
        return
    if not os.path.isfile(filepath):
        logger.error(f"[md5计算]路径{filepath}不是文件")
        return

    # md5对象
    md5_obj = hashlib.md5()

    chunk_size = 4096  # 4kb分片：避免文件过大
    try:
        with open(filepath, "rb") as f:
            while chunk := f.read(chunk_size):
                md5_obj.update(chunk)
            md5_hex = md5_obj.hexdigest()  # 生成32位十六进制字符串
            return md5_hex
    except Exception as e:
        logger.error(f"计算文件{filepath}md5失败，{str(e)}")
        return None


# 返回文件夹内的文件列表(允许的文件后缀)
def list_with_allowed_type(path: str, allowed_types: tuple[str]):
    """
    递归列出目录下指定后缀的文件。

    :param path: 目录绝对路径
    :param allowed_types: 允许的文件后缀元组，如 ('.txt', '.pdf')
    :return: 符合条件的文件绝对路径元组
    """
    files = []

    if not os.path.isdir(path):
        logger.error(f"[list_with_allowed_type]{path}不是文件夹")
        return files

    for root, dirs, filenames in os.walk(path):
        # 利用 dirs 过滤掉隐藏文件夹和缓存文件夹，os.walk 将不会进入这些目录
        # 1. d.startswith('.') -> 过滤 .git, .idea, .vscode 等
        # 2. d == '__pycache__' -> 过滤 Python 缓存目录
        dirs[:] = [d for d in dirs if not d.startswith('.') and d != '__pycache__']

        for f in filenames:
            if f.endswith(allowed_types):
                files.append(os.path.join(root, f))
    return tuple(files)  # 避免files被修改


def pdf_loader(filepath: str, passwd=None) -> list[Document]:
    """
    加载 PDF 文件内容。

    :param filepath: PDF 文件路径
    :param passwd: PDF 密码（可选）
    :return: 文档对象列表
    """
    return PyPDFLoader(filepath, passwd).load()  # load:全量加载


def txt_loader(filepath: str) -> list[Document]:
    """
    加载 TXT 文件内容。

    :param filepath: TXT 文件路径
    :return: 文档对象列表
    """
    return TextLoader(filepath, encoding="utf-8").load()


def csv_loader(filepath: str) -> list[Document]:
    """
    加载 CSV 文件内容。
    如果是特定结构的医疗器械分类数据，则进行定制化解析：
    元数据：序号、一级序号/产品类别、二级序号/产品类别、三级序号/产品类别、管理类别
    内容：产品描述、预期用途、品名举例

    :param filepath: CSV 文件路径
    :return: 文档对象列表
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)

            # 关键字段定义
            target_metadata = ['序号', '一级序号/产品类别', '二级序号/产品类别', '三级序号/产品类别', '管理类别']
            target_content = ['产品描述', '预期用途', '品名举例']
            documents = []
            for row in reader:
                # 直接使用品名举例字段，不拆分
                product_names = row.get('品名举例', '').strip()

                if product_names:
                    # 构建 Page Content
                    content = "\n".join(
                        [f"{k}：{row.get(k, '')}" for k in target_content if k != '品名举例' and row.get(k)])
                    content = f"品名举例：{product_names}\n{content}"

                    # 构建 Metadata
                    metadata = {k: row.get(k, '') for k in target_metadata}
                    metadata['source'] = filepath
                    metadata['品名举例'] = product_names

                    documents.append(Document(page_content=content, metadata=metadata))
            return documents

    except Exception as e:
        logger.error(f"自定义解析 CSV 失败，尝试使用通用加载器: {str(e)}")
        return CSVLoader(filepath, encoding="utf-8").load()


if __name__ == '__main__':
    from utils.path_tool import get_abs_path

    csv = csv_loader(get_abs_path("data/raw/sheet1.csv"))
    print(csv[1])