from utils.config_handler import prompts_conf
from utils.path_tool import get_abs_path
from utils.logger_handler import logger

def load_rag_prompts():
    """
    加载 RAG 总结服务的提示词模板。
    
    :return: 提示词内容字符串
    :raises KeyError: 如果配置项不存在
    :raises Exception: 如果文件读取失败
    """
    try:
        rag_prompt_path = get_abs_path(prompts_conf['rag_summarize_prompt_path'])
    except KeyError as e:
        logger.error(f"[load_rag_prompts]在yaml配置项中没有rag_summarize_prompt_path配置项")
        raise e

    try:
        return open(rag_prompt_path, 'r', encoding='utf-8').read()
    except Exception as e:
        logger.error(f"[load_rag_prompts]解析RAG提示词出错，{str(e)}")
        raise e

def load_system_prompts():
    """
    加载主系统提示词模板。
    
    :return: 提示词内容字符串
    :raises KeyError: 如果配置项不存在
    :raises Exception: 如果文件读取失败
    """
    try:
        system_prompt_path = get_abs_path(prompts_conf['main_prompt_path'])
    except KeyError as e:
        logger.error(f"[load_system_prompts]在yaml配置项中没有main_prompt_path配置项")
        raise e

    try:
        return open(system_prompt_path, 'r', encoding='utf-8').read()
    except Exception as e:
        logger.error(f"[load_system_prompts]解析系统提示词出错，{str(e)}")
        raise e


def load_rag_classification_prompts():
    """
    加载 RAG 分类判断服务的提示词模板。

    :return: 提示词内容字符串
    :raises KeyError: 如果配置项不存在
    :raises Exception: 如果文件读取失败
    """
    try:
        path = get_abs_path(prompts_conf['rag_classification_prompt_path'])
    except KeyError as e:
        logger.error(f"[load_rag_classification_prompts]在yaml配置项中没有rag_classification_prompt_path配置项")
        raise e

    try:
        return open(path, 'r', encoding='utf-8').read()
    except Exception as e:
        logger.error(f"[load_rag_classification_prompts]解析RAG分类提示词出错，{str(e)}")
        raise e



def load_report_prompts():
    """
    加载报告生成服务的提示词模板。
    
    :return: 提示词内容字符串
    :raises KeyError: 如果配置项不存在
    :raises Exception: 如果文件读取失败
    """
    try:
        report_prompt_path = get_abs_path(prompts_conf['report_prompt_path'])
    except KeyError as e:
        logger.error(f"[load_report_prompts]在yaml配置项中没有report_prompt_path配置项")
        raise e

    try:
        return open(report_prompt_path, 'r', encoding='utf-8').read()
    except Exception as e:
        logger.error(f"[load_report_prompts]解析报告生成提示词出错，{str(e)}")
        raise e

def load_classification_prompts():
    """
    加载分级判断智能体的提示词模板。
    
    :return: 提示词内容字符串
    :raises KeyError: 如果配置项不存在
    :raises Exception: 如果文件读取失败
    """
    try:
        path = get_abs_path(prompts_conf['classification_prompt_path'])
    except KeyError as e:
        logger.error(f"[load_classification_prompts]在yaml配置项中没有classification_prompt_path配置项")
        raise e
    try:
        return open(path, 'r', encoding='utf-8').read()
    except Exception as e:
        logger.error(f"[load_classification_prompts]解析提示词出错，{str(e)}")
        raise e

def load_compliance_prompts():
    """
    加载合规性检查智能体的提示词模板。
    
    :return: 提示词内容字符串
    :raises KeyError: 如果配置项不存在
    :raises Exception: 如果文件读取失败
    """
    try:
        path = get_abs_path(prompts_conf['compliance_prompt_path'])
    except KeyError as e:
        logger.error(f"[load_compliance_prompts]在yaml配置项中没有compliance_prompt_path配置项")
        raise e
    try:
        return open(path, 'r', encoding='utf-8').read()
    except Exception as e:
        logger.error(f"[load_compliance_prompts]解析提示词出错，{str(e)}")
        raise e


if __name__ == '__main__':
    print(load_system_prompts())