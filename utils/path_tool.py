"""
为工程提供一个统一的绝对路径
"""
import os


def get_project_root() -> str:
    """
    获取工程所在的根目录
    :return:字符串根目录
    """
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_abs_path(relative_path: str) -> str:
    """
    传递相对路径返回绝对路径
    :param relative_path:相对路径
    :return:绝对路径
    """
    project_root = get_project_root()
    return os.path.join(project_root, relative_path)

if __name__ == '__main__':
    print(get_abs_path("utils/file_handler/csv.loader"))