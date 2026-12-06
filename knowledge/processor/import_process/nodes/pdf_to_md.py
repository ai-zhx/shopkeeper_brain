"""
导入流程的PDF转换Markdown节点

        将PDF文件转换为Markdown文件
"""
import json
import subprocess
from pathlib import Path
from typing import Tuple

from knowledge.processor.import_process.base import BaseNode, T, setup_logging
from knowledge.processor.import_process.exceptions import ValidationError, FileProcessingError, PdfConversionError
from knowledge.processor.import_process.state import ImportGraphState


class PdfToMdNode(BaseNode):
    """
    PDF转换Markdown节点
    """
    name: str = "pdf_to_md_node"

    def process(self, state: ImportGraphState) -> ImportGraphState | dict:
        """
        PDF转换Markdown节点的处理逻辑

        将PDF文件转换为Markdown文件

        :param state: 当前图状态
        :return: 更新后的图状态
        :rtype: ImportGraphState|dict
        """
        #1. 数据校验
        import_file_path_obj, file_dir_obj = self._validate_state_inputs_path(state)

        #2.执行mineru转换
        code = self._execute_mineru(import_file_path_obj, file_dir_obj)
        if code!=0:
            raise PdfConversionError("PDF转换Markdown失败: ",self.name)
        #3.获取md路径
        md_path_obj = self._get_md_path(import_file_path_obj, file_dir_obj)
        #4.更新状态state['md_path'] = md_path
        state['md_path'] = str(md_path_obj)
        #5.返回状态
        return state

    def _validate_state_inputs_path(self, state) -> Tuple[Path, Path]:
        """
        校验状态输入路径

        :param state: 当前图状态
        :return: 校验通过的路径元组
        :rtype: tuple[Path, Path]
        """
        pdf_path = state.get('pdf_path','')
        file_dir = state.get('file_dir','')
        if not pdf_path:
            raise ValidationError("PDF路径不能为空",self.name)
        import_file_path_obj = Path(pdf_path)
        if not import_file_path_obj.exists():
            raise FileProcessingError("PDF文件不存在",self.name)
        if not file_dir: # 如果没有传输出目录，就默认使用 PDF 文件所在目录
            file_dir = import_file_path_obj.parent # 降级处理
        file_dir_obj = Path(file_dir)
        return import_file_path_obj, file_dir_obj

    def _execute_mineru(self, import_file_path_obj, file_dir_obj):
        """
        执行mineru转换

        :param import_file_path_obj: 输入PDF文件路径对象
        :param file_dir_obj: 输出文件目录路径对象
        :return: 转换结果码
        :rtype: int
        """
        self.log_step("step2",f"开始转换PDF文件: {import_file_path_obj}")
        #pipeline 使用原理推理模型，完成PDF解析，无需使用GPU
        proc = subprocess.Popen(
            args=["mineru", "-p", str(import_file_path_obj),
                  "-o", str(file_dir_obj), "--backend", "pipeline"],
            stdout=subprocess.PIPE,  # 捕获标准输出
            stderr=subprocess.STDOUT,  # 合并错误到标准输出
            text=True,
            encoding="utf-8",
            errors="replace",  # 遇到乱码时替换
            bufsize=1  # 行缓冲，实时输出
        )

        for line in proc.stdout:
            print(line.rstrip())

        return_code = proc.wait()
        return return_code

    def _get_md_path(self, import_file_path_obj, file_dir_obj) -> Path:
        """
        获取转换后的Markdown文件路径对象

        :param import_file_path_obj: 输入PDF文件路径对象
        :param file_dir_obj: 输出文件目录路径对象
        :return: 转换后的Markdown文件路径对象
        :rtype: Path
        """
        md_path_obj = file_dir_obj / import_file_path_obj.stem / "auto" / (import_file_path_obj.stem + ".md")
        return md_path_obj


# ================================================================== #
#                        测试                                        #
# ================================================================== #

if __name__ == '__main__':
    setup_logging()
    pdf_to_md_node = PdfToMdNode()

    pdf_to_md_node_init_state = {
        "pdf_path": r"D:\\shangguigu\\class\\掌柜智库\\11_尚硅谷AI全能开发技术之项目【掌柜智库】\\2.资料\\pdf文档\\doc\\万用表RS-12的使用.pdf",
        "file_dir": r"E:\output"
    }
    processed_result = pdf_to_md_node.process(pdf_to_md_node_init_state)
	#indent=4 缩进4个空格，方便阅读
    #ensure_ascii=False确保不出现乱码
    print(json.dumps(processed_result, indent=4, ensure_ascii=False))