"""

    导入流程的入口节点:

           判断上传文件是PDF还是Markdown文件
"""
from pathlib import Path

from pydantic import json

from knowledge.processor.import_process.base import BaseNode
from knowledge.processor.import_process.state import ImportGraphState


class EntryNode(BaseNode):

    """入口节点"""

    name:str="entry_node"

    def process(self,state: ImportGraphState) -> ImportGraphState|dict:
        """入口节点处理流程"""
        import_file_path=state.get("import_file_path")
        file_dir=state.get("file_dir")

        if not import_file_path or not file_dir:
              raise ValueError("数据校验失败",self.name)

        import_file_path_obj=Path(import_file_path)

        suffix=import_file_path_obj.suffix.lower()
        if suffix==".pdf":
            state["is_pdf_read_enabled"]=True
            state["pdf_path"]=import_file_path
        elif suffix==".md":
            state["is_md_read_enabled"]=True
            state["md_path"]=import_file_path
        else:
            raise ValueError("文件类型暂不支持",self.name)

        file_title=import_file_path_obj.stem
        state["file_title"]=file_title
        self.log_step("step1",f"文件类型: {suffix}, 文件标题: {file_title}")
        return state
if __name__=="__main__":
    input_state={
        "import_file_path" : "D:\\shangguigu\\class\\掌柜智库\\11_尚硅谷AI全能开发技术之项目【掌柜智库】\\2.资料\\pdf文档\\doc\\万用表RS-12的使用.pdf",
        "file_dir" : "D:\\shangguigu\\class\\掌柜智库\\11_尚硅谷AI全能开发技术之项目【掌柜智库】\\2.资料\\pdf文档\\doc"
    }
    entry_node=EntryNode()
    node_state=entry_node.process(input_state)
    print(json.dumps(node_state,ensure_ascii=False,indent=2))
