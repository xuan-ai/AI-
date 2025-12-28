# 导入所需的库
import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import LLMChain
from langchain_classic.chains.question_answering import load_qa_chain
from langchain_classic.llms.base import LLM
from langchain_classic.callbacks.manager import CallbackManagerForLLMRun
from langchain_text_splitters import RecursiveCharacterTextSplitter
import re
import camelot
from typing import Any, List, Optional, Dict


# 向量模型下载
from modelscope import snapshot_download
model_dir = snapshot_download('AI-ModelScope/bge-small-en-v1.5', cache_dir='./')

# 源大模型下载
from modelscope import snapshot_download
model_dir = snapshot_download('IEITYuan/Yuan2-2B-Mars-hf', cache_dir='./')
# model_dir = snapshot_download('IEITYuan/Yuan2-2B-July-hf', cache_dir='./')

# 定义模型路径
model_path = './IEITYuan/Yuan2-2B-Mars-hf'
# path = './IEITYuan/Yuan2-2B-July-hf'

# 定义向量模型路径
embedding_model_path = './AI-ModelScope/bge-small-en-v1___5'

# 定义模型数据类型
torch_dtype = torch.bfloat16 # A10
# torch_dtype = torch.float16 # P100


# 定义源大模型类
class Yuan2_LLM(LLM):
    """
    class for Yuan2_LLM
    """
    tokenizer: AutoTokenizer = None
    model: AutoModelForCausalLM = None

    def __init__(self, mode_path :str):
        super().__init__()

        # 加载预训练的分词器和模型
        print("Creat tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(mode_path, add_eos_token=False, add_bos_token=False, eos_token='<eod>')
        self.tokenizer.add_tokens(['<sep>', '<pad>', '<mask>', '<predict>', '<FIM_SUFFIX>', '<FIM_PREFIX>', '<FIM_MIDDLE>','<commit_before>','<commit_msg>','<commit_after>','<jupyter_start>','<jupyter_text>','<jupyter_code>','<jupyter_output>','<empty_output>'], special_tokens=True)

        print("Creat model...")
        self.model = AutoModelForCausalLM.from_pretrained(mode_path, torch_dtype=torch.bfloat16, trust_remote_code=True).cuda()

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        prompt = prompt.strip()
        prompt += "<sep>"
        inputs = self.tokenizer(prompt, return_tensors="pt")["input_ids"].cuda()
        outputs = self.model.generate(inputs,do_sample=False,max_length=4096)
        output = self.tokenizer.decode(outputs[0])
        response = output.split("<sep>")[-1].split("<eod>")[0]

        return response

    @property
    def _llm_type(self) -> str:
        return "Yuan2_LLM"


# 定义一个函数，用于获取llm和embeddings
@st.cache_resource
def get_models():
    llm = Yuan2_LLM(model_path)

    model_kwargs = {'device': 'cuda'}
    encode_kwargs = {'normalize_embeddings': True} # set True to compute cosine similarity
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_path,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs,
    )
    return llm, embeddings
# 财报数据提取功能
class FinancialReportParser:
    def __init__(self):
        pass
    
    def extract_tables(self, pdf_path: str) -> List[List[List[str]]]:
        """
        从PDF文件中提取所有表格
        """
        tables = camelot.read_pdf(pdf_path, pages='all', flavor='stream')
        extracted_tables = []
        for table in tables:
            df = table.df
            table_data = df.values.tolist()
            extracted_tables.append(table_data)
        return extracted_tables
    
    def is_revenue_table(self, table: List[List[str]]) -> bool:
        """
        判断表格是否为营收相关表格
        """
        # 将表格内容合并为文本
        table_text = ' '.join([' '.join(row) for row in table])
        
        # 检查是否包含营收相关关键词
        revenue_keywords = ['营业收入', '营收', '总收入', '销售商品', '提供劳务']
        for keyword in revenue_keywords:
            if keyword in table_text:
                return True
        return False
    
    def extract_revenue_column(self, table: List[List[str]]) -> int:
        """
        提取营收所在的列索引
        """
        for i, row in enumerate(table):
            for j, cell in enumerate(row):
                if '营业收入' in cell or '营收' in cell:
                    return j
        # 默认最后一列可能是营收数据
        return -1
    
    def extract_revenue_data(self, table: List[List[str]], revenue_col: int) -> List[Dict[str, Any]]:
        """
        从营收列中提取数字数据
        """
        revenue_data = []
        
        for i, row in enumerate(table):
            if i == 0:  # 跳过表头
                continue
                
            if revenue_col < 0:  # 默认最后一列
                if len(row) > 0:
                    cell = row[-1]
                else:
                    continue
            else:
                if len(row) > revenue_col:
                    cell = row[revenue_col]
                else:
                    continue
                    
            # 提取数字
            numbers = re.findall(r'[0-9]+(?:\.[0-9]+)?', cell)
            if numbers:
                revenue_data.append({
                    'period': row[0] if len(row) > 0 else f'未知期间{i}',
                    'revenue': float(numbers[0]) if '.' in numbers[0] else int(numbers[0]),
                    'unit': '万元' if '万元' in cell else '元'
                })
        return revenue_data
    
    def map_revenue_data(self, headers: List[str], data_rows: List[List[str]]) -> Dict[str, Any]:
        """
        映射表头与数据
        """
        revenue_data = {}
        
        for row in data_rows:
            if len(row) < 2:
                continue
            
            period = row[0]
            revenue = row[-1]  # 默认最后一个单元格是营收数据
            
            # 提取数字
            numbers = re.findall(r'[0-9]+(?:\.[0-9]+)?', revenue)
            if numbers:
                revenue_value = float(numbers[0]) if '.' in numbers[0] else int(numbers[0])
                revenue_data[period] = revenue_value
        
        return revenue_data
    
    def process_report(self, pdf_path: str) -> Dict[str, Any]:
        """
        处理整个财报
        """
        # 提取所有表格
        tables = self.extract_tables(pdf_path)
        
        # 识别营收表格
        revenue_tables = [table for table in tables if self.is_revenue_table(table)]
        
        if not revenue_tables:
            return {'error': '未找到营收相关表格'}
        
        # 提取营收数据
        all_revenue_data = {}
        for table in revenue_tables:
            # 查找营收列
            revenue_col = self.extract_revenue_column(table)
            
            # 提取数据
            data = self.extract_revenue_data(table, revenue_col)
            for item in data:
                all_revenue_data[item['period']] = item['revenue']
        
        return {
            'revenue_data': all_revenue_data,
            'periods': list(all_revenue_data.keys()),
            'total_revenue': sum(all_revenue_data.values()) if all_revenue_data else 0
        }

summarizer_template = """ 
假设你是一个AI金融财报助手，请用一段话概括下面财报的主要内容，200字左右。
重点关注营业收入、净利润、现金流等核心指标。
 {text} 
"""

# 定义Summarizer类
class Summarizer:
    """ class for Summarizer. """
    def __init__(self, llm):
        self.llm = llm
        self.prompt = PromptTemplate(
            input_variables=["text"],
            template=summarizer_template
        )
        self.chain = LLMChain(llm=self.llm, prompt=self.prompt)

    def summarize(self, docs):
        # 从文档中提取摘要
        content = docs[0].page_content
        summary = self.chain.run(content)
        return summary

chatbot_template = ''' 
假设你是一个AI金融财报助手，请基于背景，简要回答问题。
专业回答关于财报数据、财务指标和经营分析等相关问题。
 背景： {context} 
 问题： {question} 
'''.strip()

# 定义ChatBot类
class ChatBot:
    """ class for ChatBot. """
    def __init__(self, llm, embeddings):
        self.prompt = PromptTemplate(
            input_variables=["text"],
            template=chatbot_template
        )
        self.chain = load_qa_chain(llm=llm, chain_type="stuff", prompt=self.prompt)
        self.embeddings = embeddings
        # 加载 text_splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=450,
            chunk_overlap=10,
            length_function=len
        )

    def run(self, docs, query):
        # 读取所有内容
        text = ''.join([doc.page_content for doc in docs])
        # 切分成chunks
        all_chunks = self.text_splitter.split_text(text=text)
        # 转成向量并存储
        VectorStore = FAISS.from_texts(all_chunks, embedding=self.embeddings)
        # 检索相似的chunks
        chunks = VectorStore.similarity_search(query=query, k=1)
        # 生成回复
        response = self.chain.run(input_documents=chunks, question=query)
        return chunks, response

def main():
    # 创建一个标题
    st.title('💬 Yuan2.0 AI金融财报助手')
    # 获取llm和embeddings
    llm, embeddings = get_models()
    # 初始化summarizer
    summarizer = Summarizer(llm)
    # 初始化ChatBot
    chatbot = ChatBot(llm, embeddings)
    # 初始化财报解析器
    parser = FinancialReportParser()
    # 上传pdf
    uploaded_file = st.file_uploader("上传你的财报PDF", type='pdf')
    if uploaded_file:
        # 加载上传PDF的内容
        file_content = uploaded_file.read()
        # 写入临时文件
        temp_file_path = "temp.pdf"
        with open(temp_file_path, "wb") as temp_file:
            temp_file.write(file_content)
        # 加载临时文件中的内容
        loader = PyPDFLoader(temp_file_path)
        docs = loader.load()
        
        st.chat_message("assistant").write(f"正在生成财报概括，请稍候...")
        # 生成概括
        summary = summarizer.summarize(docs)
        # 在聊天界面上显示模型的输出
        st.chat_message("assistant").write(summary)
        
        # 解析财报数据
        st.chat_message("assistant").write(f"正在分析财报表格数据，请稍候...")
        financial_data = parser.process_report(temp_file_path)
        if 'error' not in financial_data:
            st.chat_message("assistant").write(f"营收数据分析结果：")
            st.write(f"总营收：{financial_data['total_revenue']}")
            st.write(f"各期营收：{financial_data['revenue_data']}")
        else:
            st.chat_message("assistant").write(financial_data['error'])
        
        # 接收用户问题
        if query := st.text_input("关于这份财报，你想了解什么？"):
            # 检索 + 生成回复
            chunks, response = chatbot.run(docs, query)
            # 在聊天界面上显示模型的输出
            st.chat_message("assistant").write(f"正在检索相关信息，请稍候...")
            st.chat_message("assistant").write(chunks)
            st.chat_message("assistant").write(f"正在生成回复，请稍候...")
            st.chat_message("assistant").write(response)

if __name__ == '__main__':
    main()