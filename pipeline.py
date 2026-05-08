import time
import os
import uuid
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

# Load environment variables
load_dotenv()

class SupportKnowledgeManager:
    def __init__(self, data_dir="."):
        self.data_dir = data_dir
        self.embeddings = OpenAIEmbeddings()
        self.vector_db = None
        self.source_files = [
            'product_list.txt',
            'return_policy.txt',
            'payment_guidelines.txt',
            'taxes.txt',
            'customer_guidelines.txt'
        ]
        self._initialize_knowledge()

    def _initialize_knowledge(self):
        documents = []
        for filename in self.source_files:
            file_path = os.path.join(self.data_dir, filename)
            if os.path.exists(file_path):
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                    # Split by sections (Double Newlines) to keep chunks meaningful
                    chunks = [c.strip() for c in content.split("\n\n") if c.strip()]
                    for chunk in chunks:
                        # Append the source filename to the chunk for traceability
                        doc = Document(
                            page_content=f"{chunk}\n[Source: {filename}]",
                            metadata={"source": filename}
                        )
                        documents.append(doc)
        
        if documents:
            self.vector_db = FAISS.from_documents(documents, self.embeddings)
            print(f"Indexed {len(documents)} document chunks from {len(self.source_files)} files.")

    def retrieve_context(self, query):
        if not self.vector_db:
            return "No support documentation found."
        
        # Retrieve top 3 relevant chunks
        docs = self.vector_db.similarity_search(query, k=3)
        return "\n\n---\n\n".join([d.page_content for d in docs])

class SupportPipeline:
    def __init__(self, model_name="gpt-5-mini"):
        self.llm = ChatOpenAI(model=model_name, temperature=0)
        self.km = SupportKnowledgeManager()

    def run(self, query, user_id="system"):
        start_time = time.time()
        request_id = str(uuid.uuid4())
        
        # 1. Retrieval Stage
        retrieval_start = time.time()
        context = self.km.retrieve_context(query)
        retrieval_latency = time.time() - retrieval_start
        
        # 2. Generation Stage
        generation_start = time.time()
        prompt = ChatPromptTemplate.from_template("""
        You are a Subscribe with Amazon Support Specialist. Answer the user's question accurately using ONLY the provided documentation context.
        
        CONTEXT:
        {context}
        
        QUESTION: {question}
        
        INSTRUCTIONS:
        - Provide a clear, professional answer.
        - ALWAYS mention the source file name (e.g., "[Source: filename.txt]") at the end of your answer as provided in the context.
        - If the answer is not in the context, say "I'm sorry, I don't have information on that in the support guidelines."
        """)
        
        chain = prompt | self.llm | StrOutputParser()
        
        try:
            response = chain.invoke({"context": context, "question": query})
            status = "success"
        except Exception as e:
            response = f"Error: {str(e)}"
            status = "failure"
            
        generation_latency = time.time() - generation_start
        total_latency = time.time() - start_time
        
        # Metadata Record
        record = {
            "request_id": request_id,
            "timestamp": datetime.now().isoformat(),
            "user_id": user_id,
            "query": query,
            "context": context,
            "response": response,
            "model": "gpt-5-mini",
            "retrieval_latency": round(retrieval_latency, 3),
            "generation_latency": round(generation_latency, 3),
            "total_latency": round(total_latency, 3),
            "status": status,
            "feedback": None
        }
        
        return record

# Alias for compatibility with run_eval.py and app.py
InventoryPipeline = SupportPipeline

if __name__ == "__main__":
    pipeline = SupportPipeline()
    print("\n--- Test Query: Referral Fee ---")
    res = pipeline.run("What is the referral fee percentage?")
    print(res['response'])
