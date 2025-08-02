import os
import base64
import requests
from typing import Any, Mapping, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.language_models.llms import LLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.retrievers import TavilySearchAPIRetriever

app = FastAPI()

class RagRequest(BaseModel):
    image_b64: str
    question: str

class CustomLlavaLLM(LLM):
    endpoint_url: str
    hf_token: str
    image_b64: str

    @property
    def _llm_type(self) -> str:
        return "custom_llava"

    def _call(
        self, 
        prompt: str, 
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any
    ) -> str:
        headers = {"Authorization": f"Bearer {self.hf_token}"}
        payload = {
            "inputs": {
                "prompt": prompt,
                "image_b64": self.image_b64
            }
        }
        
        try:
            response = requests.post(
                self.endpoint_url, 
                headers=headers, 
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            return response.json().get("generated_text", "")
        except Exception as e:
            return f"LLaVA Error: {str(e)}"

@app.post("/rag-query")
async def rag_query(request: RagRequest):
    TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")
    LLAVA_ENDPOINT_URL = os.environ.get("LLAVA_ENDPOINT_URL")
    HF_TOKEN = os.environ.get("HF_TOKEN")
    
    if not all([TAVILY_API_KEY, LLAVA_ENDPOINT_URL, HF_TOKEN]):
        missing = [k for k, v in 
                  {"TAVILY_API_KEY": TAVILY_API_KEY, 
                   "LLAVA_ENDPOINT_URL": LLAVA_ENDPOINT_URL,
                   "HF_TOKEN": HF_TOKEN}.items() 
                  if not v]
        raise HTTPException(
            status_code=500,
            detail=f"Missing environment variables: {', '.join(missing)}"
        )
    
    os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY

    try:
        llava = CustomLlavaLLM(
            endpoint_url=LLAVA_ENDPOINT_URL,
            hf_token=HF_TOKEN,
            image_b64=request.image_b64
        )
        
        condition = llava.invoke(
            "Identify the primary skin condition in this image. "
            "Respond with ONLY the medical condition name."
        ).strip()
        
        search_query = f"{request.question} for {condition} skin condition"
        
        rag_chain = (
            {"context": TavilySearchAPIRetriever(k=2), "question": RunnablePassthrough()}
            | ChatPromptTemplate.from_template(
                "CONTEXT:\n{context}\n\n"
                "QUESTION: {question}\n\n"
                "Provide a medical analysis based SOLELY on the image and context. "
                "If uncertain, state limitations."
            )
            | llava
            | StrOutputParser()
        )
        
        return {"answer": rag_chain.invoke(search_query)}

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Processing error: {str(e)}"
        )

@app.get("/")
async def root():
    return {"status": "LLaVA RAG API is running"}