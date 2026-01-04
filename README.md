
# 📑 Multimodal RAG Jina Executor

This is a **Multimodal Retrieval-Augmented Generation (RAG) Executor** built for Jina AI Hub.  
It can **upload PDF research papers**, **extract text and images**, index them with **FAISS**, and answer **queries using OpenAI GPT models**.

---

## Features

- ✅ Upload PDF research papers  
- ✅ Extract text and split into chunks for embedding  
- ✅ Extract images from PDF pages  
- ✅ Index text and images using FAISS  
- ✅ Answer questions using OpenAI LLM with context retrieval  
- ✅ Display relevant images along with answers in a Gradio interface  

---

## Installation
!pip install langchain langchain-community langchain-openai faiss-cpu gradio pypdf
!pip install -U docarray==0.21.0

## Usage
1. Run Executor
!python executor.py

2.Run App
!python app.py
Upload a PDF in the Upload Paper tab

Ask questions in the Ask Questions tab

Relevant images are displayed alongside the answers

##Configuration

OpenAI API Key required:
export OPENAI_API_KEY="your_openai_api_key"

Default FAISS index file: faiss_index.bin
Metadata file: metadata.pkl
Images directory: pdf_images/

##File Structure
multimodal_RAG_jina_executor/
├── executor.py
├── app.py
├── README.md
├── config.yml
├── manifest.yml
├── requirements.txt
├── vectorstore/
├── pdf_images/
├── extracted_images/

##requirements.txt
langchain
langchain-community
langchain-openai
faiss-cpu
gradio
pypdf
docarray==0.21.0
pdf2image
pdfminer.six
openai
jina
