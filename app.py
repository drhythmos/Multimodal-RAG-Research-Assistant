import os
import shutil
import gradio as gr
from pdf2image import convert_from_path
from langchain_community.vectorstores.faiss import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA

# -------------------------
# Setup
# -------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("❌ Please set your OPENAI_API_KEY before running app.py")

embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
VECTORSTORE_PATH = "vectorstore"
IMAGES_DIR = "pdf_images"
os.makedirs(IMAGES_DIR, exist_ok=True)

# -------------------------
# Functions
# -------------------------
def upload_and_index(pdf_file):
    """Upload a PDF, split text into chunks, extract images, and index with FAISS"""
    if pdf_file is None:
        return "⚠️ Please upload a PDF file first."

    # save temporarily
    temp_path = "temp.pdf"
    shutil.copy(pdf_file.name, temp_path)

    # load PDF (text)
    loader = PyPDFLoader(temp_path)
    docs = loader.load()

    # split text
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    # build FAISS vectorstore
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(VECTORSTORE_PATH)

    # extract images
    pages = convert_from_path(temp_path)
    for i, page in enumerate(pages):
        img_path = os.path.join(IMAGES_DIR, f"page_{i+1}.png")
        page.save(img_path, "PNG")

    return "✅ File uploaded, indexed, and images extracted!"


def answer_question(query):
    """Answer a question using the FAISS index + OpenAI LLM and show images"""
    if not query.strip():
        return "⚠️ Please enter a valid question.", []

    try:
        vectorstore = FAISS.load_local(
            VECTORSTORE_PATH, embeddings, allow_dangerous_deserialization=True
        )
    except Exception:
        return "⚠️ No documents uploaded yet. Please upload a PDF first.", []

    retriever = vectorstore.as_retriever()
    llm = ChatOpenAI(
        openai_api_key=OPENAI_API_KEY,
        model_name="gpt-4o-mini",
        temperature=0.75
    )

    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, chain_type="stuff")
    answer = qa_chain.run(query)

    # return answer + extracted images
    images = [os.path.join(IMAGES_DIR, f) for f in os.listdir(IMAGES_DIR) if f.endswith(".png")]
    return answer, images

# -------------------------
# Gradio UI
# -------------------------
with gr.Blocks() as demo:
    gr.Markdown("## 📑 Multimodal Research Paper Assistant")

    with gr.Tab("📂 Upload Paper"):
        file_input = gr.File(label="Upload Research Paper (PDF)", type="filepath")
        upload_button = gr.Button("Upload & Index")
        upload_output = gr.Textbox(label="Upload Status", interactive=False)

        upload_button.click(upload_and_index, inputs=file_input, outputs=upload_output)

    with gr.Tab("❓ Ask Questions"):
        question_input = gr.Textbox(label="Your Question")
        ask_button = gr.Button("Ask")
        answer_output = gr.Textbox(label="Answer", interactive=False)
        image_gallery = gr.Gallery(label="Relevant Images", columns=2, height="auto")

        ask_button.click(answer_question, inputs=question_input, outputs=[answer_output, image_gallery])

# -------------------------
# Launch
# -------------------------
if __name__ == "__main__":
    demo.launch(share=True)
