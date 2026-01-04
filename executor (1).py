import os
import faiss
import pickle
import numpy as np
from typing import List
from docarray import Document, DocumentArray
from jina import Executor, requests
from openai import OpenAI
from pdfminer.high_level import extract_text
from pdf2image import convert_from_path
import traceback


class MultimodalRAGExecutor(Executor):
    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
        index_file: str = "faiss_index.bin",
        metadata_file: str = "metadata.pkl",
        dim: int = 1536,
        temperature: float = 0.75,
        **kwargs,
    ):
        super().__init__(**kwargs)

        # API Key
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("❌ OPENAI_API_KEY not found. Please set it first.")

        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name
        self.embedding_model = embedding_model
        self.index_file = index_file
        self.metadata_file = metadata_file
        self.dim = dim
        self.temperature = temperature

        # Load FAISS + metadata if exists
        if os.path.exists(self.index_file) and os.path.exists(self.metadata_file):
            self.index = faiss.read_index(self.index_file)
            with open(self.metadata_file, "rb") as f:
                self.metadata = pickle.load(f)
        else:
            self.index = faiss.IndexFlatL2(self.dim)
            self.metadata = []

    def _get_embedding(self, text: str) -> np.ndarray:
        """Generate embeddings for text queries"""
        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=text
        )
        return np.array(response.data[0].embedding, dtype=np.float32)

    @requests(on="/upload")
    def upload(self, docs: DocumentArray, **kwargs):
        """Upload PDF, extract text + images, index them"""
        try:
            for doc in docs:
                file_path = doc.uri
                if file_path.startswith("file://"):
                    file_path = file_path.replace("file://", "")

                if not file_path.endswith(".pdf"):
                    continue

                # Extract text
                text_content = extract_text(file_path)
                for chunk in text_content.split("\n\n"):
                    if chunk.strip():
                        emb = self._get_embedding(chunk)
                        self.index.add(np.array([emb]))
                        self.metadata.append({"type": "text", "content": chunk})

                # Extract images
                images = convert_from_path(file_path)
                for i, img in enumerate(images):
                    img_path = os.path.abspath(f"page_{len(self.metadata)}.png")
                    img.save(img_path, "PNG")
                    emb = self._get_embedding(f"Image from page {i+1}")
                    self.index.add(np.array([emb]))
                    self.metadata.append({"type": "image", "content": f"file://{img_path}"})

            # Save index + metadata
            faiss.write_index(self.index, self.index_file)
            with open(self.metadata_file, "wb") as f:
                pickle.dump(self.metadata, f)

            return DocumentArray([Document(text="✅ Upload and indexing complete.")])
        except Exception:
            return DocumentArray([Document(text=f"⚠️ Upload failed:\n{traceback.format_exc()}")])

    @requests(on="/query")
    def query(self, docs: DocumentArray, **kwargs):
        """Retrieve text + images relevant to query and generate an answer"""
        results = DocumentArray()

        if self.index.ntotal == 0:
            return DocumentArray([Document(text="⚠️ No documents uploaded yet. Please upload a PDF first.")])

        for doc in docs:
            try:
                query_emb = self._get_embedding(doc.text)
                D, I = self.index.search(np.array([query_emb]), k=5)

                context_parts = []
                matched_images = []
                for idx in I[0]:
                    if idx < len(self.metadata):
                        meta = self.metadata[idx]
                        if meta["type"] == "text":
                            context_parts.append(meta["content"])
                        elif meta["type"] == "image":
                            matched_images.append(Document(uri=meta["content"]))

                context_text = "\n".join(context_parts[:3])
                prompt = (
                    f"Answer the following query using the provided research paper content.\n\n"
                    f"Context:\n{context_text}\n\nQuery:\n{doc.text}\n\nAnswer:"
                )

                response = self.client.chat.completions.create(
                    model=self.model_name,
                    temperature=self.temperature,
                    messages=[{"role": "user", "content": prompt}]
                )
                answer = response.choices[0].message.content

                answer_doc = Document(text=answer)
                if matched_images:
                    answer_doc.chunks = DocumentArray(matched_images)

                results.append(answer_doc)
            except Exception:
                results.append(Document(text=f"⚠️ Query failed:\n{traceback.format_exc()}"))
        return results
