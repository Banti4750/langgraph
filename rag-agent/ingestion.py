
import os
import bs4
from dotenv import load_dotenv

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_unstructured import UnstructuredLoader
from langchain_community.document_loaders import SitemapLoader

load_dotenv()
os.environ["USER_AGENT"] = "MyRAGApplication/1.0"

# --------------------------------------------------
# 1. Load documents from websites
# --------------------------------------------------

urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

print("Loading websites...")

# loader = WebBaseLoader(
#     web_paths=urls,
#     requests_kwargs={"timeout": 30}
# )

from langchain_community.document_loaders import SitemapLoader

loader = SitemapLoader(
    web_path="https://lilianweng.github.io/sitemap.xml"
)

docs = loader.load()
print("Total pages:", len(docs))



docs = loader.load()

print(f"Loaded {len(docs)} documents")


# --------------------------------------------------
# 2. Split documents into chunks
# --------------------------------------------------

print("Splitting documents...")

text_splitter = RecursiveCharacterTextSplitter(
   chunk_size=250, chunk_overlap=0
)

doc_splits = text_splitter.split_documents(docs)

print(f"Created {len(doc_splits)} chunks")


# # --------------------------------------------------
# # 3. Initialize Hugging Face embeddings
# # --------------------------------------------------

print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


# --------------------------------------------------
# 4. Store documents in ChromaDB
# --------------------------------------------------

print("Storing embeddings in ChromaDB...")

# vectorstore = Chroma.from_documents(
#     documents=doc_splits,
#     embedding=embeddings,
#     collection_name="rag-chroma",
#     persist_directory="./.chroma"
# )

retriever = Chroma(
    collection_name="rag-chroma",
    persist_directory="./.chroma",
    embedding_function=embeddings,
).as_retriever()