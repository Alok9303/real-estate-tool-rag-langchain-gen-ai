from uuid import uuid4

from dotenv import load_dotenv
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface.embeddings import HuggingFaceEmbeddings


load_dotenv()

#constants
CHUNK_SIZE = 1000
LLM_MODEL = "llama-3.3-70b-versatile"
EMBEDDING_MODEL = "Alibaba-NLP/gte-base-en-v1.5"
COLLECTION_NAME = 'real_estate'
VECTORSTORE_DIR = Path(__file__).parent / "resources/vectorstore"

#global vriables
llm = None
vector_db = None

def initialize_components():
    global llm, vector_db

    if llm is None:
        llm = ChatGroq(model=LLM_MODEL, temperature=0.9, max_tokens=500)

    if vector_db is None:
        ef = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={'trust_remote_code':True}
        )
        vector_db = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=ef,
            persist_directory=str(VECTORSTORE_DIR)
        )


def process_urls(urls):
    """
    This function scraps the data from the url and stores it in vector db
    :param urls: input urls
    :return:
    """
    yield "Initializing Components"
    initialize_components()

    yield "Resetting vector store...✅"
    vector_db.reset_collection()

    yield "Loading data...✅"
    loader = WebBaseLoader(web_paths=urls)
    data = loader.load()

    #Chunking, creating chunks. Here chunks are docs.
    yield "Splitting text into chunks...✅"
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n" , "\n" , "." , "," , " "],
        chunk_size = CHUNK_SIZE,
        chunk_overlap = 30
    )
    docs = text_splitter.split_documents(data)

    yield "Add chunks to vector database...✅"
    uuids = [str(uuid4()) for _ in range(len(docs))]
    vector_db.add_documents(docs, ids=uuids)

    yield "Done adding docs to vector database...✅"


def generate_answer(query):
    """This will take the Question and generate answer
    :param query:
    :return:answer, sources"""
    if not vector_db:
        raise RuntimeError('Vector db is not initialized')

    # Create retriever
    retriever = vector_db.as_retriever(search_kwargs={"k": 4})

    # Create prompt template
    prompt = ChatPromptTemplate.from_template("""
    Answer the following question based only on the provided context. 
    If you can find information about dates or timeframes, please include them.
    
    Context: {context}
    
    Question: {question}
    
    Answer:
    """)

    # Simple chain using LCEL (LangChain Expression Language)
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )

    # Get response
    answer = chain.invoke(query)

    # Get sources
    docs = retriever.invoke(query)
    sources = []
    for doc in docs:
        if hasattr(doc, 'metadata') and 'source' in doc.metadata:
            sources.append(doc.metadata['source'])

    sources_str = ", ".join(set(sources)) if sources else "No sources found"

    return answer, sources_str


if __name__ == "__main__":
    urls = ["https://www.cnbc.com/2025/12/17/mortgage-rates-moved-higher-after-fed-rate-cut.html",
            "https://www.bankrate.com/mortgages/analysis/mortgage-rates-january-7-2026/"]

    process_urls(urls)

    answer,sources = generate_answer("Tell me what was the 30 years fixed mortgage rate along with the data?")
    print(f"Answer:{answer}")
    print(f"Sources:{sources}")