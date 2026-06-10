from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


def build_vector_store(docs):

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


    vectordb = Chroma.from_documents(
            docs,
            embedding=embeddings,
            persist_directory="vector_db"
        )

    print("Vector DB created and saved.")

    return vectordb