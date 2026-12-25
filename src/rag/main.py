from langchain_core import vectorstores
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


model = HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2',
        encode_kwargs={'normalize_embeddings': True}
        )

vectorstore = Chroma(
        collection_name='medical_data',
        embedding_function=model,
        persist_directory='./chroma',
        collection_metadata={'hsw:space':'cosine'}
        )


def read_pdf(fname):
    docs = []
    reader = PdfReader(fname)
    for i, page in enumerate(reader.pages):
        doc = Document(page_content=page.extract_text() or '', metadata={'source':fname, 'page': i + 1})
        docs.append(doc)

    return docs



def main():

    docs = read_pdf('symptoms.pdf')

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=110,
            chunk_overlap=10
        )

    chunks = splitter.split_documents(docs)

    vectorstore.add_documents(chunks)

    all_doc = vectorstore.get()
    print(len(all_doc['documents']))






if __name__ == "__main__":
    main()
