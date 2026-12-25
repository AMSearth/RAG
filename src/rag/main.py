from pypdf import PdfReader
from langchain_core.documents import Document

def read_pdf(fname):
    docs = []
    reader = PdfReader(fname)
    for i, page in enumerate(reader.pages):
        doc = Document(page_content=page.extract_text() or '', metadata={'source':fname, 'page': i + 1})
        docs.append(doc)

    return docs



def main():
    doc = read_pdf('symptoms.pdf')
    print(len(doc))

if __name__ == "__main__":
    main()
