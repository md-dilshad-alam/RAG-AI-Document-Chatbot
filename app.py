from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings , ChatGoogleGenerativeAI

from langchain_community.vectorstores import InMemoryVectorStore


## document loading
loader = PyPDFLoader("./MD_Dilshad_Alam_resume.pdf")

docs = loader.load()



## splitting

spliter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = spliter.split_documents(docs)


## Load the PDF document

## embedding & storing in vector store
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

vector_store = InMemoryVectorStore.from_documents(
   documents=splits,
   embedding=embeddings
)

query = "What is the name & his email of the person in the resume?"

documents = vector_store.similarity_search(query=query, k=2)

context = ""
for document in documents:
    context += document.page_content + "\n\n"
    
prompt = f"Answer the question based on the context below:\n\nContext: {context}\n\nQuestion: {query}\nAnswer:"

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash") 

answer = llm.invoke(prompt)

print(answer.content)

