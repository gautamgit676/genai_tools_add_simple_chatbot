import langchain
print(langchain.__version__)
import os 
from dotenv import load_dotenv
load_dotenv()

os.environ['GOOGLE_API_KEY'] = os.getenv('GOOGLE_API_KEY')
print(os.getenv('GOOGLE_API_KEY'))


# ####genrate ai application   gemini key 
from langchain_google_genai import ChatGoogleGenerativeAI


model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

# ####this hole paragraph show when genrate 

# #response = model.invoke("what is python in single line ")
response = model.invoke("dangal movie totle collection  ")
print(response.content)

# ####striming and batch user for one by one  paragraph show when genrate 
# # striming and batch
# for chunk in model.stream("write 1000 words paragraph for cow"):
#     print(chunk.text, end='|' , flush=True)
    
# ####muliple query add in one times
# response = model.batch([
#   "what is python",
#   "what is oops concept",
#   "what is ai" ],           
#     config= {
#         'max_concurrency' : 5 #only 5 concrancy only perform 
#     }
#   )
# print(response,'-0-0-0-0-0')
    