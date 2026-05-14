# pydentic use when run time validation use /also use typedict alternative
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

from pydantic  import  BaseModel, Field



class Actor(BaseModel):
    aname :str 
    arole : str 
    
class movie(BaseModel):
    title : str = Field(description='movie name')
    year : str = Field(description='movie year')
    cast : list[Actor]
    
    collectione : int = Field(description='collectione in usd ')


# #response = model.invoke("what is python in single line ")
# response = model.invoke("give me detiles of dangal movie like rating , director , year , flop or hit ,collectione total world wild exactly how mch")
# print(response.content)

moel_with_structured = model.with_structured_output(movie, include_raw=True)

r = moel_with_structured.invoke("give me detiles of dangal all thigns is exactli true")
print(r)
