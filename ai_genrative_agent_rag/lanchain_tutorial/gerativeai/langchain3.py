# create custome model for get wethes

import langchain
print(langchain.__version__)

import os
from dotenv import load_dotenv

load_dotenv()

os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# Gemini model
from langchain_google_genai import ChatGoogleGenerativeAI

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite"
)

# ================= TOOLS =================
from langchain.tools import tool
from langchain_core.messages import ToolMessage

@tool
def get_weather(location: str) -> str:
    """Get the weather at a location"""
    return f"It is very sunny in {location}"

# Bind tools
model_with_tools = model.bind_tools([get_weather])

# ================= USER MESSAGE =================
messages = [
    ("user", "What is the weather in Gujarat?")
]

# Step 1: Model decides tool call
ai_msg = model_with_tools.invoke(messages)

print("AI MESSAGE:")
print(ai_msg)
print("\nTOOL CALLS:")
print(ai_msg.tool_calls)

messages.append(ai_msg)

# Step 2: Execute tool
for tool_call in ai_msg.tool_calls:

    tool_result = get_weather.invoke(tool_call["args"])

    # Add tool response
    messages.append(
        ToolMessage(
            content=tool_result,
            tool_call_id=tool_call["id"]
        )
    )

# Step 3: Final response from model
final_response = model_with_tools.invoke(messages)

print("\nFINAL RESPONSE:")
print(final_response.text)

# import langchain
# print(langchain.__version__)
# import os 
# from dotenv import load_dotenv
# load_dotenv()

# os.environ['GOOGLE_API_KEY'] = os.getenv('GOOGLE_API_KEY')
# print(os.getenv('GOOGLE_API_KEY'))


# # ####genrate ai application   gemini key 
# from langchain_google_genai import ChatGoogleGenerativeAI


# model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

# # ####this hole paragraph show when genrate 

# # #response = model.invoke("what is python in single line ")
# # response = model.invoke("today wethers in ahemedabad use externul tools help ")
# # print(response.content)


# # tools 
# from langchain.tools import tool

# # 1  step 1ceraet tools

# @tool
# def get_weather(location:str)->str:
#     """get the weather at location"""
#     return f'it is very sanny in  {location}'

# model_with_tools  = model.bind_tools([get_weather])

# response = model_with_tools.invoke("what is the weather in Gujarat")
# # print(response.tool_calls)
# # print(response)

# # model_with_tools.invoke("what is the weather in Gujarat")

# # step 2. models calls
# message = [{"role":"user", "content":"what is the weather in Gujarat?"}]
# ai_msg = model_with_tools.invoke(message)
# message.append(ai_msg) 

# # step 3 exicute tools and collect result 
# for tool_call in ai_msg.tool_calls:
#     # execute the tool with genrated argument 
#     tool_result = get_weather.invoke(tool_call) 
#     message.append(tool_result)
    
# # step 4 pass the responce back to the model 
# final_responce = model_with_tools.invoke(message)

# print(final_responce.text)


