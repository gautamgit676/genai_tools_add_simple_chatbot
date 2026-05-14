import streamlit as st
import os 
from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")


# SESSION MEMORY
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []


# DISPLAY OLD MESSAGES
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])
        

# USER INPUT
user_input = st.chat_input("Ask me anything about Streamlit Pro!")

if user_input:
    
    # SAVE USER MESSAGE
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    
    # SHOW USER MESSAGE
    with st.chat_message("user"):
        st.text(user_input)
    
    # CONVERT HISTORY TO LANGCHAIN FORMAT
    messages = []

    for msg in st.session_state.message_history:

        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))

        else:
            messages.append(AIMessage(content=msg["content"]))
            
                
    # MODEL RESPONSE
    try:

        response = model.invoke(messages)

        ai_response = response.content

        # SAVE AI RESPONSE
        st.session_state.message_history.append({
            "role": "assistant",
            "content": ai_response
        })

        # SHOW AI RESPONSE
        with st.chat_message("assistant"):
            st.text(ai_response)

    except Exception as e:

        error_message = str(e)

        if "API key" in error_message or "expired" in error_message:
            st.error("❌ API Key Expired. Please add a new API key.")

        elif "quota" in error_message:
            st.error("❌ API quota exceeded.")

        else:
            st.error(f"❌ Error: {error_message}")