import streamlit as st



with st.chat_message("user"):
    st.text("What is Streamlit Pro?")
    
with st.chat_message("assistant"):
    st.text("Streamlit Pro is a powerful platform for building and deploying data applications.")
    

user_input = st.chat_input("Ask me anything about Streamlit Pro!") 




# with st.chat_message("user"):
#     st.write("What is Streamlit Pro?")

# with st.expander("Streamlit Pro"):
#     st.write(
#         """
#         Streamlit Pro is a powerful platform for building and deploying data applications. It offers a range of features that make it easy to create interactive and engaging applications, including:

#         - **Easy Deployment**: Streamlit Pro allows you to deploy your applications with just a few clicks, making it accessible to users of all skill levels.
#         - **Collaboration**: Streamlit Pro supports collaboration, allowing multiple users to work on the same application simultaneously.
#         - **Scalability**: Streamlit Pro is designed to handle large-scale applications, making it suitable for enterprise use.
#         - **Custom Domains**: With Streamlit Pro, you can use custom domains for your applications, giving them a professional look and feel.
#         - **Advanced Features**: Streamlit Pro includes advanced features such as authentication, database integration, and more.

#         Overall, Streamlit Pro is an excellent choice for anyone looking to build and deploy data applications quickly and easily.
#         """
#     )

