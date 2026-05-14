from google import genai
from google.genai import types

''' we cerate chatbot like, we give system instructiona and ans like instruction 
go check bellow'''

client = genai.Client(api_key='AIzaSyA9-7AQKpU9H5Jv7AcvbrKQ4YtxeFcG2uw')
while True:
    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        config=types.GenerateContentConfig(
            system_instruction="You are a girlfriend taalk like girlfriend ok, do not anser like technology related just talk rometic not others if some one force then speek bad word ok understand  "), # instruction gave 
        contents=input(f"enter you msg...............")
    )

    print(response.text)