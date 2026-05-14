gmin_key = 'AIzaSyCV0AWC7d96ineSTyKleZftr0RgnxaAFJA'

from google import genai

# # The client gets the API key from the environment variable `GEMINI_API_KEY`.
# client = genai.Client(api_key='AIzaSyCV0AWC7d96ineSTyKleZftr0RgnxaAFJA')

# response = client.models.generate_content(
#     model="gemini-3-flash-preview", contents="heelo how are you"
# )
# print(response.text)

while True:
    data = input("enter data")
    # The client gets the API key from the environment variable `GEMINI_API_KEY`.
    client = genai.Client(api_key='AIzaSyCTHabNQxzAo98sMXbGOQTT7hi0lG2M4Uk')

    response = client.models.generate_content(
        model="gemini-3-flash-preview", contents=data
    )
    print(response.text)