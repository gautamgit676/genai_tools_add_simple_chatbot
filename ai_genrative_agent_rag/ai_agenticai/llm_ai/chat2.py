from google import genai

client = genai.Client(api_key='AIzaSyCoETOyr_1d4DmMrHxOmujOyAE7Z-5JmEw')


while True:
    
    data = input("Enter data: ")
    
    with open('data.txt', '+a') as d:
        d.write(data)
        # d.write(f"quetions: {data}\n")
        
    with open("data.txt", "r") as f:
        history = f.read()

    # history.append(f"User: {data}")

    prompt = history +  "\nAssistant:"
    print(prompt,'-=-=')

    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=prompt
    )

    reply = response.text
    
        
    print("AI:", reply)

    # Save AI response
    with open("data.txt", "a") as f:
        f.write(f"Assistant: {reply}\n")