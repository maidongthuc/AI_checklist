import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client_1 = genai.Client(api_key=os.environ["GOOGLE_API_KEY_1"])

def llm_gemini(path, prompt):

    with open(path, 'rb') as f:
        img_bytes = f.read()
        image_type = types.Part.from_bytes(
            data=img_bytes,
            mime_type='image/png'
        )

    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=prompt),
                image_type
            ],
        ),
    ]
    config_params = {
        "temperature": 1,
        "thinking_config": types.ThinkingConfig(thinking_budget=0),
    }

    generate_content_config = types.GenerateContentConfig(**config_params)

    print(generate_content_config)

    response = client_1.models.generate_content(
        model="gemini-2.0-flash-lite",
        contents=contents,
        config=generate_content_config,
    )
    return response