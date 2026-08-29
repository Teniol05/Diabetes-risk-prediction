import google.generativeai as genai

# !!! PASTE YOUR KEY HERE !!!
genai.configure(api_key="AIzaSyBrYIb_hQXQF29io8ZXVsW0wG65A4Y19ag")

print("Checking available models...")
try:
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(f"FOUND: {m.name}")
except Exception as e:
    print(f"Error: {e}")

input("Press Enter to close...")