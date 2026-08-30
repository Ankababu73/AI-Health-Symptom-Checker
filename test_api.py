import requests

url = "http://127.0.0.1:5000/predict"  # Ensure Flask is running on this URL
data = {"symptoms": ["fever", "cough", "fatigue"]}  # Example symptoms

response = requests.post(url, json=data)  # Sending JSON request
print(response.json())  # Print API response
