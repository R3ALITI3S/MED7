# HTTP requuest to robot
'''
THIS SENDS A POST REQUEST TO THE "ROBOT" WITH THE ATTENTION STATUS (HIGH OR LOW) BASED ON THE SCORE.
SENDS AN HTTP POST REQUEST WITH A JSON PAYLOAD TO TGE SERVER SCRIPT (HTTPServer.py) RUNNING LOCALLY ON PORT 5000.
THE URL IT SENDS THE REQUEST TO IS "http://127.0.0.1:5000/endpointforattentionGET".
'''

import requests
import json

# TEST NEEDS TO BE CHANGES
score = 0.2  # Example score

attention_status = "high" if score > 0.5 else "low"  # WE NEED TO DEFINE THIS

# Print the json data to be sent
print(json.dumps({"attention": attention_status}))

payload = {"attention": attention_status}


url = "http://127.0.0.1:5000/endpointforattentionGET"

try:
    response = requests.post(url, json=payload)
    response.raise_for_status()  # Raise an error for bad responses (4xx and 5xx)

    if response.status_code == 200:
        response_data = response.json()
        print("Response from server:", response_data)
    else:
        print(f"Unexpected status code: {response.status_code}")

except requests.exceptions.RequestException as e:
    print("Error occurred while sending the request:", e)
