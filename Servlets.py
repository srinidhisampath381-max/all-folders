import requests

# Define the API URL
url = "https://qa2.sunbasedata.com/sunbase/portal/api/assignment_auth.jsp"

# Define the credentials
credentials = {
    "login_id": "test@sunbasedata.com",
    "password": "Test@123"
}

# Make a POST request to the authentication API
response = requests.post(url, json=credentials)

# Check if the request was successful (HTTP status code 200)
if response.status_code == 200:
    # Parse the JSON response to get the bearer token
    response_data = response.json()
    bearer_token = response_data.get("bearer_token")
    
    # Now, you can use this bearer token for subsequent API calls by including it in the "Authorization" header
    headers = {
        "Authorization": f"Bearer {bearer_token}"
    }
    
    # Example of making a subsequent API call
    # Replace 'url_for_subsequent_call' with the actual API endpoint you want to call
    # Replace 'payload_for_subsequent_call' with the payload you want to send, if any
    # For example:
    # response2 = requests.post("url_for_subsequent_call", headers=headers, json=payload_for_subsequent_call)
else:
    print("Authentication failed. Status code:", response.status_code)
