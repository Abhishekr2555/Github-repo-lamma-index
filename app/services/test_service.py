import boto3
import json
def aws_bedrock():

    session = boto3.Session(profile_name="test", region_name="us-east-1")

# Create the Bedrock Runtime client from that session
    client = session.client("bedrock-runtime")

    model_id = "amazon.titan-embed-text-v2:0"

    input_text = "Please recommend books with a theme similar to the movie 'Inception'."

# Create the request for the model.
    native_request = {"inputText": input_text}

# Convert the native request to JSON.
    request = json.dumps(native_request)

# Invoke the model with the request.
    response = client.invoke_model(modelId=model_id, body=request)

# Decode the model's native response body.
    model_response = json.loads(response["body"].read())

# Extract and print the generated embedding and the input text token count.
    embedding = model_response["embedding"]
    input_token_count = model_response["inputTextTokenCount"]

    return {"embedding": embedding, "input_token_count": input_token_count}