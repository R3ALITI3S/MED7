# HTTP requuest to robot
'''
HTTP SERVER SCRIPT THAT RECEIVES A POST REQUEST WITH ATTENTION STATUS (HIGH OR LOW) AND RESPONDS ACCORDINGLY.
THIS SENDS A POST REQUEST TO THE "ROBOT" WITH THE ATTENTION STATUS.
THIS RUNS LOCALLY ON PORT 5000 AND LISTENS FOR INCOMING REQUESTS AT THE ENDPOINT "/endpointforattentionGET".
'''

from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route("/endpointforattentionGET", methods=["POST"])
def handlerequest():
    data = request.get_json()
    print("Received data:", data)

    if data["attention"] == "high":
        response_data = {"message": "Attention is high. Proceeding with action."}
        # TODO - ADD THE MIROKAI ACTION HERE (SEND A COMMAND TO THE ROBOT)

    else:
        response_data = {"message": "Attention is low. Action will be delayed."}
        # TODO - ADD THE MIROKAI ACTION HERE (SEND A COMMAND TO THE ROBOT)

    return jsonify(response_data), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)


            