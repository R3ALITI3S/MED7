
import asyncio
import json
import websockets

GLASSES_IP = "192.168.0.150"

async def test_tobii_connection():

    uri = f"ws://{GLASSES_IP}/websocket"

    async with websockets.connect(
        uri,
        subprotocols=["g3api"]
    ) as ws:

        request = {
            "path": "system.recording-unit-serial",
            "id": 1,
            "method": "GET"
        }

        await ws.send(json.dumps(request))

        response = json.loads(await ws.recv())

        print("Tobii connection successful")
        print("Response:", response)

asyncio.run(test_tobii_connection())
