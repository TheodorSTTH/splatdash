import asyncio
import json
import math
import time

from websockets.asyncio.server import serve

HOST = "127.0.0.1"
PORT = 8765
TARGET_FPS = 10

# A simple 3D stick figure, expressed as body joints.
# Y is up.
BONES = [
    ("hip", "chest"),
    ("chest", "head"),
    ("chest", "left_shoulder"),
    ("left_shoulder", "left_hand"),
    ("chest", "right_shoulder"),
    ("right_shoulder", "right_hand"),
    ("hip", "left_knee"),
    ("left_knee", "left_foot"),
    ("hip", "right_knee"),
    ("right_knee", "right_foot"),
]

def joints_at_time(t):
    swing = math.sin(t * 2.0)
    bounce = 0.07 * abs(math.sin(t * 2.0))

    return {
        "hip": (0, 1.0 + bounce, 0),
        "chest": (0, 1.55 + bounce, 0),
        "head": (0, 1.9 + bounce, 0),
        "left_shoulder": (-0.3, 1.5 + bounce, 0),
        "right_shoulder": (0.3, 1.5 + bounce, 0),
        "left_hand": (-0.65, 1.1 + bounce + 0.2 * swing, 0),
        "right_hand": (0.65, 1.1 + bounce - 0.2 * swing, 0),
        "left_knee": (-0.18, 0.55 + bounce, 0.12 * swing),
        "right_knee": (0.18, 0.55 + bounce, -0.12 * swing),
        "left_foot": (-0.2, 0.1 + bounce, 0.25 * swing),
        "right_foot": (0.2, 0.1 + bounce, -0.25 * swing),
    }

def generate_splats(t):
    joints = joints_at_time(t)
    splats = []

    for bone_index, (start, end) in enumerate(BONES):
        a = joints[start]
        b = joints[end]

        # Fixed count and stable order for each frame.
        for i in range(12):
            u = i / 11

            x = a[0] * (1 - u) + b[0] * u
            y = a[1] * (1 - u) + b[1] * u
            z = a[2] * (1 - u) + b[2] * u

            # Add a little volume around each bone.
            angle = i * 2.39996 + bone_index
            radius = 0.045 if bone_index < 2 else 0.025

            x += radius * math.cos(angle)
            z += radius * math.sin(angle)

            splats.append({
                "position": [x, y, z],
                "scale": [0.09, 0.09, 0.09],
                "rotation": [0, 0, 0, 1],
                "color": [0.25, 0.7, 1.0],
                "opacity": 0.9,
            })

    return splats

async def stream_handler(websocket):
    print("Browser connected")

    frame = 0
    start_time = time.perf_counter()

    try:
        while True:
            t = time.perf_counter() - start_time

            message = {
                "type": "splats",
                "frame": frame,
                "timestamp": time.time(),
                "splats": generate_splats(t),
            }

            await websocket.send(json.dumps(message))

            frame += 1
            await asyncio.sleep(1 / TARGET_FPS)

    except Exception as error:
        print(f"Client disconnected: {error}")

async def main():
    async with serve(stream_handler, HOST, PORT):
        print(f"WebSocket server: ws://{HOST}:{PORT}")
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())