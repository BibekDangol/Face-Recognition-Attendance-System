"""Registration: collect face samples for a new person while streaming the camera."""
import config
import face_store
import vision


def registration_stream(name: str):
    """Yield MJPEG chunks while collecting samples; save them once enough are collected."""
    samples: list = []
    print(f"Starting face sample collection for {name}...")

    with vision.camera_session() as (video, generation):
        vision.set_status(mode="register", name=name, collected=0, message=None)
        while len(samples) < config.SAMPLES_TO_COLLECT and vision.is_current(generation):
            frame = vision.read_frame(video)
            if frame is None:
                print("Failed to grab frame.")
                break

            faces = vision.detect_faces(frame)
            if len(faces) == 1:
                samples.append(faces[0]["embedding"])
                vision.set_status(collected=len(samples))
                vision.draw_box(frame, faces[0]["facial_area"])
                vision.draw_text(frame, f"Collected: {len(samples)} / {config.SAMPLES_TO_COLLECT}")
            else:
                vision.draw_text(frame, "Show only ONE face clearly", vision.RED)

            chunk = vision.to_mjpeg_chunk(frame)
            if chunk:
                yield chunk

        if len(samples) >= config.SAMPLES_TO_COLLECT:
            face_store.add_person(name, samples)
            print(f"Registration successful for {name}.")
            vision.set_status(message=f"Registered {name}")
            vision.draw_text(frame, f"Registered {name}!", pos=(10, 60))
            chunk = vision.to_mjpeg_chunk(frame)
            if chunk:
                yield chunk
        else:
            vision.set_status(message=f"Registration of {name} cancelled; nothing saved")
            print(f"Registration for {name} cancelled ({len(samples)} samples collected, nothing saved).")
