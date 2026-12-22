"""Private binary pipe worker. Keep all diagnostics off the protocol pipe."""
import json
import os
from pathlib import Path
import struct
import sys
from time import perf_counter


def requests(stream):
    while prefix := stream.read(4):
        size, = struct.unpack("<I", prefix)
        meta = json.loads(stream.read(size))
        raw = stream.read(960*576*3)
        if len(raw) != 960*576*3:
            return
        yield meta, raw


def load_model(root, detector, torch):
    def load(path):
        model = detector()
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
            raise ValueError("Non-finite weights")
        return model

    best = root/"hybrid_best.pt"
    try:
        if best.is_file():
            return load(best), "hybrid_best"
    except Exception:
        # A damaged optional checkpoint must not disable baseline inference.
        pass
    return load(root/"trial3"/"weights.pt"), "trial3"


def process(frames, send, model, name, learner, infer, errors=0):
    previous = context = None
    for meta, image in frames:
        current = (meta["zone"], meta.get("epoch"), meta.get("instance"))
        feedback = meta.pop("feedback", [])
        if learner is not None:
            try:
                if context is not None and current != context:
                    learner._reset(meta["zone"])
                elif previous is not None:
                    old, metadata, predictions = previous
                    metadata["feedback"] = feedback
                    learner.observe(old, metadata, predictions)
                context = current
                replacement = learner.tick(model)
                if replacement is not None:
                    model, name = replacement, "hybrid_best"
            except Exception:
                errors += 1
                if context != current:
                    # Reset failed. Never reuse examples from the old session.
                    learner = None
        previous = None
        try:
            model.eval()
            start = perf_counter()
            predictions = infer(model, image)
            ms = (perf_counter()-start)*1000
            previous = image, meta, predictions
            reply = dict(points=predictions, ms=ms, device="cuda", model=name)
        except Exception as exc:
            reply = dict(error=str(exc)[:500])
        send(dict(reply, learningErrors=errors))
        errors = 0


def serve(send):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import cv2
    import numpy as np
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from tools.local_monster_trial import detector, peaks, prepare

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    root = Path(os.environ["LOCALAPPDATA"])/"Poe2Guide"/"detector-lab"
    model, name = load_model(root, detector, torch)
    model = model.to("cuda").eval()
    errors = 0
    try:
        from tools.hybrid_learning import Learner
        learner = Learner(root)
    except Exception:
        learner = None
        errors = 1

    def infer(net, image):
        with torch.inference_mode():
            scores = net(prepare(image).to("cuda"))[0, 0].cpu().numpy()
            return peaks(scores)[:5]

    frames = ((meta, np.frombuffer(raw, dtype=np.uint8).reshape(576, 960, 3).copy())
              for meta, raw in requests(sys.stdin.buffer))
    process(frames, send, model, name, learner, infer, errors)


if __name__ == "__main__":
    sys.stdout.flush()
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as pipe:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

        def send(payload):
            pipe.write(json.dumps(payload).encode("utf-8")+b"\n")
            pipe.flush()

        try:
            serve(send)
        except Exception as exc:
            send(dict(error=str(exc)[:500]))
