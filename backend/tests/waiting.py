import threading


def settle(c, kind, id, seconds=60):
    """Waits for the thread of a job ("job") or a run ("run") and reads the result once.
    Asking every few milliseconds instead takes the processor away from the thread that is working."""
    for t in threading.enumerate():
        if t.name == f"{kind}-{id}":
            t.join(seconds)
    view = c.get(f"/api/{kind}s/{id}").json()
    assert view["status"] != "running", f"the {kind} does not finish"
    return view
