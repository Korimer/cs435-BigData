import time

prevtime = time.time()

def snap():
    global prevtime
    oldtime = prevtime
    prevtime = time.time()
    return prevtime - oldtime
